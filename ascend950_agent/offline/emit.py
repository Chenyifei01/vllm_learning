"""Generate a fixed-size Ascend C header for a checked pointwise FP32 graph."""

from math import prod

from ..evaluator import require


def _dense(desc):
    require(isinstance(desc, dict) and desc.get("layout", "ND") == "ND"
            and desc.get("contiguous", True) is True
            and "stride" not in desc and "strides" not in desc, "代码生成只支持连续 ND 张量")


def _lower(graph, elements):
    """Map opaque graph IDs to registers. Never splice user names into C++."""
    _dense(graph)
    nodes, outputs, tensors = (graph.get(k) for k in ("nodes", "outputs", "tensors"))
    require(isinstance(nodes, list) and 2 <= len(nodes) <= 12 and isinstance(tensors, list)
            and isinstance(outputs, list) and len(outputs) == 1, "需要完整的单输出计算图")
    signature, registers, used, code = [], {}, set(), []
    shape = None
    for i, node in enumerate(nodes):
        _dense(node)
        key, op, args, attrs = (node.get(k) for k in ("id", "op", "args", "attrs"))
        dims = node.get("shape")
        require(isinstance(dims, list) and dims and all(type(d) is int and d > 0 for d in dims)
                and node.get("dtype") == "fp32" and prod(dims) == elements
                and (shape is None or dims == shape), "所有节点须为同形 FP32 且元素数与计划一致")
        shape = dims
        require(isinstance(key, str) and key and key not in registers and isinstance(args, list)
                and all(isinstance(k, str) and k in registers for k in args), "节点重复或拓扑顺序无效")
        target = f"r{i}"
        if op == "input":
            require(not args and isinstance(attrs, dict) and set(attrs) == {"name"}
                    and isinstance(attrs["name"], str) and attrs["name"]
                    and attrs["name"] not in signature, "输入描述无效")
            code.append(f"LoadAlign({target}, src{len(signature)} + i * 64);")
            signature.append(attrs["name"])
        else:
            require(op in ("add", "mul", "square") and not attrs and isinstance(attrs, dict)
                    and len(args) == (1 if op == "square" else 2), "仅支持 add、mul 和 square 的逐元素融合")
            insn = "Add" if op == "add" else "Mul"
            code.append(f"{insn}({target}, {registers[args[0]]}, {registers[args[-1]]}, mask);")
        used.update(args)
        registers[key] = target
    count = len(signature)
    require(1 <= count <= 4 and 1 <= len(nodes) - count <= 8, "需要 1 到 4 个输入和 1 到 8 个运算")
    require(outputs == [key] and used == set(registers) - {key} and nodes[-1]["op"] != "input",
            "需要唯一的末端输出，不能有未使用的节点")
    require(len(tensors) == count + 1, "张量表与输入输出数量不符")
    for i, t in enumerate(tensors):
        _dense(t)
        name = t.get("name")
        require(t.get("shape") == shape and all(type(d) is int for d in t["shape"])
                and t.get("dtype") == "fp32" and isinstance(name, str) and name
                and t.get("io") == ("read" if i < count else "write")
                and (name == signature[i] if i < count else name not in signature),
                "张量表与计算图不符")
    code.append(f"StoreAlign(dst + i * 64, {target}, mask);")
    return count, ", ".join(registers.values()), "\n        ".join(code)


def emit(graph: dict, *, tile: int, buffers: int, elements: int) -> str:
    """The caller checks (inputs + 1) * tile * buffers * 4 against the UB budget."""
    require(type(tile) is int and 0 < tile < 2**16 and tile % 64 == 0,
            "tile 需为小于 65536 的正 64 倍数")
    require(type(elements) is int and 0 < elements < 2**30 and elements % 64 == 0,
            "元素数需为小于 2^30 的正 64 倍数")
    require(type(buffers) is int and buffers in (1, 2), "缓冲数只能是 1 或 2")
    count, registers, body = _lower(graph, elements)
    ids = range(count)
    gm = ", ".join([*(f"GM_ADDR x{i}" for i in ids), "GM_ADDR y"])
    ub = ", ".join([*(f"__ubuf__ float* src{i}" for i in ids), "__ubuf__ float* dst"])
    vf = ", ".join([*(f"src{i}" for i in ids), "dst", "rounds"])
    setup = "\n    ".join(f"""AscendC::GlobalTensor<float> in{i};
    in{i}.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x{i}), kElements);
    AscendC::TQue<AscendC::TPosition::VECIN, 1> q{i};
    pipe.InitBuffer(q{i}, kBuffers, kBytes);""" for i in ids)
    load = "\n        ".join(f"""auto a{i} = q{i}.AllocTensor<float>();
        AscendC::DataCopy(a{i}, in{i}[pos], count);
        q{i}.EnQue(a{i});""" for i in ids)
    read = "\n        ".join(f"""auto b{i} = q{i}.DeQue<float>();
        auto src{i} = (__ubuf__ float*)b{i}.GetPhyAddr();""" for i in ids)
    release = "\n        ".join(f"q{i}.FreeTensor(b{i});" for i in ids)
    return f"""#pragma once
#include "kernel_operator.h"

// Fixed-shape FP32. Use distinct contiguous inputs and output, ordered by graph inputs.
// Per-block queue storage: {(count + 1) * buffers * tile * 4} bytes. Verify against the device budget.
namespace generated_detail {{
__simd_vf__ inline void Compute({ub}, uint16_t rounds)
{{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<float>();
    for (uint16_t i = 0; i < rounds; ++i) {{
        RegTensor<float> {registers};
        {body}
    }}
}}
}} // namespace generated_detail

__global__ __aicore__ void generated_op({gm})
{{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t kElements = {elements}u;
    constexpr uint32_t kTile = {tile}u;
    constexpr uint32_t kBytes = kTile * sizeof(float);
    constexpr uint32_t kBuffers = {buffers}u;
    constexpr uint32_t groups = kElements / 64;
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t id = AscendC::GetBlockIdx();
    if (id >= blocks || id >= groups) return;
    const uint32_t share = groups / blocks;
    const uint32_t extra = groups % blocks;
    const uint32_t first = (id * share + (id < extra ? id : extra)) * 64;
    const uint32_t limit = first + (share + (id < extra ? 1u : 0u)) * 64;
    AscendC::TPipe pipe;
    {setup}
    AscendC::GlobalTensor<float> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), kElements);
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> result;
    pipe.InitBuffer(result, kBuffers, kBytes);
    for (uint32_t pos = first; pos < limit; ) {{
        const uint32_t count = limit - pos < kTile ? limit - pos : kTile;
        {load}
        {read}
        auto computed = result.AllocTensor<float>();
        auto dst = (__ubuf__ float*)computed.GetPhyAddr();
        const uint16_t rounds = static_cast<uint16_t>(count / 64);
        asc_vf_call<generated_detail::Compute>({vf});
        result.EnQue(computed);
        {release}
        auto ready = result.DeQue<float>();
        AscendC::DataCopy(out[pos], ready, count);
        result.FreeTensor(ready);
        pos += count;
    }}
}}
"""
