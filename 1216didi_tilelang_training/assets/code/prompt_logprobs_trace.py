"""Run one prompt_logprobs kernel for msprof trace capture.

Modes:
  hybrid: SIMD scan + T.SimtVF tail/gather (current ops-tilelang kernel)
  serial: same kernel, tail/gather replaced by T.serial (no SimtVF)

Usage:
  python prompt_logprobs_trace.py --mode hybrid --n 4096 --k 4096
  python prompt_logprobs_trace.py --mode serial --n 4096 --k 4096
"""

import argparse
import importlib.util
import os
import sys
import tempfile

import torch
import torch_npu  # noqa: F401

OPS_SRC = os.environ.get("OPS_TILELANG_SRC", "/home/y00936642/ops-tilelang/src")
KERNEL_REL = "cann_ops_tilelang/sampling/prompt_logprobs_kernel.py"

SERIAL_BLOCK_OLD = '''                with T.SimtVF(threads=rows_per_block):
                    row_offset = T.get_thread_binding()
                    if row_offset < valid_rows:
                        for col in T.serial(topk_cnt % vector_length):
                            tc = tail_base + col
                            if token_index_ub[row_offset, tc] == prompt_tokens_ub[row_offset]:
                                match_ub[row_offset] = T.max(match_ub[row_offset], T.cast(tc, 'float32'))
                        row = row_base + row_offset
                        match_col = T.cast(match_ub[row_offset], 'int32')
                        if match_col >= 0:
                            output_ub[row_offset, 0] = logprobs[row, match_col]
                        else:
                            output_ub[row_offset, 0] = float('-inf')
'''

SERIAL_BLOCK_NEW = '''                for row_offset in T.serial(valid_rows):
                    for col in T.serial(topk_cnt % vector_length):
                        tc = tail_base + col
                        if token_index_ub[row_offset, tc] == prompt_tokens_ub[row_offset]:
                            match_ub[row_offset] = T.max(match_ub[row_offset], T.cast(tc, 'float32'))
                    row = row_base + row_offset
                    match_col = T.cast(match_ub[row_offset], 'int32')
                    if match_col >= 0:
                        output_ub[row_offset, 0] = logprobs[row, match_col]
                    else:
                        output_ub[row_offset, 0] = float('-inf')
'''

PURE_SIMD_ALLOC_OLD = '''            ramp_ub = T.alloc_shared((vector_length,), T.float32)  # [0..63]
'''

PURE_SIMD_ALLOC_NEW = '''            ramp_ub = T.alloc_shared((vector_length,), T.float32)  # [0..63]
            val_ub = T.alloc_shared((topk_cnt,), T.float32)
'''

PURE_SIMD_BLOCK_NEW = '''                for row_offset in T.serial(valid_rows):
                    row = row_base + row_offset
                    match_col = T.cast(match_ub[row_offset], 'int32')
                    if match_col >= 0:
                        T.copy(logprobs[row, 0:topk_cnt], val_ub)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            target = T.simd.vdup(match_col, T.int32, mask)
                            acc = T.simd.alloc_var(T.float32)
                            acc = T.simd.vdup(0.0, T.float32, mask)
                            for c in T.serial(topk_cnt // vector_length):
                                vals = T.simd.vld(val_ub[c * vector_length])
                                pos = T.simd.vci(c * vector_length, T.int32)
                                eq = T.simd.vcmp(pos, target, mask, op='eq')
                                acc = T.simd.vadd(
                                    acc,
                                    T.simd.vsel(vals, T.simd.vdup(0.0, T.float32, mask), eq),
                                    mask,
                                )
                            T.simd.vsts(output_ub[row_offset, 0], T.simd.vcadd(acc, mask), mask, dist='ONEPT_B32')
                    else:
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            T.simd.vsts(
                                output_ub[row_offset, 0],
                                T.simd.vdup(float('-inf'), T.float32, mask),
                                mask,
                                dist='ONEPT_B32',
                            )
'''


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build(mode):
    sys.path.insert(0, OPS_SRC)
    kernel_path = os.path.join(OPS_SRC, KERNEL_REL)
    source = open(kernel_path, encoding="utf-8").read()
    if mode == "hybrid":
        module = load_module("prompt_logprobs_hybrid_trace", kernel_path)
    else:
        if SERIAL_BLOCK_OLD not in source:
            raise RuntimeError("tail/gather block not found; prompt_logprobs source changed")
        if mode == "serial":
            new_source = source.replace(SERIAL_BLOCK_OLD, SERIAL_BLOCK_NEW)
        elif mode == "pure_simd":
            if PURE_SIMD_ALLOC_OLD not in source:
                raise RuntimeError("val_ub allocation point not found")
            new_source = source.replace(PURE_SIMD_ALLOC_OLD, PURE_SIMD_ALLOC_NEW)
            new_source = new_source.replace(SERIAL_BLOCK_OLD, PURE_SIMD_BLOCK_NEW)
        else:
            raise ValueError(f"unknown mode {mode}")
        fd, path = tempfile.mkstemp(prefix=f"prompt_logprobs_{mode}_", suffix=".py")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            f.write(new_source)
        module = load_module(f"prompt_logprobs_{mode}_trace", path)
    return module._get_prompt_logprobs_tensor_tl_ascend


def make_inputs(n, k):
    torch.manual_seed(0)
    prompt = torch.randint(0, k, (n,), dtype=torch.int32)
    index = torch.randint(0, k, (n, k), dtype=torch.int32)
    cols = torch.randint(0, k, (n,), dtype=torch.int32)
    index[torch.arange(n), cols.long()] = prompt
    logprobs = torch.randn((n, k), dtype=torch.float32)
    return prompt.npu(), index.npu(), logprobs.npu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hybrid", "serial", "pure_simd"], required=True)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=1)
    args = parser.parse_args()

    sys.path.insert(0, OPS_SRC)
    from cann_ops_tilelang.config import get_num_vector_cores

    build_kernel = build(args.mode)
    kernel = build_kernel(topk_cnt=args.k, num_cores=get_num_vector_cores())
    prompt, index, logprobs = make_inputs(args.n, args.k)
    out = torch.empty((args.n,), dtype=torch.float32, device="npu")
    for _ in range(args.iters):
        kernel(prompt, logprobs, index, out)
    torch.npu.synchronize()
    print(f"ran {args.mode} N={args.n} K={args.k} iters={args.iters}", flush=True)


if __name__ == "__main__":
    main()
