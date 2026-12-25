"""Export a shape-checked inference module, an independent Torch test and evidence."""
from statistics import median

from ..evaluator import require
from ..judge import read_case
from .plan import ATOL, ATTENTION_ATOL, ATTENTION_RTOL, RTOL, save
from .softmax_contract import ROW_ATOL


def _wrapper(design, index, backend):
    v = design["variants"][index]
    shapes = [tuple(t["shape"]) for t in design["tensors"] if t["io"] == "read"]
    bits, allocation = 32, "torch.empty_like(inputs[0])"
    if design["kind"] in ("matmul_relu", "attention"):
        bits = 16
        output = tuple(design["tensors"][-1]["shape"])
        allocation = f"torch.empty({output!r}, dtype=torch.float32, device=inputs[0].device)"
    return v["source"] + f'''
import os
from functools import lru_cache

import torch
import torch_npu

SHAPES = {shapes!r}


@lru_cache(maxsize=1)
def _compiled():
    if os.environ.get("TILELANG_DEFAULT_TARGET") != {backend!r}:
        raise RuntimeError("Select the verified TileLang backend before importing")
    return build()


@torch.no_grad()
def run(*inputs):
    """Forward only. One visible Ascend 950, contiguous FP{bits} inputs."""
    if len(inputs) != len(SHAPES):
        raise ValueError("Unexpected input count")
    for x, shape in zip(inputs, SHAPES):
        if (tuple(x.shape) != shape or x.dtype != torch.float{bits} or not x.is_contiguous()
                or x.device.type != "npu" or x.device.index != 0):
            raise ValueError("Expected contiguous FP{bits} input on npu:0 with the verified shape")
    if torch.npu.device_count() != 1 or not torch.npu.get_device_name(0).startswith({design["target"]["soc"]!r}):
        raise ValueError("Different deployment device")
    out = {allocation}
    _compiled()(*(x.view(-1) for x in inputs), out.view(-1))
    return out
'''


def _test(design):
    lines = ["import torch", "import torch_npu", "from solution import SHAPES, run", "",
             "torch.npu.set_device(0)", "torch.manual_seed(2027)"]
    if design["kind"] == "attention":
        return "\n".join(lines) + f'''
SCALE = {design["scale"]!r}


def check(q, k, v):
    actual = run(q.npu(), k.npu(), v.npu()).cpu()
    if actual.dtype != torch.float32 or actual.shape != (q.shape[0], v.shape[1]):
        raise AssertionError("Expected an [M, 128] FP32 matrix")
    if not torch.isfinite(actual).all():
        raise AssertionError("Attention output must be finite")
    # Split queries only. Each FP64 softmax covers all keys in a single reduction.
    kt, values = k.double().T, v.double()
    for start in range(0, q.shape[0], 128):
        rows = slice(start, start + 128)
        scores = (q[rows].double() @ kt) * SCALE
        expected = torch.softmax(scores, dim=-1) @ values
        torch.testing.assert_close(actual[rows].double(), expected,
                                   atol={ATTENTION_ATOL!r}, rtol={ATTENTION_RTOL!r})
    return actual.shape


check(*(torch.randn(shape, dtype=torch.float32, device="cpu").half() for shape in SHAPES))
q, k, v = [torch.empty(shape, dtype=torch.float32, device="cpu").uniform_(-0.5, 0.5).half() for shape in SHAPES]
# Uniform weights, early and late maxima, then tied peaks across the first tile boundary.
q[:4].zero_()
q[1, 0], q[2, 0], q[3, 1] = 64, -64, 64
k[:, :2].zero_()
k[0, 0], k[-1, 0] = 64, -64
peaks = [127, 128] if k.shape[0] > 128 else [0, 127]
k[peaks, 1] = 64
shape = check(q, k, v)
print("PASS", tuple(shape))
'''
    if design["kind"] == "matmul_relu":
        left = "torch.relu(x.double())" if design.get("pre_relu", False) else "x.double()"
        return "\n".join(lines) + f'''


def check(x, w, exact):
    actual = run(x.npu(), w.npu()).cpu()
    if actual.dtype != torch.float32 or actual.shape != (x.shape[0], w.shape[1]):
        raise AssertionError("Expected an [M, N] FP32 matrix")
    if not (torch.isfinite(actual) & (actual >= 0)).all():
        raise AssertionError("ReLU output must be finite and nonnegative")
    a, b = {left}, w.double()
    expected = torch.relu(a @ b)
    if exact:
        torch.testing.assert_close(actual.double(), expected, atol=0, rtol=0)
    else:
        # FP16 products are exact in FP32. ReLU cannot amplify the dot product error.
        ku = x.shape[1] * 2.0**-24
        limit = (ku / (1 - ku)) * (a.abs() @ b.abs())
        excess = (actual.double() - expected).abs() - limit
        if (excess > 0).any():
            raise AssertionError(f"FP32 accumulation bound exceeded by {{excess.max().item():.6g}}")
    return actual.shape


# Every FP32 partial sum is exact on this binary grid, including cancellation.
x, w = [(torch.randint(-64, 65, shape) / 128).half() for shape in SHAPES]
x[0] = 0
x[1], x[2] = 0.5, -0.5
x[3, ::2], x[3, 1::2] = 0.5, -0.5
w[:, :4] = x[:4].T
check(x, w, exact=True)
x, w = [torch.empty(shape, dtype=torch.float32).uniform_(-0.5, 0.5).half() for shape in SHAPES]
shape = check(x, w, exact=False)
print("PASS", tuple(shape))
'''
    random_inputs = "xs = [torch.rand(shape, dtype=torch.float32) * 0.75 for shape in SHAPES]"
    if design["kind"] == "softmax":
        lines += [
            "x = torch.randint(-8192, 8193, SHAPES[0], dtype=torch.float32) / 1024",
            "x[0] -= 128",
            "x[0, -1] = -119",
            "x[1:2].fill_(-3.5)",
            "x[2:4].fill_(-1024)",
            "x[2:4, -1] = 1024",
            "x[3:4, 0] = 1024",
            "x[4:5] *= 2.0**-14",
            "xs = [x]",
            "expected = torch.softmax(x.double(), dim=-1)",
        ]
    elif design["kind"] == "rmsnorm":
        lines += [random_inputs, "x, weight = xs", "x = x.double()",
                  f"expected = x * torch.rsqrt((x*x).mean(-1, keepdim=True) + {design['eps']!r}) * weight"]
    else:
        lines.append(random_inputs)
        graph = design["graph"]
        idx = 0
        for node in graph["nodes"]:
            op, args = node["op"], node["args"]
            if op == "input":
                value = f"xs[{idx}]"
                idx += 1
            elif op == "const":
                value = repr(float(node["attrs"]["value"]))
            elif op in ("add", "mul", "sub"):
                sign = dict(add="+", mul="*", sub="-")[op]
                value = f"{args[0]} {sign} {args[1]}"
            else:
                value = f"torch.{op}({args[0]})"
            lines.append(f"{node['id']} = {value}")
        lines.append("expected = " + graph["outputs"][0])
    lines.append("actual = run(*(x.npu() for x in xs)).cpu()")
    if design["kind"] == "softmax":
        lines += [
            "if not (torch.isfinite(actual) & (actual >= 0) & (actual <= 1)).all():",
            '    raise AssertionError("Softmax probabilities must be finite and in [0, 1]")',
            "row_error = (actual.sum(dim=-1, dtype=torch.float64) - 1).abs().max().item()",
            f"if row_error > {ROW_ATOL!r}:",
            '    raise AssertionError(f"Softmax maximum row sum error: {row_error}")',
        ]
    return "\n".join(lines + [f"torch.testing.assert_close(actual, expected.float(), atol={ATOL!r}, rtol={RTOL!r})",
                             'print("PASS", tuple(actual.shape))', ""])


def report(design, result, root):
    i = result["version"]
    v = design["variants"][i]
    judge = result["judge"]
    times = judge["timing_us"]
    attention = design["kind"] == "attention"
    tile = f"{v['tile']}×{v['width']}" if attention else v["tile"]
    stages = "请求流水级数" if attention else "流水级数"
    lines = [f"# {design['query']['operator']} · TileLang 实验", "",
             f"本轮保留 v{i}，{v['mode']}，逻辑块 {v['blocks']}，tile {tile}，{stages} {v['stages']}。",
             f"独立计时中位数 {times['median']:.4f} μs。{judge['bound_status']} / {judge['search_action']}。",
             judge["advice"], "", "计时为预热后的 NPU 图回放，每批 32 次启动，不含 Python 编译、主机拷贝和采集开销。",
             "在每轮确认前冻结版本、顺序与输入。区间按预设最大轮数及本轮候选数校正。", "",
             "|确认轮|基线|批次|独立中位数 μs|判断|", "|---|---|---:|---:|---|"]
    if "min_gain" in result["case"]["context"]:
        lines.insert(5, f"初筛门槛为 2%，独立确认换版门槛为 {result['case']['context']['min_gain']:.1%}。")
    for rank, r in enumerate(result["rounds"], 1):
        lines.append(f"|{rank}|v{r['version']}|{r['batches']}|{r['median_us']:.4f}|{r['action']}|")
    lines += ["", "## 最后一轮配对实验", "",
              "降幅以当前保留版本为分母，负数表示对照更慢。", "",
              "|对照|方向|基线 μs|对照 μs|降幅|区间|结论|", "|---|---|---:|---:|---:|---|---|"]
    for trial in judge["trials"]:
        interval = trial["gain"]["interval"]
        ci = f"{interval[0]:.2%} 至 {interval[1]:.2%}" if interval else "样本不足"
        name = trial["build"].split("/")[-1]
        lines.append(f"|{name}|{trial['direction']}|{trial['base_us']['median']:.4f}|"
                     f"{trial['candidate_us']['median']:.4f}|{trial['gain']['median']:.2%}|{ci}|{trial['decision']}|")
    if i:
        original = next(t for t in result["case"]["search"]["trials"] if t["build"].endswith("/v0"))
        reduction = median(1 - a / b for a, b in original["pairs_us"])
        lines += ["", f"按每对起始版本 v0 的耗时为分母，本轮保留版本的降幅中位数为 {reduction:.2%}。"]
    sampled = {0, i}
    mixed = design["kind"] == "matmul_relu" or attention
    if (mixed or design["kind"] == "softmax") and (root / "feedback.json").exists():
        lines += ["", "## 从采集到候选", "",
                  "探索样本只用于确定下一次采集的对象。最终筛选与独立确认重新计时。", "",
                  "|采集对象|诊断指标|读数|新增版本|", "|---|---|---:|---|"]
        for path in ("refinement.json", "feedback.json"):
            data = read_case(root / path)
            k = data.get("winner", 0)
            sampled.add(k)
            labels = "、".join(f"v{v['id']}" for v in data["added"]) or "无"
            lines.append(f"|v{k}|{data['basis'] or '无可用信号'}|{data['value'] or '—'}|{labels}|")
    checks = read_case(root / "checks.json")["entries"]
    if attention:
        lines += _attention_report(design, i, checks)
    elif mixed:
        calls = checks[str(i)]["artifact"]["routes"]
        lines += ["", "## Cube 与 Vector 片上数据通路", "",
                  f"M={design['m']}，K={design['k']}，N={design['n']}。FP16 输入，FP32 累加和输出。",
                  f"生成的 PTO 代码含 {calls['mte_l0c_ub']} 处 L0C → UB、{calls['mte_ub_l1']} 处 UB → L1、"
                  f"{calls['mte_l0c_gm']} 处 L0C → GM。按 M 切分，每个 AIV 处理半块。",
                  "上述数字是静态调用点数。下表为每次完整运算的计划字节量，按双 AIV 合计。"
                  "所有候选均使用片上直通，配对降幅包含分块、流水或复用的影响。", "",
                  "|版本|分块|逻辑块|级数|L1 常驻|GM→L1 B|UB→L1 B|L0C→UB B|验证|",
                  "|---|---|---:|---:|---|---:|---:|---:|---|"]
        for item in design["variants"]:
            k = item["id"]
            side = {"none": "无", "left": "左", "right": "右"}[item["reuse"]]
            lines.append(f"|[v{k}](v{k}.py)|{item['tile']}×{item['width']}|{item['blocks']}|"
                         f"{item['stages']}|{side}|{item['gm_to_l1_bytes']}|{item['ub_to_l1_bytes']}|"
                         f"{item['l0c_to_ub_bytes']}|{checks[str(k)]['status']}|")
        lines += ["", "筛选时使用可精确累加的二进制小数，要求与 FP64 参考逐点相等。"
                  "独立交付测试额外检查随机 FP16 输入，误差限按 FP32 累加长度和绝对乘积和计算。"]
    elif design["kind"] == "softmax" and (root / "feedback.json").exists():
        lines += ["", "|版本|模式|逻辑块|流水级数|归一化|校验结果|", "|---|---|---:|---:|---|---|"]
        for item in design["variants"]:
            k = item["id"]
            norm = "除法" if item["normalize"] == "divide" else "乘倒数"
            lines.append(f"|[v{k}](v{k}.py)|{item['mode']}|{item['blocks']}|{item['stages']}|"
                         f"{norm}|{checks[str(k)]['status']}|")
        tests = checks[str(i)]["checks"]
        err = max(c["row_check"]["max_row_error"] for c in tests)
        lines += ["", f"保留版本逐点最大绝对误差为 {max(c['max_abs'] for c in tests):.4g}，"
                  f"最大行和偏差为 {err:.4g}。"]
    lines += ["", "## 采集与精度", ""]
    for k in sorted(sampled):
        d = read_case(root / f"profile-v{k}/diagnosis.json")
        lines.append(f"- v{k} 的 msOpProf Task Duration 为 {d['basic']['task_duration_us']:.4f} μs，仅用于诊断。")
        if d.get("prior_attempts"):
            lines.append(f"- 已保留前 {len(d['prior_attempts'])} 次异常记录，采用首次通过校验的补采。")
        elif d.get("first_attempt"):
            lines.append("- 首次计数异常，已保留原始记录。此处使用一次独立补采。")
        if d["issue"]:
            lines.append("- " + d["issue"])
        elif mixed:
            m = d["metrics"]
            note = "各项均值无法证明流水重叠。" if attention else "流水可重叠。"
            lines.append(f"- v{k} 的 GM → L1 和 L0C → GM 计数为 {m['gm_to_l1_kb']:.2f} KB 和 "
                         f"{m['l0c_to_gm_kb']:.2f} KB。AIC 的 Cube、FixPipe 和 AIV 的 Vector 平均耗时"
                         f"依次为 {m['aic_cube_mean_us']:.4f}、{m['aic_fixpipe_mean_us']:.4f}、"
                         f"{m['aiv_vec_mean_us']:.4f} μs，{note}")
            if attention:
                if m.get("residual_blocks"):
                    size = m.get("residual_bytes_per_block", 128)
                    lines.append(f"- 两次采集均在 AIC 分块 {m['residual_blocks']} 观察到各 {size} B 配对读写。"
                                 "来源未明，保留全量计数。PTO 中无对应显式写回，不能断言 GM 零写回。")
                reads = f"为 {m['gm_to_ub_kb']:.2f} KB" if "gm_to_ub_kb" in m else "缺失"
                writes = f"为 {m['ub_to_gm_kb']:.2f} KB" if "ub_to_gm_kb" in m else "缺失"
                lines.append(f"- v{k} 的 GM → UB 计数{reads}，UB → GM 计数{writes}。")
        elif design["kind"] == "softmax":
            m = d["metrics"]
            if all(field in m for field in ("aiv_vec_mean_us", "aiv_mte2_mean_us", "gm_to_ub_kb")):
                lines.append(f"- v{k} 每个逻辑块的向量和输入搬运平均耗时分别为 "
                             f"{m['aiv_vec_mean_us']:.4f} 和 {m['aiv_mte2_mean_us']:.4f} μs，"
                             f"GM 到 UB 总计 {m['gm_to_ub_kb']:.2f} KB。各流水可重叠。")
        elif d["experiment"]:
            hint = d["experiment"]
            lines.append(f"- {hint.get('basis', '')} 提示可验证的假设。{hint.get('change', '')}")
    for k, c in checks.items():
        if c["status"] != "pass":
            lines.append(f"- v{k} 已排除。{c['diagnosis']['message']}")
    if design["kind"] == "softmax":
        lines += ["", "交付测试以 PyTorch FP64 Softmax 为参考，要求概率有限且位于 [0, 1]，"
                  f"每行概率和与 1 的绝对偏差不超过 {ROW_ATOL:g}。"]
    lines += ["", "每个入选版本均通过两种输入和图回放校验，检查输入未被改写及输出前后保护区。"
              "保护区无法覆盖所有非法读取。结论仅限本次形状、后端与热态协议。"]
    return "\n".join(lines) + "\n"


def _attention_report(design, index, checks):
    selected = checks[str(index)]
    calls = selected["artifact"]["routes"]
    tests = selected["checks"]
    worst = max(c["max_abs"] for c in tests)
    relative = [c.get("max_rel") for c in tests]
    rel = "未定义" if None in relative else f"为 {max(relative):.4g}"
    lines = ["", "## 单头 FlashAttention 前向", "",
             f"M={design['m']}，N={design['n']}，头维度 128，缩放系数 {design['scale']}。"
             "Q、K、V 为 FP16，输出为 FP32。",
             "Cube 计算 QKᵀ，经 L0C → UB 将分数按行交给两个 AIV。Vector 逐块更新 FP32 行最大值和分母，"
             "将未归一化的指数权重转为 FP16，经 UB → L1 送回 Cube 与 V 相乘。"
             "乘积再经 L0C → UB，由 Vector 修正并累加历史结果，最后归一化写回 GM。", "",
             f"保留版本的 [PTO 代码](lowered-v{index}.txt) 有 {calls['run_l1_tile']} 处矩阵乘、"
             f"{calls['mte_l0c_ub']} 处 L0C → UB、{calls['mte_ub_l1']} 处 UB → L1、"
             f"{calls['mte_l0c_gm']} 处 L0C → GM。这些是静态调用点数。", "",
             "流水级数是源码请求，实际重叠程度需另行验证。缓冲预算不含编译器临时空间。", "",
             "|版本|Q×KV 分块|逻辑块|请求级数|指数计算|归一化|单个 AIV 的 UB (B)|L1 (B)|L0C (B)|验证|",
             "|---|---|---:|---:|---|---|---:|---:|---:|---|"]
    for v in design["variants"]:
        k = v["id"]
        exp = "vexpdif" if v["fused"] else "vsub + vexp"
        if v.get("alpha_fused"):
            exp += "，含行修正"
        norm = "乘倒数" if v["reciprocal"] else "除法"
        lines.append(f"|[v{k}](v{k}.py)|{v['tile']}×{v['width']}|{v['blocks']}|{v['stages']}|{exp}|{norm}|"
                     f"{v['ub_bytes']}|{v['l1_bytes']}|{v['l0c_bytes']}|{checks[str(k)]['status']}|")
    lines += ["", "### 一次完整前向的计划搬运量", "",
              "按所有逻辑块和双 AIV 合计。MIX 采集计数无法直接给出 L0C → UB 和 UB → L1 的实际流量。", "",
              "|版本|GM→L1 B|GM→UB B|L0C→UB B|UB→L1 B|UB→GM B|", "|---|---:|---:|---:|---:|---:|"]
    for v in design["variants"]:
        lines.append(f"|v{v['id']}|{v['gm_to_l1_bytes']}|{v['gm_to_ub_bytes']}|{v['l0c_to_ub_bytes']}|"
                     f"{v['ub_to_l1_bytes']}|{v['ub_to_gm_bytes']}|")
    lines += ["", "### 逐点误差", "",
              f"v{index} 在两组输入和图回放校验中的最大绝对误差为 {worst:.4g}，最大相对误差{rel}。"
              f"逐点要求绝对误差 ≤ {ATTENTION_ATOL:g} + {ATTENTION_RTOL:g} × |参考值|。",
              "筛选时将 FP64 参考结果转为 FP32。独立交付测试用 CPU PyTorch FP64 分块计算，"
              "每个查询行在全部键上做 Softmax，覆盖全等分数、首尾峰值和并列峰值。"]
    return lines


def solution_files(design, result):
    """Canonical bytes shared by individual and cross-run deliveries."""
    choice = result["version"]
    ctx = result["case"]["context"]
    return {"solution.py": _wrapper(design, choice, ctx["backend"]).encode(),
            "test_solution.py": _test(design).encode()}


def deliver(root, design, result):
    name = "selected" if result["complete"] else "candidate"
    dest = root / name
    sources = solution_files(design, result)
    for filename, data in sources.items():
        compile(data, filename, "exec")
    dest.mkdir()
    for filename, data in sources.items():
        (dest / filename).write_bytes(data)
    save(root / "case.json", result["case"])
    save(root / "judge.json", result["judge"])
    (root / "report.md").write_text(report(design, result, root), encoding="utf-8")
    return dest


def smoke_passed(root, design):
    expected = "PASS " + str(tuple(design["tensors"][-1]["shape"]))
    text = (root / "smoke.log").read_text(encoding="utf-8", errors="replace")
    return [line for line in text.splitlines() if line.startswith("PASS ")] == [expected]


def verify_export(root, design, result):
    index = result["version"]
    name = "selected" if result["complete"] else "candidate"
    require(read_case(root / "verified.json") == dict(version=index, directory=name,
                                                       context_id=result["judge"]["context_id"]),
            "交付标识与判断不一致")
    require(all((root / name / key).read_bytes() == data for key, data in solution_files(design, result).items())
            and smoke_passed(root, design)
            and (root / "report.md").read_text(encoding="utf-8") == report(design, result, root)
            and read_case(root / "case.json") == result["case"]
            and read_case(root / "judge.json") == result["judge"], "交付文件或验收记录不一致")
