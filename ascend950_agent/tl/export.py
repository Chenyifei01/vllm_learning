"""Export a shape-checked inference module, an independent Torch test and evidence."""
from statistics import median

from ..evaluator import require
from ..judge import read_case
from .plan import ATOL, RTOL, save
from .softmax_contract import ROW_ATOL


def _wrapper(design, index, backend):
    v = design["variants"][index]
    shapes = [tuple(t["shape"]) for t in design["tensors"] if t["io"] == "read"]
    bits, allocation = 32, "torch.empty_like(inputs[0])"
    if design["kind"] == "matmul_relu":
        bits = 16
        output = (design["m"], design["n"])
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
    lines = [f"# {design['query']['operator']} · TileLang 实验", "",
             f"本轮保留 v{i}，{v['mode']}，逻辑块 {v['blocks']}，tile {v['tile']}，流水级数 {v['stages']}。",
             f"独立计时中位数 {times['median']:.4f} μs。{judge['bound_status']} / {judge['search_action']}。",
             judge["advice"], "", "计时为预热后的 NPU 图回放，每批 32 次启动，不含 Python 编译、主机拷贝和采集开销。",
             "在每轮确认前冻结版本、顺序与输入。区间按预设最大轮数及本轮候选数校正。", "",
             "|确认轮|基线|批次|独立中位数 μs|判断|", "|---|---|---:|---:|---|"]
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
    mixed = design["kind"] == "matmul_relu"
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
    if mixed:
        records = read_case(root / "checks.json")["entries"]
        calls = records[str(i)]["artifact"]["routes"]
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
                         f"{item['l0c_to_ub_bytes']}|{records[str(k)]['status']}|")
        lines += ["", "筛选时使用可精确累加的二进制小数，要求与 FP64 参考逐点相等。"
                  "独立交付测试额外检查随机 FP16 输入，误差限按 FP32 累加长度和绝对乘积和计算。"]
    elif design["kind"] == "softmax" and (root / "feedback.json").exists():
        lines += ["", "|版本|模式|逻辑块|流水级数|归一化|校验结果|", "|---|---|---:|---:|---|---|"]
        checks = read_case(root / "checks.json")["entries"]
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
        if d.get("first_attempt"):
            lines.append("- 首次计数异常，已保留原始记录。此处使用一次独立补采。")
        if d["issue"]:
            lines.append("- " + d["issue"])
        elif mixed:
            m = d["metrics"]
            lines.append(f"- v{k} 的 GM → L1 和 L0C → GM 计数为 {m['gm_to_l1_kb']:.2f} KB 和 "
                         f"{m['l0c_to_gm_kb']:.2f} KB。AIC 的 Cube、FixPipe 和 AIV 的 Vector 平均耗时"
                         f"依次为 {m['aic_cube_mean_us']:.4f}、{m['aic_fixpipe_mean_us']:.4f}、"
                         f"{m['aiv_vec_mean_us']:.4f} μs，流水可重叠。")
        elif design["kind"] == "softmax":
            m = d["metrics"]
            if all(field in m for field in ("aiv_vec_mean_us", "aiv_mte2_mean_us", "gm_to_ub_kb")):
                lines.append(f"- v{k} 每个逻辑块的向量和输入搬运平均耗时分别为 "
                             f"{m['aiv_vec_mean_us']:.4f} 和 {m['aiv_mte2_mean_us']:.4f} μs，"
                             f"GM 到 UB 总计 {m['gm_to_ub_kb']:.2f} KB。各流水可重叠。")
        elif d["experiment"]:
            hint = d["experiment"]
            lines.append(f"- {hint.get('basis', '')} 提示可验证的假设。{hint.get('change', '')}")
    checks = read_case(root / "checks.json")["entries"]
    for k, c in checks.items():
        if c["status"] != "pass":
            lines.append(f"- v{k} 已排除。{c['diagnosis']['message']}")
    if design["kind"] == "softmax":
        lines += ["", "交付测试以 PyTorch FP64 Softmax 为参考，要求概率有限且位于 [0, 1]，"
                  f"每行概率和与 1 的绝对偏差不超过 {ROW_ATOL:g}。"]
    lines += ["", "每个入选版本均通过两种输入和图回放校验，检查输入未被改写及输出前后保护区。"
              "保护区无法覆盖所有非法读取。结论仅限本次形状、后端与热态协议。"]
    return "\n".join(lines) + "\n"


def deliver(root, design, result):
    choice = result["version"]
    ctx = result["case"]["context"]
    name = "selected" if result["complete"] else "candidate"
    dest = root / name
    sources = {"solution.py": _wrapper(design, choice, ctx["backend"]), "test_solution.py": _test(design)}
    for filename, text in sources.items():
        compile(text, filename, "exec")
    dest.mkdir()
    for filename, text in sources.items():
        (dest / filename).write_bytes(text.encode())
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
    require((root / name / "solution.py").read_bytes() ==
            _wrapper(design, index, result["case"]["context"]["backend"]).encode()
            and (root / name / "test_solution.py").read_bytes() == _test(design).encode()
            and smoke_passed(root, design)
            and (root / "report.md").read_text(encoding="utf-8") == report(design, result, root)
            and read_case(root / "case.json") == result["case"]
            and read_case(root / "judge.json") == result["judge"], "交付文件或验收记录不一致")
