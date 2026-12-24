"""One offline experiment. All suggestions remain separate from acceptance evidence."""

import hashlib
import json
import re
from pathlib import Path

from ..evaluator import require, valid_text
from ..judge import read_case
from ..msopprof_reader import transfer_warning
from . import cannbot
from .design import describe, design
from .emit import emit
from .graph import analyze
from .memory import recall, signature
from .profiling import compare_profiles, observe


def sha(value):
    return hashlib.sha256(value).hexdigest()


def _check(spec):
    require(isinstance(spec, dict) and set(spec) <= {"operator", "function", "inputs", "target"},
            "规格仅支持 operator、function、inputs、target")
    require(isinstance(spec.get("operator"), str) and
            re.fullmatch(r"[\w.-]{1,100}", spec["operator"]), "需要明确的算子名")
    target = spec["target"]
    require(isinstance(target, dict) and set(target) <= {"soc", "aic", "aiv", "ub_budget_bytes"}
            and target.get("soc") in {"Ascend950DT", "Ascend950PR"}, "需明确目标 SKU 和可用预算")
    if "aic" in target:
        require(type(target["aic"]) is int and 0 < target["aic"] <= 2**31, "aic 需要正整数")
    require(isinstance(spec["inputs"], dict), "inputs 应为张量名到规格的映射")
    for t in spec["inputs"].values():
        require(isinstance(t, dict) and set(t) == {"shape", "dtype"}, "只支持 shape 和 dtype 描述的连续 ND 输入")


def profiles(directories, tools=None):
    require(1 <= len(directories) <= 2, "请选择一份或两份单 kernel 采集")
    data = observe(directories[0]) if len(directories) == 1 else compare_profiles(*directories)
    reports = [data] if len(directories) == 1 else [data["left"], data["right"]]
    for folder, report in zip(directories, reports):
        if tools:
            report["crosscheck"] = cannbot.crosscheck(tools, folder, report["basic"])
        report["csv_sha256"] = {p.name: sha(p.read_bytes()) for p in sorted(folder.glob("*.csv"))}
    return data


def _next(desc, layout, notes, linked):
    common = dict(controls="冻结输入、精度、构建选项、时钟策略和预热协议。一次只改一项。",
                  verification="先对照 Golden 检查全量输出和边界，再做随机交替的独立配对计时。",
                  falsifier="计数器未按预期变化，或在精度通过后配对收益仍未达标，就撤销该假设。")
    if layout["status"] != "PROVISIONAL":
        reasons = {
            "NEEDS_DESIGN": layout["domain"].get("reason"),
            "NEEDS_BUDGET": "补充流可用 AIV 数和扣除保留空间后的数据缓冲预算。",
            "REVIEW_ALLOCATION": "复核生存期、槽位和读写先后约束，重新配槽。",
            "REPLAN_SPLIT": "整行预算不足。按列拆分，先完成部分归约与全行合并，再生成依赖结果。",
        }
        return dict(common, direction="design", change=reasons[layout["status"]],
                    expected="给出满足边界、依赖与容量约束的候选。", basis="model")
    options = []
    base = layout["candidates"][0]
    for c in layout["candidates"][1:]:
        if c["reuse"] and c["buffers"] == 1:
            saved = base["plan_read_bytes"] - c["plan_read_bytes"]
            if saved > 0:
                options.insert(0, dict(direction="tiling", base=base["id"], candidate=c["id"],
                                       change="只将广播输入从每个 tile 加载改为每个工作块加载。",
                                       expected=f"GM 到 UB 的计划读取减少 {saved:,} B。核对实际计数。"))
        if c["buffers"] == 2 and not c["reuse"] and c["tiles"] > layout["partition"]["blocks"]:
            options.append(dict(direction="pipeline", base=base["id"], candidate=c["id"],
                                change="固定 tile 和分核，比较同一组输入输出队列的单缓冲与双缓冲。",
                                expected="总读写量不变，检查搬运和计算重叠是否增加。"))
    if desc["family"] in ("reduction", "softmax"):
        options.append(dict(direction="algorithm", change="固定分核，在容差允许时对照单链归约与多链部分归约。",
                            expected="向量依赖等待缩短，复验合并顺序带来的舍入差异。"))
    if base["tile_units"] > 1:
        options.append(dict(direction="tiling", change="固定核数，减小每次搬运量，检查尾块与发射次数的权衡。",
                            expected="核间耗时差缩小，额外发射未抵消收益。"))
    options.append(dict(direction="measure", change="在相同的启动协议下，增加最小拷贝对照并测量任务开销。",
                        expected="可区分小任务的固定开销和随数据规模增长的部分。"))
    if linked:
        hint = linked["experiment"]
        signal = hint.get("basis", "")
        match = None
        if signal.endswith("_max_over_mean") and layout["partition"]["blocks"] > 1:
            match = hint
        elif signal == "aiv_scalar_mean_us":
            match = hint
        elif signal in {"aiv_vec_mean_us", "aiv_mte2_mean_us", "aiv_mte3_mean_us"}:
            match = next((o for o in options if o["direction"] == hint["direction"]), None)
        if match:
            return {**common, **match, "basis": "profile", "signal": signal}
    for n in notes:
        if n["scope"] == "exact" and n["decision"] == "BETTER":
            match = next((o for o in options if o["direction"] == n["direction"]), None)
            if match:
                return dict(common, **match, basis="history", evidence_id=n["id"])
    return dict(common, **options[0], basis="model")


def _bind(folder, binding, report, profile):
    """Explicit collector provenance is required before a profile changes priorities."""
    if not binding:
        return False
    link = read_case(binding)
    basic = profile["basic"]
    require(link.get("scenario_id") == report["scenario_id"] and valid_text(link.get("build"))
            and valid_text(link.get("kernel")) and link["kernel"] == basic.get("op_name")
            and link.get("csv_sha256") == profile["csv_sha256"] and profile["csv_sha256"],
            f"{folder.name} 缺少可核对的场景、构建、kernel 或 CSV 标识")
    if basic.get("soc"):
        require(basic["soc"].split("_")[0] == report["query"]["soc"], "采集 SKU 与目标冲突")
    require(link.get("blocks") == report["design"].get("partition", {}).get("blocks")
            and str(link["blocks"]) == basic.get("block_dim"), "采集分块与计划不符")
    profile["binding"] = link
    if report["design"]["codegen_supported"] and link["kernel"] in ("generated_op_v0", "generated_op_v1"):
        issue = transfer_warning(profile["metrics"].get("gm_to_ub_kb"), report["analysis"]["traffic"]["read"])
        if issue:
            profile["warnings"].append(issue)
            profile["experiment"] = None
            return False
    return True


def prepare(source, spec, *, tools=None, memory=None, profile=None, binding=None):
    _check(spec)
    require(profile or not binding, "提供 binding 时必须同时提供采集目录")
    graph = analyze(source, spec["inputs"], function=spec.get("function", "golden"))
    desc = describe(graph)
    target = spec["target"]
    source_sha = sha(source.encode())
    identity = sha(json.dumps([source_sha, spec], sort_keys=True, allow_nan=False).encode())
    auditor = (lambda req: cannbot.audit(tools, req)) if tools else None
    layout = design(graph, desc, target, identity, auditor)
    primary = graph["tensors"][0]
    family = desc["family"]
    query = dict(operator=spec["operator"], family=family, soc=target["soc"],
                 signature=signature(graph["tensors"]),
                 dtype=primary["dtype"], layout="ND", shape="x".join(map(str, primary["shape"])) or "scalar",
                 mode={"matmul": "CUBE", "mixed": "MIX"}.get(family, "SIMD"))
    notes = recall(memory, query) if memory else []
    result = dict(schema="ascend950.offline.v1", scenario_id=identity, source_sha256=source_sha,
                  spec=spec, query=query, graph=graph, analysis=desc, design=layout, memory=notes,
                  origin="offline", bound_status="INSUFFICIENT_EVIDENCE", eligible_near_bound=False,
                  search_action="COLLECT_EVIDENCE", profile_linked=False)
    result["handoff"] = dict(
        analyst=dict(outputs=["graph", "analysis"], review="核对原公式、广播维度、归约顺序和输入范围。"),
        designer=dict(outputs=["design"], review="逐个核对尾块、数据槽、精度与 API 约束。"),
        developer=dict(generated=layout["codegen_supported"], verified_on_device=False,
                       constraints="保持输入顺序、布局和输出语义。仅改变 next 指定的变量。"),
        reviewer=dict(required=["golden", "boundary", "memory_safety", "paired_holdout"],
                      acceptance="ascend950_agent.judge", ready=False))
    if profile:
        result["profile"] = profiles([profile], tools)
        result["profile_linked"] = _bind(profile, binding, result, result["profile"])
    result["next"] = _next(desc, layout, notes, result.get("profile") if result["profile_linked"] else None)
    result["checks"] = [
        "按原始输入输出顺序复核 dtype、连续布局、广播轴和常量。确认不存在别名写回。",
        "覆盖最小形状、不均分核、非对齐尾和 tile 边界两侧。形状变化后重新生成方案。",
        "核对设备实际资源、对齐、API 支持和内存安全。检查编译产物及队列同步。",
    ]
    if "Reduction" in desc["tags"]:
        result["checks"].append("归约跨分片时先合并部分量，比较累加高精度参考和极端输入。")
    if "NumericalStable" in desc["tags"]:
        result["checks"].append("对照零附近、极值与非有限输入的既定语义，检查溢出和消差。")
    if family == "softmax":
        result["checks"].append("复核按行减最大值的顺序，检查每行总和与全掩码行的契约。")
    return result


def _markdown(r):
    d, g, a, plan = r["design"], r["graph"], r["analysis"], r["next"]
    text = [f"# {r['query']['operator']} 离线设计", "",
            f"{r['query']['soc']} · {r['query']['shape']} · {r['query']['dtype']} · {a['family']}", "",
            "**仅用于规划实验。尚无当前实现的实板精度与独立计时，不能判断接近物理极限。**", "",
            "## 先验证一个假设", "", plan["change"], "", plan["expected"], "", plan["falsifier"],
            "", plan["controls"] + plan["verification"], "", "## Golden 与工作量", "",
            f"逻辑读取 {a['traffic']['read']:,} B，写回 {a['traffic']['write']:,} B。广播输入按唯一张量计一次。", "",
            "|节点|操作|依赖|形状|类型|属性|", "|---|---|---|---|---|---|"]
    for n in g["nodes"]:
        text.append(f"|{n['id']}|{n['op']}|{', '.join(n['args'])}|{n['shape']}|{n['dtype']}|{n['attrs']}|")
    text.extend(["", "## 分核与缓冲", "", f"当前状态为 `{d['status']}`。"])
    if d.get("partition"):
        p = d["partition"]
        unit = "64 个元素" if d["domain"]["unit"] == "group64" else "一行"
        text += [f"以{unit}为单位，分配 {p['blocks']} 个工作块，每块 {p['units_per_block']} 个单位，"
                 f"前 {p['extra_blocks']} 块各多一个。最后一组按有效元素读写。"]
    if d.get("evidence"):
        ev = d["evidence"]["result"]
        text += [f"CANNBot 配槽复算为 {ev['status']}，未融合峰值 {ev['baseline']['P_baseline']}，"
                 f"配槽后峰值 {ev['physical']['P']}，共 {ev['allocation']['slots']} 个槽。"]
    if d["candidates"]:
        text += ["", "|候选|每次单位数|缓冲数|广播驻留|数据缓冲 B|计划读取 B|计划写回 B|",
                 "|---|---:|---:|---|---:|---:|---:|"]
        for c in d["candidates"]:
            text.append(f"|{c['id']}|{c['tile_units']}|{c['buffers']}|{'是' if c['reuse'] else '否'}|"
                        f"{c['total_bytes']:,}|{c['plan_read_bytes']:,}|{c['plan_write_bytes']:,}|")
        text += ["", "预算仅覆盖已建模的数据槽。归约工作区、系统保留量和寄存器压力需单独复核。"]
    if "profile" in r:
        text += ["", "## 历史采集", "", "采集与本计划已关联，仍需独立确认。" if r["profile_linked"]
                 else "采集仅作旁证，未影响方案排序。", *r["profile"]["warnings"]]
    text.extend(["", "## 交给实现与评审", "", *["- " + item for item in r["checks"]]])
    if r.get("generated"):
        text += ["", "候选头文件要分别编译，入口和实参顺序见 plan.json 的 generated 字段。"]
        if r.get("host_check"):
            item = r["host_check"]["results"][0]
            text += [f"主机同步模拟通过。每个候选按 {item['blocks']} 块执行，对照 NumPy 计算图逐项核对 "
                     f"{item['checked']:,} 个输出。仍需 BiSheng 编译、实板精度与计时。"]
    else:
        text += ["", "本次只生成设计。实现前按 plan.json 的 handoff 逐项核对约束。"]
    text += ["", f"历史建议共 {len(r['memory'])} 条。未将历史数字计入判定。",
             "", f"场景标识为 `{r['scenario_id']}`。"]
    return "\n".join(text) + "\n"


def artifacts(result, check_host=False):
    d, graph = result["design"], result["graph"]
    files, generated = {}, []
    if d["codegen_supported"]:
        for c in d["candidates"]:
            name = f"generated_{c['id']}.h"
            header = emit(graph, tile=c["tile_units"] * 64, buffers=c["buffers"],
                          elements=d["domain"]["valid_elements"])
            files[name] = header
            generated.append(dict(file=name, entry="generated_op", blocks=d["partition"]["blocks"],
                                  args=[t["name"] for t in graph["tensors"]], sha256=sha(header.encode())))
    report = {**result, "generated": generated}
    if check_host:
        from .host import check
        report["host_check"] = check(graph, d, files)
    files["plan.json"] = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    files["design.md"] = _markdown(report)
    if "evidence" in d:
        block = json.dumps(d["evidence"], ensure_ascii=False, allow_nan=False, indent=2)
        files["buffers.md"] = "\x60\x60\x60regbase-evidence\n" + block + "\n\x60\x60\x60\n"
    return report, files


def write_plan(folder, result, *, check_host=False):
    """Generate only after validation. A fresh run directory cannot overwrite a previous plan."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"已存在 {folder}，请选择新目录或用 --verify 复核")
    report, files = artifacts(result, check_host)
    folder.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        with (folder / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(content)
    return report


def verify(folder, result, *, check_host=False):
    """Recompute independently, including optional third-party checks and emitted bytes."""
    report, files = artifacts(result, check_host)
    for name, content in files.items():
        require((folder / name).read_bytes() == content.encode("utf-8"), f"{name} 与重算结果不同")
    actual = {p.name for p in folder.glob("generated_*.h")}
    require(actual == {item["file"] for item in report["generated"]}, "存在未登记的候选头文件")
    require((folder / "buffers.md").exists() == ("buffers.md" in files), "配槽复算选项不一致")
    return dict(verified=True, files=list(files), scenario_id=report["scenario_id"],
                eligible_near_bound=False)
