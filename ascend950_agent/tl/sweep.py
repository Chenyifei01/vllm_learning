"""Inspect FlashAttention query lengths and export replayable specs without a device."""
from copy import deepcopy

from ..evaluator import require
from ..judge import read_case
from .plan import make, save, signature


def _row(design, spec):
    tiles = design["m"] // 128
    blocks = design["variants"][0]["blocks"]
    schedule = design.get("query_schedule", {})
    uniform = schedule.get("uniform_blocks", blocks)
    loads = schedule.get("tiles_by_block", [tiles // blocks] * blocks)
    require(all(v["blocks"] == blocks for v in design["variants"])
            and len(loads) == blocks and sum(loads) == tiles and min(loads) > 0
            and max(loads) - min(loads) <= 1, "初始查询块分配不完整")
    return dict(m=design["m"], tiles=tiles, uniform_blocks=uniform, blocks=blocks,
                uniform_rounds=tiles // uniform, rounds=max(loads), tiles_by_block=loads,
                plan_sha256=signature(design), spec_sha256=signature(spec))


def _render(report):
    lines = ["# FlashAttention 查询长度与分核", "",
             f"固定 N={report['n']}、D=128，可用 AIC 为 {report['aic']} 个。每个查询块含 128 行。",
             "轮数按工作量最大的逻辑块计算。此表仅检查静态分配，时延和精度仍需逐个规格上板确认。", "",
             "|M 与规格|查询块|等分逻辑块|等分最多轮数|初始逻辑块|初始最多轮数|每块工作量|",
             "|---:|---:|---:|---:|---:|---:|---|"]
    for row in report["rows"]:
        loads = row["tiles_by_block"]
        label = "，".join(f"{loads.count(n)} 块各 {n} 轮" for n in sorted(set(loads)))
        lines.append(f"|[{row['m']}](m{row['m']}.json)|{row['tiles']}|{row['uniform_blocks']}|"
                     f"{row['uniform_rounds']}|{row['blocks']}|{row['rounds']}|{label}|")
    return "\n".join(lines) + "\n"


def analyze(source, spec, query_rows, *, out=None, verify=None):
    require(not (out and verify), "新建与校验不能同时使用")
    require(query_rows and all(type(m) is int and 0 < m <= 16384 and m % 128 == 0 for m in query_rows)
            and len(set(query_rows)) == len(query_rows), "查询长度应互不重复，为 128 的正整数倍且不超过 16384")
    golden = source.read_text(encoding="utf-8-sig")
    original = read_case(spec)
    base = make(golden, original)
    require(base["kind"] == "attention", "查询长度检查仅支持单头 FlashAttention")
    query = base["tensors"][0]["name"]
    rows, files = [], {}
    for m in query_rows:
        case = deepcopy(original)
        case["inputs"][query]["shape"][0] = m
        design = make(golden, case)
        require(design["kind"] == "attention" and design["m"] == m and design["n"] == base["n"],
                "规格变化后无法保持原有注意力语义")
        rows.append(_row(design, case))
        files[f"m{m}.json"] = case
    report = dict(schema="tl-query-sweep-v1", golden=base["golden"], source_spec_sha256=signature(original),
                  aic=base["target"]["aic"], n=base["n"], rows=rows)
    files["sweep.json"] = report
    markdown = _render(report)
    if out:
        out.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            save(out / name, data)
        (out / "report.md").write_text(markdown, encoding="utf-8")
    if verify:
        require({p.name for p in verify.glob("m*.json")} == set(files) - {"sweep.json"}
                and all(signature(read_case(verify / name)) == signature(data) for name, data in files.items())
                and (verify / "report.md").read_text(encoding="utf-8") == markdown,
                "分核报告或导出规格与复算结果不一致")
    return report
