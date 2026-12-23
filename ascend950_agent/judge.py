"""CLI for the Ascend 950 performance judge. Run with Python 3.10+."""

import argparse
import json
from pathlib import Path

if __package__:
    from .calibration import with_reference
    from .evaluator import context_id, evaluate, require
    from .msopprof_reader import read_profile
else:
    from calibration import with_reference
    from evaluator import context_id, evaluate, require
    from msopprof_reader import read_profile


def read_case(path):
    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result, f"{path} 有重复键 {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def diagnose(directory):
    profile = read_profile(directory)
    pipe = profile["pipe"]
    notes = profile["observations"]
    reads = profile["memory"].get("read_main_memory_datas(KB)")
    if reads:
        total = reads["mean"] * reads["count"]
        notes.append(f"主存读取计数合计 {total:,.1f} KB（{reads['count']} 条有效明细）。"
                     "用同一输入比较必要读取、实际读取与缓存命中。")
    checks = {
        "aiv_vec_ratio": "核对 SIMD 指令、重复 Cast 与依赖链，减少一遍计算后复测墙钟。",
        "aiv_mte2_ratio": "检查重复加载和段长，对比同读写比例搬运基准，再检查流水重叠。",
        "aiv_mte3_ratio": "核对必要输出、碎片写回和尾部排空时间，单独改变写回粒度。",
        "aiv_scalar_ratio": "检查逐元素控制与地址计算，比较 SIMD 或 SIMT 实现的计时。",
    }
    observed = [k for k in checks if k in pipe and pipe[k]["mean"] > 0]
    if observed:
        top = max(observed, key=lambda k: pipe[k]["mean"])
        notes.append("按占比提出待验证假设。请" + checks[top])
    if "aic_cube_ratio" in pipe:
        notes.append("对照实际矩阵形状与补齐量，检查 L1/L0 复用和 Cube 等待数据的时间。")
    return {"directory": str(directory), "bound_status": "INSUFFICIENT_EVIDENCE",
            "search_action": "COLLECT_EVIDENCE", "eligible_near_bound": False, **profile}


def run(cases, directories, gap=0.05, min_gain=0.02):
    require(0 < gap < 1 and 0 < min_gain < 1, "阈值请用 0 与 1 之间的小数")
    require(len({case["id"] for case in cases}) == len(cases), "用例 id 重复")
    # One interval per incumbent, three per candidate (base, candidate, paired gain).
    count = sum(1 + 3 * len(c.get("search", {}).get("trials", [])) for c in cases)
    alpha = 0.05 / max(1, count)
    results = [evaluate(c, gap=gap, min_gain=min_gain, alpha=alpha) for c in cases]
    profiles = [diagnose(directory) for directory in directories]
    return {
        "policy": {"max_gap": gap, "min_gain": min_gain, "family_alpha": 0.05,
                   "interval_alpha": alpha},
        "all_listed_cases_near_bound": bool(results) and all(r["eligible_near_bound"] for r in results),
        "cases": results, "profiles_diagnostic_only": profiles,
    }


def human(report):
    for r in report["cases"]:
        origin = "模拟推演，不能验收" if r["origin"] == "demo" else "实板声明"
        print(f"\n{r['id']}  ·  {r['context']['soc']}  ·  {origin}")
        print(f"{r['bound_status']}  /  {r['reference_status']}  →  {r['search_action']}")
        stats = r["timing_us"]
        if stats["median"] is not None:
            print(f"独立计时声明 {stats['n']} 批，中位数 {stats['median']:.4g} μs，"
                  f"区间 {stats['interval'] or '不足以计算'}")
        for kind, row in r["dominant"].items():
            print(f"  {kind:<10} {row['resource']}  {row['us']:.5g} μs")
        if r["remaining_reduction_upper"] is not None:
            print(f"在所给物理假设下，剩余耗时降幅上限 {r['remaining_reduction_upper']:.2%}")
        for t in r["trials"]:
            print(f"  {t['build']}  {t['direction']}  {t['decision']}")
        for note in dict.fromkeys(r["evidence_gaps"] + r["warnings"]):
            print(f"  · {note}")
        print(r["advice"])
    if report["cases"]:
        print("\n列出的实板场景全部达到目标" if report["all_listed_cases_near_bound"]
              else "\n未确认全部场景达到实板目标")
    for p in report["profiles_diagnostic_only"]:
        info = p["basic"]
        print(f"\n{p['directory']}  ·  {info.get('op_name', '未知算子')}")
        print("INSUFFICIENT_EVIDENCE  ·  单次诊断，未参与性能验收")
        if "task_duration_us" in info:
            print(f"Task Duration {info['task_duration_us']:.4f} μs")
        for note in p["observations"] + p["warnings"]:
            print(f"  · {note}")


def main():
    parser = argparse.ArgumentParser(description="Ascend 950 算子性能评估和停止决策")
    parser.add_argument("cases", nargs="*", type=Path, help="每个 JSON 对应一个冻结的实现场景")
    parser.add_argument("--profile", action="append", type=Path, default=[], help="单次上板 CSV 目录，可重复")
    parser.add_argument("--calibration", type=Path, action="append", help="匹配原始微基准记录，实板请重复指定至少两轮")
    parser.add_argument("--gap", type=float, default=0.05, help="最大剩余耗时降幅目标，默认 0.05")
    parser.add_argument("--min-gain", type=float, default=0.02, help="有意义的候选降幅，默认 0.02")
    parser.add_argument("--json", action="store_true", help="输出可供 Agent 读取的 JSON")
    parser.add_argument("--context-id", action="store_true", help="只计算场景标识，用于采集前绑定")
    args = parser.parse_args()
    if not args.cases and not args.profile:
        parser.error("请提供用例文件或 --profile 目录")
    try:
        cases = [read_case(path) for path in args.cases]
        if args.context_id:
            require(len(cases) == 1 and not args.profile and not args.calibration, "计算场景标识时请传入一个用例")
            print(context_id(cases[0]))
            return
        if args.calibration:
            require(cases, "需要可匹配的目标用例")
            db, *replicas = [read_case(path) for path in args.calibration]
            source = ", ".join(map(str, args.calibration))
            cases = [with_reference(case, db, source, replicas) for case in cases]
        report = run(cases, args.profile, args.gap, args.min_gain)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            human(report)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError) as error:
        parser.error(f"输入无效，未作判定。{error}")


if __name__ == "__main__":
    main()
