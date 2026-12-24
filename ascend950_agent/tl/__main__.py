"""python -m ascend950_agent.tl {plan,doctor,run,replay,compare,debug}"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..evaluator import require
from . import pipeline
from .compare import compare, fastest
from .debug import diagnose
from .export import deliver, smoke_passed, verify_export
from .plan import load, save, write
from .replay import replay
from .routes import inspect_routes


def describe(root, result):
    print(f"v{result['version']}  {result['judge']['bound_status']}  {result['judge']['search_action']}")
    if fastest(result) != result["version"]:
        print(f"配对降幅中位数最高为 v{fastest(result)}，尚未完成换版确认。")
    for r in result["rounds"]:
        print(f"v{r['version']}  {r['batches']} 批  {r['median_us']:.4f} μs  {r['action']}")
    print(result["judge"]["advice"])
    print(root)


def run_once(args):
    pipeline.run(args)
    design, result = replay(args.out)
    dest = deliver(args.out, design, result)
    pipeline.launch(args.out, "smoke", [sys.executable, "-B", str(dest / "test_solution.py")])
    require(smoke_passed(args.out, design), "缺少独立 PyTorch 用例的通过记录")
    save(args.out / "verified.json", dict(version=result["version"], directory=dest.name,
                                          context_id=result["judge"]["context_id"]))
    verify_export(args.out, design, result)
    describe(dest, result)


def main():
    p = argparse.ArgumentParser(description="TileLang Ascend 950 生成、调试、验证、搜索与回放")
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("plan", "run"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--spec", required=True, type=Path)
        cmd.add_argument("--out", required=True, type=Path)
    cmd.add_argument("--device", required=True, help="唯一可见设备的匿名标识")
    cmd.add_argument("--frequency", required=True, help="当前频率策略")
    cmd.add_argument("--seed", type=int, default=950)
    cmd.add_argument("--repeat-seed", type=int, help="追加一个独立输入种子并比较两轮结果")
    cmd.add_argument("--batches", type=int, default=40)
    cmd.add_argument("--rounds", type=int, default=2)
    sub.add_parser("doctor")
    sub.add_parser("routes", help="静态分析 TileLang 搬运端点，不执行输入代码").add_argument("source", type=Path)
    bridge = sub.add_parser("bridge", help="分别测量 C→V 和 V→C 的直通与 GM 中转差异")
    bridge.add_argument("root", type=Path, help="已通过验收的 MIX 实验目录")
    choice = bridge.add_mutually_exclusive_group(required=True)
    choice.add_argument("--out", type=Path, help="新建对照实验目录")
    choice.add_argument("--replay", type=Path, help="离线复算已有对照")
    check = sub.add_parser("bridge-compare", help="复核多次直通对照的稳定性")
    check.add_argument("--pair", nargs=2, type=Path, action="append", required=True,
                       metavar=("RUN", "BRIDGE"), help="原实验目录和对应的直通对照目录，可重复")
    sub.add_parser("replay").add_argument("root", type=Path)
    sub.add_parser("compare").add_argument("roots", type=Path, nargs="+")
    debug = sub.add_parser("debug")
    debug.add_argument("log", type=Path)
    debug.add_argument("--stage", default="auto")
    args = p.parse_args()
    fresh = args.mode == "run" and not args.out.exists()
    try:
        if args.mode == "bridge-compare":
            from .bridge import compare as compare_bridges
            print(json.dumps(compare_bridges(args.pair), ensure_ascii=False, indent=2))
        elif args.mode == "bridge":
            from .bridge import experiment
            data = experiment(args.root, args.out or args.replay, offline=args.replay is not None, isolated=True)
            print(json.dumps(data, ensure_ascii=False, indent=2))
        elif args.mode == "routes":
            audit = inspect_routes(args.source.read_text(encoding="utf-8-sig"))
            print(json.dumps(dict(audit, scope="source_only"), ensure_ascii=False, indent=2))
        elif args.mode == "compare":
            print(json.dumps(compare(args.roots), ensure_ascii=False, indent=2))
        elif args.mode == "debug":
            with args.log.open("rb") as f:
                first = f.read(131072)
                f.seek(max(f.tell(), args.log.stat().st_size - 131072))
                info = diagnose(args.stage, (first + f.read(131072)).decode("utf-8", errors="replace"))
            print(json.dumps(info, ensure_ascii=False, indent=2))
        elif args.mode == "doctor":
            chip = pipeline.probe()
            from .runtime import environment
            meta = environment()
            require(meta["runtime_soc"] == chip, "运行时设备与 asys 不符")
            print(json.dumps(dict(meta, arch=3510), ensure_ascii=False, indent=2))
        elif args.mode == "plan":
            design = load(args.source, args.spec)
            write(args.out, design)
            print(f"{design['kind']}  {len(design['variants'])} 个候选  {args.out / 'design.md'}")
        elif args.mode == "run":
            if args.repeat_seed is None:
                run_once(args)
            else:
                require(0 <= args.repeat_seed < 2**32 and args.seed != args.repeat_seed, "复测种子须不同且在 uint32 内")
                args.out.mkdir(exist_ok=False, parents=True)
                roots = []
                for seed in (args.seed, args.repeat_seed):
                    root = args.out / f"seed-{seed}"
                    run_once(argparse.Namespace(**{**vars(args), "seed": seed, "out": root}))
                    roots.append(root)
                summary = compare(roots)
                save(args.out / "comparison.json", summary)
                print(summary["advice"])
        else:
            design, result = replay(args.root)
            if (args.root / "verified.json").exists():
                verify_export(args.root, design, result)
            else:
                print("未完成独立交付验收，仅复核实验。")
            if not (args.root / "timing-digests.json").exists():
                print("历史实验缺少逐批摘要，仅复算统计量与判定。")
            describe(args.root, result)
    except (OSError, ImportError, SyntaxError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            RuntimeError, OverflowError, subprocess.SubprocessError) as exc:
        if fresh and args.out.is_dir() and not (args.out / "failure.json").exists():
            save(args.out / "failure.json", diagnose("run", str(exc)))
        p.error(f"{args.mode} 未通过。{exc}")


if __name__ == "__main__":
    main()
