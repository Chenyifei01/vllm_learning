"""Run python -m ascend950_agent.offline --help."""

import argparse
import json
import subprocess
from pathlib import Path

from ..judge import read_case
from . import cannbot
from .agent import prepare, profiles, verify, write_plan
from .memory import FAMILIES, remember


def main(argv=None):
    parser = argparse.ArgumentParser(description="950 离线算子规划。不会运行 Golden 或访问设备")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="只检查本机的 CANNBot 工具和角色文件")
    planner = commands.add_parser("plan", help="解析 Golden、推导分块并生成候选或待办项")
    planner.add_argument("source", type=Path)
    planner.add_argument("--spec", required=True, type=Path)
    destination = planner.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path, help="全新的输出目录")
    destination.add_argument("--verify", type=Path, help="只读复算已有目录，需原始输入和相同的工具选项")
    planner.add_argument("--memory", type=Path, help="从已确认的独立实验中检索描述")
    planner.add_argument("--check-host", action="store_true", help="用 g++ 和 NumPy 验证新生成的头文件")
    planner.add_argument("--profile", type=Path, help="历史单 kernel CSV 目录")
    planner.add_argument("--binding", type=Path, help="仅已绑定当前场景的采集影响实验排序")
    profile = commands.add_parser("profile", help="复核一份历史采集或并列比较两份")
    profile.add_argument("directories", type=Path, nargs="+")
    for cmd in (doctor, planner, profile):
        cmd.add_argument("--skills-dir", type=Path, default=cannbot.skills_dir(), help="可信的本地技能根目录")
        if cmd != doctor:
            cmd.add_argument("--cannbot", action="store_true", help="运行本地配槽校验或 msOpProf 离线解析")
    record = commands.add_parser("remember", help="从原始实板 case 复核一项配对实验")
    record.add_argument("case", type=Path)
    record.add_argument("--memory", type=Path, required=True)
    record.add_argument("--family", choices=FAMILIES, required=True)
    for key in ("build", "change", "hypothesis"):
        record.add_argument("--" + key, required=True)
    args = parser.parse_args(argv)
    try:
        tools = args.skills_dir if getattr(args, "cannbot", False) else None
        if args.command == "doctor":
            result = cannbot.inventory(args.skills_dir)
        elif args.command == "profile":
            result = profiles(args.directories, tools)
        elif args.command == "remember":
            result = remember(args.memory, read_case(args.case), build=args.build, change=args.change,
                              hypothesis=args.hypothesis, family=args.family)
        else:
            data = prepare(args.source.read_text(encoding="utf-8-sig"), read_case(args.spec), tools=tools,
                           memory=args.memory, profile=args.profile, binding=args.binding)
            if args.verify:
                print(json.dumps(verify(args.verify, data, check_host=args.check_host), ensure_ascii=False, indent=2))
                return
            plan = write_plan(args.out, data, check_host=args.check_host)
            result = dict(out=str(args.out), scenario_id=plan["scenario_id"], status=plan["design"]["status"],
                          family=plan["analysis"]["family"], candidates=len(plan["design"]["candidates"]),
                          generated=plan["generated"], host_check=plan.get("host_check"),
                          next=plan["next"], search_action=plan["search_action"],
                          profile_linked=plan["profile_linked"], eligible_near_bound=False)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError, OverflowError,
            subprocess.SubprocessError) as exc:
        parser.error(f"离线分析未完成。{exc}")


if __name__ == "__main__":
    main()
