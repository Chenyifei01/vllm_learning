"""Run with python -m ascend950_agent.rmsnorm from the repository root."""

import argparse
import json
import subprocess
from pathlib import Path

from ..judge import human
from .board import collect
from .policy import plan
from .replay import replay
from .simulator import inspect, simulate


def main():
    p = argparse.ArgumentParser(description="950DT FP32 RMSNorm 搜索和独立确认")
    subs = p.add_subparsers(dest="action", required=True)
    preview = subs.add_parser("plan", help="只预览 Golden 契约、工作量和候选方案")
    preview.add_argument("--aiv", type=int, required=True)
    sim = subs.add_parser("simulate", help="用 msOpProf 仿真器验证单核双行与行尾，不提供实测计时")
    sim.add_argument("--out", type=Path, required=True)
    sim.add_argument("--versions", type=int, nargs="+", default=list(range(9)))
    trace = subs.add_parser("trace", help="复核单核仿真的搬运量与重叠")
    trace.add_argument("directory", type=Path)
    board = subs.add_parser("collect", help="在可见设备 0 编译并完成搜索")
    board.set_defaults(soc="Ascend950DT")
    board.add_argument("--device", required=True, help="测试设备的本地标识")
    board.add_argument("--frequency", required=True, help="频率策略标识")
    board.add_argument("--seed", type=int, default=950)
    board.add_argument("--out", type=Path, required=True)
    board.add_argument("--batches", type=int, default=40, help="每项独立确认的批数，20 到 128")
    for parser in (preview, board):
        parser.add_argument("--rows", type=int, default=4096)
    offline = subs.add_parser("replay", help="离线从原始记录重算每步选择和最终判断")
    offline.add_argument("directory", type=Path)
    for parser in (board, offline):
        parser.add_argument("--json", action="store_true")
    args = p.parse_args()
    try:
        if args.action == "trace":
            print(json.dumps(inspect(args.directory), ensure_ascii=False, indent=2))
            return
        if args.action == "simulate":
            print(json.dumps(simulate(args.out, args.versions), ensure_ascii=False, indent=2))
            return
        if args.action == "plan":
            print(json.dumps(plan(args.rows, args.aiv), ensure_ascii=False, indent=2))
            return
        result = collect(args) if args.action == "collect" else replay(args.directory)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            human(result)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError,
            subprocess.SubprocessError) as exc:
        p.error(f"实验未通过复核。{exc}")


if __name__ == "__main__":
    main()
