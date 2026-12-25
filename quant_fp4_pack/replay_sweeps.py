"""Reconstruct each search command from its validated paired rows."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from summarize import load, validate

HERE = Path(__file__).resolve().parent
PRIMED = {"prime", "confirm", "remaining", "short"}


def arguments(path):
    groups = load(path)
    shapes = {}
    directions = {}
    variants = None
    for key, series in groups.items():
        if validate(key, series) != (2, 7):
            raise ValueError(f"Unexpected pairing in {path}")
        m, k, direction, _, _ = key
        shapes[f"{m}x{k}"] = None
        directions[direction] = None
        if variants is None:
            variants = list(series)
        if list(series) != variants:
            raise ValueError("Inconsistent order or versions")
    if len(groups) != len(shapes) * len(directions):
        raise ValueError("Cannot express this experiment with a single shape list")
    if path.stem == "paired":
        # This experiment predates the change to the pack write policy.
        # The public op at the time used exactly the V5 schedule.
        variants[variants.index("current")] = "V5"
    return [
        *(["--prime"] if path.stem in PRIMED else []),
        "--versions",
        *variants,
        "--shapes",
        *shapes,
        "--directions",
        *directions,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", action="store_true", help="Default prints commands")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    paths = {p.stem: p for p in sorted((HERE / "sweeps").glob("*.csv"))}
    if args.run:
        args.output.mkdir(exist_ok=True, parents=True)
    for name in args.only or paths:
        path = paths[name]
        cmd = [
            sys.executable,
            str(HERE / "benchmark.py"),
            *arguments(path),
            "--output",
            str(args.output / path.name),
        ]
        print(shlex.join(cmd), flush=True)
        if args.run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
