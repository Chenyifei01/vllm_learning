#!/usr/bin/env python3
"""Screen 1-D direct or round-robin tile schedules offline. No timing predictions.

One logical unit can be a pair, an element or an equal-cost row. All listed UB
buffers have one slot per stage. Include all other live bytes in --fixed-bytes.
Do not use for grouped, variable-cost or cooperative cross-core assignments.
"""

import argparse
import json
import re
import sys


def ceildiv(n, d):
    return (n + d - 1) // d


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def plan(s):
    if not re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*", s):
        raise argparse.ArgumentTypeError("expected positive TILE x STAGES, e.g. 19456x4")
    tile, stages = map(int, s.split("x"))
    return tile, stages


def screen(a, tile, stages):
    slot_buffers = [ceildiv(tile * b, a.align) * a.align for b in a.bytes_per_unit]
    ub = a.fixed_bytes + stages * sum(slot_buffers)
    tasks = ceildiv(a.units, tile)
    active = min(tasks, a.cores)
    waves = ceildiv(tasks, active)
    last = tasks - (waves - 1) * active
    tail = a.units - (tasks - 1) * tile
    issues = []
    if tile % a.tile_multiple:
        issues.append("tile_multiple")
    if ub > a.ub_bytes:
        issues.append("ub_overflow")
    if a.mapping == "direct" and waves > 1:
        issues.append("direct_drops_tiles")
    result = dict(
        tile=tile,
        stages=stages,
        mapping=a.mapping,
        units=a.units,
        slot_buffers_bytes=slot_buffers,
        ub_bytes=ub,
        free_bytes=a.ub_bytes - ub,
        tiles=tasks,
        configured_cores=a.cores,
        active_cores=active,
        required_waves=waves,
        last_wave_cores=last,
        final_tile_valid_units=tail,
        issues=issues,
    )
    if not issues:
        # Only a single core in the last wave means no peer has a full last tile.
        heaviest = (waves - 1) * tile + (tail if last == 1 else tile)
        result.update(
            max_valid_units_per_core=heaviest,
            cores_reusing_slots=min(active, max(0, tasks - active * stages)),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--units", type=positive, required=True, help="total logical units, positive")
    p.add_argument("--cores", type=positive, required=True, help="available cores of the executing type")
    p.add_argument(
        "--mapping",
        choices=("direct", "cyclic"),
        required=True,
        help="direct: one tile per core, cyclic: successive waves at core-count stride",
    )
    p.add_argument("--plans", type=plan, nargs="+", required=True, metavar="TILExSTAGES")
    p.add_argument("--tile-multiple", type=positive, required=True, help="tile alignment in logical units")
    p.add_argument("--ub-bytes", type=positive, required=True, help="usable UB per core in bytes")
    p.add_argument("--align", type=positive, required=True, help="per-buffer allocation alignment in bytes")
    p.add_argument(
        "--bytes-per-unit",
        type=positive,
        nargs="+",
        required=True,
        help="one coefficient per independently aligned, stage-replicated buffer",
    )
    p.add_argument("--fixed-bytes", type=int, required=True, help="other peak live bytes, including padding")
    args = p.parse_args()
    if args.fixed_bytes < 0:
        p.error("fixed bytes must be nonnegative")
    failed = False
    for tile, stages in args.plans:
        result = screen(args, tile, stages)
        print(json.dumps(result))
        if result["issues"]:
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
