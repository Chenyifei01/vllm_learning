"""Pair FP4 implementations on an NPU using independent msprof device records.

One sample = sum of profiled AIV kernel durations / calls in a complete
rotation. This excludes gaps, host dispatch and allocator time. Like TileLang's
msprof.py this reader targets 128-byte FFTS records with nanosecond timestamps.
It rejects mixed AIC/AIV workloads instead of double counting overlapping work.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import math
import os
import re
import struct
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from itertools import pairwise
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

SHAPES = [(1024, 1024), (1024, 1536), (8192, 8192)]
HISTORICAL_SHAPES = [
    (8192, 8192),
    (4096, 4096),
    (2048, 16384),
    (4096, 1024),
    (1024, 32768),
    (65536, 128),
    (65536, 256),
    (32, 4096),
    (1024, 8194),
    (1, 16777216),
    (256, 1024),
    (8192, 512),
    (2048, 2048),
]
INPUT_BYTES = 512 * 2**20
FIELDS = (
    "rows width direction target vector_cores input_slots repeats pass round position "
    "version kernels_per_call launches latency_us aiv_cycles vec scalar mte2 mte3 seq_gaps"
).split()


def torch_reference(unpack, x):
    # Keep scalar constants on the device, including the shift equivalent.
    mask = x.new_full((), 15)
    base = x.new_full((), 16)

    def pack(data, out):
        torch.bitwise_or(
            data[..., ::2] & mask, (data[..., 1::2] & mask) * base, out=out
        )

    def expand(data, out):
        high = torch.div(data, base, rounding_mode="trunc")
        torch.stack((data & mask, high), dim=-1, out=out.view(*data.shape, 2))

    return expand if unpack else pack


def supports_out(op):
    """Only the historical FP4 wrapper accepts a caller-provided output."""
    return "out" in inspect.signature(op).parameters


def build(name, unpack, x, out):
    if name == "V0":
        return torch_reference(unpack, x)
    if name == "current":
        import cann_ops_tilelang as ops

        op = ops.quant_fp4_unpack if unpack else ops.quant_fp4_pack
        if supports_out(op):
            return lambda data, result: op(data, out=result)
        return lambda data, _: op(data)
    import variants

    return variants.build(name, unpack, x, out)


def golden(x, unpack):
    """Independent CPU reference. Use quotient and remainder for each digit."""
    y = torch.empty((*x.shape[:-1], x.size(-1) * 2), dtype=x.dtype) if unpack else None
    if unpack:
        y[..., ::2] = x % 16
        y[..., 1::2] = x // 16
        return y
    return (x[..., ::2] % 16) + (x[..., 1::2] % 16) * 16


def read_msprof(path):
    events = []
    traces = {}
    for raw in path.rglob("ffts_profile*"):
        match = re.fullmatch(r"(ffts_profile.*)\.slice_(\d+)", raw.name)
        if match and raw.is_file():
            traces.setdefault((raw.parent, match[1]), []).append((int(match[2]), raw))
    for slices in traces.values():
        # Some large traces are split in the middle of a record.
        if sorted(number for number, _ in slices) != list(range(len(slices))):
            raise ValueError("Nonconsecutive FFTS slices")
        data = b"".join(file.read_bytes() for _, file in sorted(slices))
        if len(data) % 128:
            sizes = [(file.name, file.stat().st_size) for _, file in sorted(slices)]
            raise ValueError(f"Incomplete FFTS trace {sizes}")
        for event in struct.iter_unpack("<16q", data):
            if not event[1]:
                continue
            if event[2] < 2**31 or event[1] < 0 or event[15] <= event[14]:
                raise ValueError(f"Expected positive-duration AIV events, got {event}")
            events.append(event)
    events.sort(key=lambda event: event[14])
    if not events or any(a[15] > b[14] for a, b in pairwise(events)):
        raise ValueError(f"Empty or overlapping AIV trace ({len(events)} launches)")
    if any((((b[0] >> 32) - (a[0] >> 32)) & 65535) != 1 for a, b in pairwise(events)):
        raise ValueError("Missing task ID in AIV trace")
    return events


def profile(dispatch):
    import torch_npu.profiler as prof

    torch.npu.synchronize()
    with (
        tempfile.TemporaryDirectory(prefix="fp4_msprof_") as work,
        patch.dict(os.environ, ASCEND_WORK_PATH=work),
        open(os.devnull, "w") as sink,
        redirect_stdout(sink),
        redirect_stderr(sink),
    ):
        with prof.profile(
            activities=[prof.ProfilerActivity.NPU],
            schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=lambda _: None,
            experimental_config=prof._ExperimentalConfig(
                profiler_level=prof.ProfilerLevel.Level1,
                aic_metrics=prof.AiCMetrics.PipeUtilization,
                l2_cache=False,
                data_simplification=False,
            ),
        ) as run:
            dispatch()
            torch.npu.synchronize()
            run.step()
        return read_msprof(Path(run.prof_if.prof_path))


def metrics(events, calls):
    cycles = sum(e[1] for e in events)
    us = sum(e[15] - e[14] for e in events) / (calls * 1000)
    # Sum cycles over the measured AIV tasks, then weight each pipe by cycles.
    pipes = [sum(e[i] for e in events) / cycles for i in (4, 6, 8, 9)]
    gaps = sum(
        (((b[0] >> 32) - (a[0] >> 32)) & 65535) != 1 for a, b in pairwise(events)
    )
    return [len(events), us, cycles / calls, *pipes, gaps]


def collect(plan, launch, counts, repeats, prime):
    # Prime a whole ring at each transition to the next cache policy. Exclude
    # those launches from the average, but validate their IDs and counts too.
    block = prime + repeats

    # Keep each recording short. The chronological split uses timestamps,
    # not the 16-bit task IDs, which can wrap on the 32 x 4096 PyTorch case.
    def dispatch():
        for _, _, name in batch:
            launch(name, block)

    while plan:
        size = 0
        batch = []
        while plan and (not batch or size + counts[plan[0][-1]] * block <= 48000):
            entry = plan.pop(0)
            batch.append(entry)
            size += counts[entry[-1]] * block
        for attempt in range(3):
            try:
                events = profile(dispatch)
                if len(events) != size:
                    raise ValueError(
                        f"Expected {size} AIV records in {batch}, got {len(events)}"
                    )
                break
            except ValueError as error:
                if attempt == 2:
                    raise
                print(
                    "Invalid trace, repeating complete batch:", error, file=sys.stderr
                )
        start = 0
        for r, pos, name in batch:
            start += prime * counts[name]
            end = start + repeats * counts[name]
            values = metrics(events[start:end], repeats)
            if values[-1]:
                raise ValueError(f"Missing task IDs for {name}, round {r}")
            yield r, pos, name, values
            start = end


def measure(args, shape, direction, cores, writer):
    m, k = shape
    unpack = direction == "unpack"
    cols_in, cols_out = (k // 2, k) if unpack else (k, k // 2)
    slots = math.ceil(INPUT_BYTES / (m * cols_in))
    repeats = max(40, slots)
    print("START", shape, direction, "slots", slots, "repeats", repeats, flush=True)
    inputs = torch.randint(0, 256, (slots, m, cols_in), dtype=torch.uint8, device="npu")
    outputs = torch.empty((slots, m, cols_out), dtype=torch.uint8, device="npu")
    pairs = list(zip(inputs.unbind(), outputs.unbind(), strict=True))
    x, y = pairs[0]
    source = x.cpu()
    ref = golden(source, unpack)
    functions = {}
    counts = {}
    target = os.getenv("TILELANG_DEFAULT_TARGET", "ascendc")
    config = [m, k, direction, target, cores, slots, repeats]

    def launch(name, calls):
        fn = functions[name]
        for i in range(calls):
            fn(*pairs[i % slots])

    for name in args.versions:
        functions[name] = build(name, unpack, x, y)
        # Poison preallocated outputs. The return-only API owns its output.
        y.copy_(~ref)
        result = functions[name](x, y)
        actual = result if name == "current" else y
        torch.testing.assert_close(actual.cpu(), ref, atol=0, rtol=0)
        del actual, result
        torch.testing.assert_close(x.cpu(), source, atol=0, rtol=0)
        launch(name, repeats)
        torch.npu.synchronize()
        counts[name] = 1
        if name == "V0":
            # PyTorch may lower one bitwise expression into several tasks.
            total = len(profile(lambda: launch("V0", 3)))
            if not total or total % 3:
                raise ValueError(
                    f"Inconsistent PyTorch launch count: {total} in 3 calls"
                )
            counts[name] = total // 3
        print("FULL_PASS", shape, direction, name, flush=True)

    prime = slots if args.prime else 0
    for p in range(1, args.passes + 1):
        plan = []
        samples = {name: [] for name in functions}
        for r in range(1, args.rounds + 1):
            order = list(functions)
            if (p + r) % 2:
                order.reverse()
            plan.extend((r, pos, name) for pos, name in enumerate(order, 1))
        for r, pos, name, values in collect(plan, launch, counts, repeats, prime):
            writer.writerow([*config, p, r, pos, name, counts[name], *values])
            samples[name].append(values[1])
        for name, values in samples.items():
            base = samples[args.versions[0]]
            gains = [
                100 * (1 - value / ref) for value, ref in zip(values, base, strict=True)
            ]
            print(
                "MEDIAN",
                m,
                k,
                direction,
                p,
                name,
                f"{median(values):.6f} us, {median(gains):+.2f}% vs {args.versions[0]}, "
                f"{sum(x >= 1 for x in gains)} wins, {counts[name]} kernels/call",
                flush=True,
            )


def parse_shape(spec):
    m, n = map(int, spec.lower().split("x"))
    if min(m, n) <= 0 or n % 2:
        raise argparse.ArgumentTypeError("Expected positive MxK with even K")
    return m, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--shapes", type=parse_shape, nargs="+", default=SHAPES)
    cases.add_argument(
        "--historical-shapes",
        dest="shapes",
        action="store_const",
        const=HISTORICAL_SHAPES,
        help="Reproduce the original 13-shape sweep for make_tables.py",
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=["pack", "unpack"],
        default=["pack", "unpack"],
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["V0", "current"],
        help="V0 (PyTorch), current (public op), or names accepted by variants.build",
    )
    parser.add_argument(
        "--prime",
        action="store_true",
        help="Run another full input rotation before each measured block",
    )
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cores", type=int, help="Set OPS_TILELANG_NUM_VECTOR_CORES")
    args = parser.parse_args()
    if min(args.passes, args.rounds) < 1:
        parser.error("passes and rounds must be positive")
    if any(
        len(set(items)) != len(items)
        for items in [args.shapes, args.versions, args.directions]
    ):
        parser.error("Duplicate case")
    if args.cores is not None:
        os.environ["OPS_TILELANG_NUM_VECTOR_CORES"] = str(args.cores)

    import torch_npu  # noqa: F401
    from cann_ops_tilelang.config import get_num_vector_cores

    torch.npu.set_device(args.device)
    torch.manual_seed(17)
    cores = get_num_vector_cores()
    print(torch.npu.get_device_name(args.device), "vector cores", cores, flush=True)
    with args.output.open("x", newline="", buffering=1) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for shape in args.shapes:
            for direction in args.directions:
                measure(args, shape, direction, cores, writer)
                torch.npu.empty_cache()


if __name__ == "__main__":
    main()
