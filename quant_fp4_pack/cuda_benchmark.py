"""CUDA raw FP4 codes. Run standalone with CUDA PyTorch, CUPTI and matching CuPy."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path
from statistics import median

import numpy as np
import torch

SHAPES = [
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
FIELDS = (
    "rows width direction target gpu peak_gbps input_slots repeats pass round position "
    "version kernels_per_call launches latency_us logical_read_bytes logical_write_bytes "
    "effective_gbps effective_tbps utilization_pct ideal_us"
).split()

# Each thread handles eight pairs. The low selector digit chooses the low output byte.
CUDA = r"""
using byte_t = unsigned char;
using index_t = unsigned long long;

__device__ inline unsigned int combine(unsigned int a, unsigned int b) {
    const unsigned int even = __byte_perm(a, b, 0x6420);
    const unsigned int odd = __byte_perm(a, b, 0x7531);
    return (even & 0x0f0f0f0fu) | ((odd & 0x0f0f0f0fu) << 4);
}

__device__ inline uint2 split_pairs(unsigned int a) {
    const unsigned int lo = a & 0x0f0f0f0fu;
    const unsigned int hi = (a >> 4) & 0x0f0f0f0fu;
    return make_uint2(__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362));
}

template<bool unpack>
__global__ void fp4_codes(const byte_t* __restrict__ x, byte_t* __restrict__ y,
                          index_t pairs) {
    const index_t tile = index_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const index_t start = 8 * tile;
    if (start >= pairs) return;
    const bool aligned = (reinterpret_cast<index_t>(x) % (unpack ? 8 : 16) == 0)
                      && (reinterpret_cast<index_t>(y) % (unpack ? 16 : 8) == 0);
    if (aligned && pairs - start >= 8) {
        if (unpack) {
            const uint2 s = reinterpret_cast<const uint2*>(x)[tile];
            const uint2 a = split_pairs(s.x);
            const uint2 b = split_pairs(s.y);
            reinterpret_cast<uint4*>(y)[tile] = make_uint4(a.x, a.y, b.x, b.y);
        } else {
            const uint4 s = reinterpret_cast<const uint4*>(x)[tile];
            reinterpret_cast<uint2*>(y)[tile] =
                make_uint2(combine(s.x, s.y), combine(s.z, s.w));
        }
        return;
    }
    for (index_t i = start; i < start + 8 && i < pairs; ++i) {
        if (unpack) {
            y[2 * i] = x[i] & 15;
            y[2 * i + 1] = x[i] >> 4;
        } else {
            y[i] = (x[2 * i] & 15) | ((x[2 * i + 1] & 15) << 4);
        }
    }
}
"""


def torch_reference(x, out, unpack):
    if unpack:
        torch.stack((x & 15, x >> 4), dim=-1, out=out.view(*x.shape, 2))
    else:
        torch.bitwise_or(x[..., ::2] & 15, (x[..., 1::2] & 15) << 4, out=out)


def golden(x, unpack):
    """Independent CPU oracle for raw codes, with no floating-point conversion."""
    if unpack:
        return torch.stack((x % 16, x // 16), dim=-1).flatten(-2)
    return x[..., ::2] % 16 + (x[..., 1::2] % 16) * 16


def check_exhaustive(kernels=None):
    device = "cuda" if kernels else "cpu"
    raw = torch.arange(256).to(torch.uint8)
    pairs = torch.cartesian_prod(raw, raw)
    for unpack, source in ((False, pairs), (True, raw.view(-1, 1))):
        for n in (source.shape[0], *range(1, 16)):
            ref = golden(source[:n], unpack)
            for offset in (0, 1):
                x = torch.empty(
                    source[:n].numel() + offset, dtype=torch.uint8, device=device
                )
                x = x[offset:].view_as(source[:n]).copy_(source[:n])
                storage = torch.full(
                    (ref.numel() + 32,), 165, device=device, dtype=torch.uint8
                )
                out = storage[offset : offset + ref.numel()].view_as(ref)
                torch_reference(x, out, unpack)
                if not torch.equal(out.cpu(), ref):
                    raise AssertionError("PyTorch bit mismatch")
                if kernels:
                    out.copy_(~ref)
                    make_launchers(kernels, unpack, x[None], out[None])["cuda"](0)
                    expected = torch.full_like(storage, 165, device="cpu")
                    expected[offset : offset + ref.numel()] = ref.flatten()
                    if not torch.equal(storage.cpu(), expected) or not torch.equal(
                        x.cpu(), source[:n]
                    ):
                        raise AssertionError((unpack, n, offset))
    print("Exhaustive byte tests passed on", device, flush=True)


def make_launchers(kernels, unpack, inputs, outputs):
    import cupy as cp

    # DLPack views share storage with PyTorch and are created before timing.
    torch_pairs = list(zip(inputs.unbind(), outputs.unbind(), strict=True))
    xs, ys = cp.from_dlpack(inputs), cp.from_dlpack(outputs)
    n = np.uint64(inputs[0].numel() if unpack else outputs[0].numel())
    arguments = [(xs[i], ys[i], n) for i in range(len(xs))]
    grid = (math.ceil(int(n) / (256 * 8)),)
    kernel = kernels[unpack]
    return {
        "V0": lambda i: torch_reference(*torch_pairs[i], unpack),
        "cuda": lambda i: kernel(grid, (256,), arguments[i]),
    }


def kernel_durations(launch, slots, calls):
    """Read CUPTI durations in launch order on one stream, in microseconds."""
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for i in range(calls):
            launch(i % slots)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(prefix="fp4_cuda_") as work:
        trace = Path(work) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    if not kernels or any(e["dur"] <= 0 for e in kernels):
        raise RuntimeError(
            "Missing CUDA kernels or invalid durations. Check Kineto/CUPTI."
        )
    if len({(e["pid"], e["tid"]) for e in kernels}) != 1:
        raise RuntimeError("Unexpected concurrent streams/devices")
    if any(e.get("cat") in {"gpu_memcpy", "gpu_memset"} for e in events):
        raise RuntimeError("Unexpected memory operations in measurement")
    return [e["dur"] for e in sorted(kernels, key=lambda e: e["ts"])]


def measured_round(launch, slots, repeats, kernels_per_call):
    # Record one full untimed rotation before timing, matching benchmark.py --prime.
    # The next call wraps to slot zero. Check every launch before dropping the prefix.
    durations = kernel_durations(launch, slots, slots + repeats)
    expected = (slots + repeats) * kernels_per_call
    if len(durations) != expected:
        raise RuntimeError(
            f"Expected {expected} kernels including prime, got {len(durations)}"
        )
    timed = durations[slots * kernels_per_call :]
    return len(timed), sum(timed) / repeats


def measure(shape, unpack, kernels, peak, writer):
    rows, width = shape
    direction = "unpack" if unpack else "pack"
    in_k, out_k = (width // 2, width) if unpack else (width, width // 2)
    read, write = rows * in_k, rows * out_k
    slots = math.ceil((512 * 2**20) / read)
    repeats = max(40, slots)
    config = [
        rows,
        width,
        direction,
        "cuda",
        torch.cuda.get_device_name(),
        peak,
        slots,
        repeats,
    ]
    history = {"V0": [], "cuda": []}
    counts = {}
    for p in (1, 2):
        x = torch.randint(256, (slots, rows, in_k), dtype=torch.uint8, device="cuda")
        y = torch.empty((slots, rows, out_k), dtype=torch.uint8, device="cuda")
        source = x[0].cpu()
        ref = golden(source, unpack)
        launchers = make_launchers(kernels, unpack, x, y)
        for name, launch in launchers.items():
            y[0].copy_(~ref)
            launch(0)
            if not torch.equal(ref, y[0].cpu()) or not torch.equal(source, x[0].cpu()):
                raise AssertionError((name, direction, shape))
            for i in range(repeats):
                launch(i % slots)
            count = len(kernel_durations(launch, slots, 3))
            if count % 3 or (name == "cuda" and count != 3):
                raise RuntimeError(
                    f"Unexpected number of kernels in 3 calls to {name}: {count}"
                )
            if counts.setdefault(name, count // 3) != count // 3:
                raise RuntimeError(f"Launch count changed across passes for {name}")

        for r in range(1, 8):
            order = list(launchers)
            if (p + r) % 2:
                order.reverse()
            for pos, name in enumerate(order, 1):
                count, us = measured_round(
                    launchers[name], slots, repeats, counts[name]
                )
                history[name].append(us)
                gbps = (read + write) / us / 1000
                writer.writerow(
                    [
                        *config,
                        p,
                        r,
                        pos,
                        name,
                        counts[name],
                        count,
                        us,
                        read,
                        write,
                        gbps,
                        gbps / 1000,
                        100 * gbps / peak,
                        (read + write) / peak / 1000,
                    ]
                )
        del launch, launchers, x, y

    for name, samples in history.items():
        us = median(samples)
        gbps = (read + write) / us / 1000
        print(
            shape,
            direction,
            name,
            f"{us:.5f} us [{min(samples):.5f}, {max(samples):.5f}], "
            f"{gbps:.2f} GB/s, {gbps / 1000:.4f} TB/s, {100 * gbps / peak:.2f}%, "
            f"{median(history['V0']) / us:.3f}x V0, {counts[name]} kernels/call",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-cpu", action="store_true", help="Only verify the eager oracle on CPU"
    )
    parser.add_argument(
        "--peak-gbps", type=float, help="GPU peak memory bandwidth, decimal GB/s"
    )
    parser.add_argument("--output", type=Path, default=Path("cuda_latencies.csv"))
    parser.add_argument("--shape", nargs=2, type=int, metavar=("ROWS", "WIDTH"))
    args = parser.parse_args()
    if args.check_cpu:
        check_exhaustive()
        return
    if not torch.cuda.is_available():
        parser.error("CUDA GPU and CUDA PyTorch required. No timings recorded.")
    if not args.peak_gbps or not math.isfinite(args.peak_gbps) or args.peak_gbps <= 0:
        parser.error("Provide the actual GPU's peak bandwidth using --peak-gbps")
    if args.shape and (min(args.shape) <= 0 or args.shape[1] % 2):
        parser.error("Use positive dimensions and even logical width")

    import cupy as cp

    torch.cuda.manual_seed(42)
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        torch.version.cuda,
        cp.__version__,
    )
    with (
        cp.cuda.Device(torch.cuda.current_device()),
        cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream),
    ):
        names = ("fp4_codes<false>", "fp4_codes<true>")
        module = cp.RawModule(
            code=CUDA, options=("--std=c++17",), name_expressions=names
        )
        kernels = tuple(module.get_function(name) for name in names)
        check_exhaustive(kernels)
        with args.output.open("x", newline="", buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            for shape in [tuple(args.shape)] if args.shape else SHAPES:
                for unpack in (False, True):
                    measure(shape, unpack, kernels, args.peak_gbps, writer)


if __name__ == "__main__":
    main()
