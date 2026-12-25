"""Capture the public FP4 operators with msopprof. Keep the capture separate from timing."""

import argparse

import torch
import torch_npu  # noqa: F401

import cann_ops_tilelang as ops
from cann_ops_tilelang.config import get_num_vector_cores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direction", choices=["both", "pack", "unpack"], default="both"
    )
    parser.add_argument("--rows", type=int, default=8192)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    torch.manual_seed(1037)
    print("Vector cores", get_num_vector_cores(), flush=True)
    cases = []
    for name in ("pack", "unpack"):
        if args.direction not in ("both", name):
            continue
        # Do all setup on CPU. The first device kernel must be the intended op.
        pack = name == "pack"
        src = torch.randint(256, (args.rows, 8192 if pack else 4096), dtype=torch.uint8)
        if pack:
            expected = src[:, ::2] % 16 + (src[:, 1::2] % 16) * 16
        else:
            expected = torch.stack((src % 16, src // 16), dim=-1).flatten(-2)
        cases.append(
            (name, getattr(ops, f"quant_fp4_{name}"), src.npu(), src, expected)
        )

    torch.npu.synchronize()
    outputs = []
    for name, fn, x, _, _ in cases:
        print("Capture", name, tuple(x.shape), flush=True)
        outputs.append(fn(x))
        torch.npu.synchronize()

    # Check the profiled outputs and repeat after the profiler launch limit.
    for (name, fn, x, src, expected), output in zip(cases, outputs):
        for result in (output, fn(x)):
            if not torch.equal(result.cpu(), expected) or not torch.equal(x.cpu(), src):
                raise RuntimeError(f"{name} byte check failed")
        print("Verified", name, tuple(output.shape), flush=True)


if __name__ == "__main__":
    main()
