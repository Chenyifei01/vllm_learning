"""Minimal T.device_assert demo on Ascend.

Usage:
  python device_assert_demo.py --case pass   # idx=5,  n=8
  python device_assert_demo.py --case fail   # idx=100, triggers assert
"""

import argparse

import torch
import torch_npu  # noqa: F401

import tilelang
import tilelang.ascend.language as T


@tilelang.jit(out_idx=[-1])
def assert_demo(n):
    @T.prim_func
    def main(
        idx_t: T.Tensor((1,), "int32"),
        Y: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(1) as _:
            idx = idx_t[0]
            T.device_assert(
                (idx >= 0) & (idx < n),
                msg="index_out_of_range",
                no_stack_info=True,
            )
            Y[0] = T.cast(idx, "float32")

    return main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["pass", "fail"], required=True)
    args = parser.parse_args()

    n = 8
    idx = 5 if args.case == "pass" else 100
    kernel = assert_demo(n)
    idx_t = torch.tensor([idx], dtype=torch.int32, device="npu")

    print(f"[demo] case={args.case} n={n} idx={idx} before launch", flush=True)
    y = kernel(idx_t)
    torch.npu.synchronize()
    print(f"[demo] kernel returned: y={y.item()}", flush=True)


if __name__ == "__main__":
    main()
