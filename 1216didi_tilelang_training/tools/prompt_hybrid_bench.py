"""Controlled A/B for prompt_logprobs: SIMD+SimtVF vs SIMD+serial scalar.

The only change between the two kernels is the tail/gather block:

  * hybrid:  ``with T.SimtVF(threads=rows_per_block): ...`` one row per thread
  * serial:  ``for row_offset in T.serial(valid_rows): ...``

Everything else (index-first copy, SIMD scan, tiling) is identical. The script
generates the serial variant from the current ops-tilelang source, so there is
one source of truth.

Usage:
    cd /home/y00936642/ops-tilelang
    python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/prompt_hybrid_bench.py \
        --n 4096 --k 1024,4096
"""

import argparse
import importlib.util
import os
import sys
import tempfile

import torch
import torch_npu  # noqa: F401  (register npu device)
from tilelang.profiler import do_bench

# Work around aclrtDeviceL2CacheFlush returning 207000 on this host.
import tilelang.profiler.bench as bench_mod
import tilelang.profiler.msprof as msprof_mod
import tilelang.profiler.torch_bench as torch_bench_mod

_noop = lambda cache: None
torch_bench_mod._flush_cache = _noop
msprof_mod._flush_cache = _noop
bench_mod._flush_cache = _noop

OPS_SRC = os.environ.get(
    "OPS_TILELANG_SRC",
    "/home/y00936642/ops-tilelang/src",
)
KERNEL_REL = "cann_ops_tilelang/sampling/prompt_logprobs_kernel.py"

SERIAL_BLOCK_OLD = '''                with T.SimtVF(threads=rows_per_block):
                    row_offset = T.get_thread_binding()
                    if row_offset < valid_rows:
                        for col in T.serial(topk_cnt % vector_length):
                            tc = tail_base + col
                            if token_index_ub[row_offset, tc] == prompt_tokens_ub[row_offset]:
                                match_ub[row_offset] = T.max(match_ub[row_offset], T.cast(tc, 'float32'))
                        row = row_base + row_offset
                        match_col = T.cast(match_ub[row_offset], 'int32')
                        if match_col >= 0:
                            output_ub[row_offset, 0] = logprobs[row, match_col]
                        else:
                            output_ub[row_offset, 0] = float('-inf')
'''

SERIAL_BLOCK_NEW = '''                for row_offset in T.serial(valid_rows):
                    for col in T.serial(topk_cnt % vector_length):
                        tc = tail_base + col
                        if token_index_ub[row_offset, tc] == prompt_tokens_ub[row_offset]:
                            match_ub[row_offset] = T.max(match_ub[row_offset], T.cast(tc, 'float32'))
                    row = row_base + row_offset
                    match_col = T.cast(match_ub[row_offset], 'int32')
                    if match_col >= 0:
                        output_ub[row_offset, 0] = logprobs[row, match_col]
                    else:
                        output_ub[row_offset, 0] = float('-inf')
'''


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_variants(repo_src):
    sys.path.insert(0, repo_src)
    kernel_path = os.path.join(repo_src, KERNEL_REL)
    source = open(kernel_path, encoding="utf-8").read()
    if SERIAL_BLOCK_OLD not in source:
        raise RuntimeError("serial block not found; prompt_logprobs source changed")

    hybrid_mod = _load_module("prompt_logprobs_hybrid_mod", kernel_path)
    fd, serial_path = tempfile.mkstemp(prefix="prompt_logprobs_serial_", suffix=".py")
    os.close(fd)
    with open(serial_path, "w", encoding="utf-8") as f:
        f.write(source.replace(SERIAL_BLOCK_OLD, SERIAL_BLOCK_NEW))
    serial_mod = _load_module("prompt_logprobs_serial_mod", serial_path)
    return hybrid_mod._get_prompt_logprobs_tensor_tl_ascend, serial_mod._get_prompt_logprobs_tensor_tl_ascend


def make_inputs(n, k):
    torch.manual_seed(0)
    prompt = torch.randint(0, k, (n,), dtype=torch.int32)
    index = torch.randint(0, k, (n, k), dtype=torch.int32)
    cols = torch.randint(0, k, (n,), dtype=torch.int32)
    index[torch.arange(n), cols.long()] = prompt
    logprobs = torch.randn((n, k), dtype=torch.float32)
    return prompt.npu(), index.npu(), logprobs.npu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=str, default="1024,4096")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--ops-src", default=OPS_SRC)
    args = parser.parse_args()

    sys.path.insert(0, args.ops_src)
    from cann_ops_tilelang.config import get_num_vector_cores

    build_hybrid, build_serial = build_variants(args.ops_src)
    cores = get_num_vector_cores()

    for k in [int(x) for x in args.k.split(",") if x]:
        k_hybrid = build_hybrid(topk_cnt=k, num_cores=cores)
        k_serial = build_serial(topk_cnt=k, num_cores=cores)
        prompt, index, logprobs = make_inputs(args.n, k)
        out_h = torch.empty((args.n,), dtype=torch.float32, device="npu")
        out_s = torch.empty((args.n,), dtype=torch.float32, device="npu")
        k_hybrid(prompt, logprobs, index, out_h)
        k_serial(prompt, logprobs, index, out_s)
        same = torch.equal(out_h, out_s)
        print(f"N={args.n} K={k} outputs_equal={same}", flush=True)

        lat_h, lat_s = [], []
        for _ in range(args.rounds):
            lat_h.append(do_bench(lambda: k_hybrid(prompt, logprobs, index, out_h),
                                  backend="msprof", _n_warmup=args.warmup, _n_repeat=args.repeat))
            lat_s.append(do_bench(lambda: k_serial(prompt, logprobs, index, out_s),
                                  backend="msprof", _n_warmup=args.warmup, _n_repeat=args.repeat))
        mh = sorted(lat_h)[len(lat_h) // 2]
        ms = sorted(lat_s)[len(lat_s) // 2]
        print(
            f"N={args.n} K={k} hybrid(SimtVF)={mh * 1000:.2f} us "
            f"serial={ms * 1000:.2f} us "
            f"delta={(ms - mh) / ms * 100:.1f}% speedup={ms / mh:.3f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
