"""Independent byte checks and graph evidence for FP4 layout conversion."""

import argparse
import csv
import math
from pathlib import Path

import torch

from benchmark import HISTORICAL_SHAPES, SHAPES, golden, supports_out


def cpu():
    from benchmark import torch_reference

    for unpack, x in (
        (False, torch.cartesian_prod(*(torch.arange(256, dtype=torch.uint8),) * 2)),
        (True, torch.arange(256, dtype=torch.uint8).view(1, 256)),
    ):
        ref = golden(x, unpack)
        result = ~ref
        torch_reference(unpack, x)(x, result)
        assert torch.equal(result, ref)
        print("V0 exact", "unpack" if unpack else "pack", len(x.flatten()))


def device_check(writer):
    import cann_ops_tilelang as ops
    from cann_ops_tilelang.config import get_num_vector_cores
    from cann_ops_tilelang.quant.quant_fp4_pack_kernel import (
        get_quant_fp4_pack_kernel,
        select_schedule,
    )
    from tests.testing.quant import call_quant_graph, compile_quant_graph

    device = torch.device("npu", torch.npu.current_device())
    cores = get_num_vector_cores()
    torch.manual_seed(2026)
    writer.writerow(
        [
            "direction",
            "rows",
            "width",
            "pairs_per_tile",
            "stages",
            "cache_packed",
            "input_bytes",
            "output_bytes",
            "mismatches",
            "input_changed",
            "guard_changed",
        ]
    )
    for unpack, op in [(False, ops.quant_fp4_pack), (True, ops.quant_fp4_unpack)]:
        direction = "unpack" if unpack else "pack"
        has_out = supports_out(op)
        for m, k in dict.fromkeys(SHAPES + HISTORICAL_SHAPES):
            shape = (m, k // 2 if unpack else k)
            src = torch.randint(256, shape, dtype=torch.uint8)
            ref = golden(src, unpack)
            # Nonzero odd offsets, distinct canaries before and after the views.
            before = torch.cat(
                [
                    torch.tensor([7, 9, 11], dtype=torch.uint8),
                    src.flatten(),
                    torch.arange(299, dtype=torch.int64).byte(),
                ]
            )
            x = before.to(device)
            y = torch.full((ref.numel() + 512,), 0xAB, dtype=torch.uint8, device=device)
            data = x[3:-299].view(shape)
            out = y[253:-259].view_as(ref)
            out.copy_(~ref)
            arg = data.view(torch.int8) if unpack else data
            pairs = m * k // 2
            schedule = select_schedule(pairs, cores, unpack)
            if has_out:
                returned = op(arg, out=out)
                assert returned is out
            else:
                # Check the public return value, then guard a separate launch
                # of the same kernel since the public API owns its output.
                torch.testing.assert_close(op(arg).cpu(), ref, atol=0, rtol=0)
                kernel = get_quant_fp4_pack_kernel(unpack, cores, *schedule)
                kernel(data.view(pairs, -1), out.view(pairs, -1))
            actual = y.cpu()
            errors = int((actual[253:-259] != ref.flatten()).sum())
            changed = int((x.cpu() != before).sum())
            guard = int((actual[:253] != 0xAB).sum() + (actual[-259:] != 0xAB).sum())
            assert 0 < math.prod(schedule[:2]) * 3 <= 240 * 1024
            writer.writerow(
                [
                    direction,
                    m,
                    k,
                    *schedule,
                    src.numel(),
                    ref.numel(),
                    errors,
                    changed,
                    guard,
                ]
            )
            assert errors == changed == guard == 0
        for use_out in (False, True) if has_out else (False,):
            compiled = compile_quant_graph(op)
            src = torch.arange(256, dtype=torch.uint8).reshape(2, 128)
            x = src.to(device)
            out = (
                torch.empty_like(golden(src, unpack), device=device)
                if use_out
                else None
            )
            for i in range(3):
                if i == 1:
                    src = ~src
                    x.copy_(src)
                if i == 2:
                    src = src ^ 55
                    old = x
                    x = src.to(device)
                    assert x.data_ptr() != old.data_ptr()
                ref = golden(src, unpack)
                if use_out:
                    out.copy_(~ref)
                    result, events = call_quant_graph(compiled, x, out=out)
                else:
                    result, events = call_quant_graph(compiled, x)
                print(direction, "out" if use_out else "new", i, events, flush=True)
                assert events["fx_run_eagerly"] == 0
                if not i:
                    assert events["acl_graph_capture"] > 0
                else:
                    assert (
                        events["acl_graph_replay"] and not events["acl_graph_capture"]
                    )
                assert torch.equal(result.cpu(), ref)
                assert torch.equal(x.cpu(), src)
                if use_out:
                    assert result.data_ptr() == out.data_ptr()
                del result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Run NPU checks and save per-shape evidence"
    )
    args = parser.parse_args()
    cpu()
    if args.output:
        import torch_npu  # noqa: F401

        with args.output.open("x", newline="") as stream, torch.inference_mode():
            device_check(csv.writer(stream, lineterminator="\n"))


if __name__ == "__main__":
    main()
