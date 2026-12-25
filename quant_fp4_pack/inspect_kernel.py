"""Trace each FP4 JIT object to its exact cached AIV ELF and disassemble it.

Use the same source tree, kernel arguments, environment, and cache as the run.
Output is a local analysis directory. Do not publish the generated binaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import struct
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_read(path, info):
    data = path.read_bytes()
    if len(data) != info["size"] or digest(data) != info["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return data


@cache
def cache_digest(path):
    return json.loads(path.read_text())["sha256"]


def lookup(root, checksum):
    # New keys can appear during this same process as JIT materializes the
    # next variant. Reuse the immutable metadata, not a stale directory list.
    for path in root.glob("*/metadata.json"):
        if cache_digest(path) == checksum:
            return path
    return None


def match_embedded(executable, root):
    # The host shared library contains the full little-endian device ELF.
    # Use the section table end as the candidate size, then check the entire
    # byte string against the appropriate backend's binary cache.
    # The JIT manifest may be written into the first cache while its binary
    # is reused from a read-only secondary cache. Restrict lookup to this
    # backend and TileLang build. Still require byte-for-byte ELF equality.
    roots = [root]
    for directory in os.environ.get("TILELANG_CACHE_DIR", "").split(os.pathsep):
        if directory:
            candidate = Path(directory).expanduser() / root.parent.name / root.name
            if candidate not in roots:
                roots.append(candidate)
    hits = []
    for match in re.finditer(b"\x7fELF\x02\x01", executable):
        start = match.start()
        if not start or struct.unpack_from("<H", executable, start + 18)[0] != 0x1029:
            continue
        table = struct.unpack_from("<Q", executable, start + 40)[0]
        size, count = struct.unpack_from("<HH", executable, start + 58)
        embedded = executable[start : start + table + size * count]
        checksum = digest(embedded)
        for cache_root in roots:
            path = lookup(cache_root, checksum)
            if path is not None:
                break
        else:
            continue
        data = checked_read(
            path.with_name("kernel.aibin"), json.loads(path.read_text())
        )
        if data == embedded:
            hits.append((start, data))
    if len(hits) != 1:
        raise ValueError(
            f"Expected one embedded and cached device ELF, got {len(hits)}"
        )
    return hits[0]


def instruction_report(asm):
    """Static opcode counts, stopping each vector function at SEND.

    Some toolchains disassemble 0x41400000 alignment padding as extra VSTs.
    Explicit register names do not include implicit operands of pair loads.
    Memory references through SP, X29 or X30 are only a stack-use heuristic.
    """
    vf = False
    done = False
    scalar = Counter()
    vector = Counter()
    registers = set()
    stack = []
    loops = []
    inst = re.compile(r"^\s*[\da-f]+:\s+[\da-f]+\s+(\S+)\s*(.*)$")
    for line in asm.splitlines():
        if re.match(r"^[\da-f]+ <.*>:$", line):
            vf = ".vector.thread" in line
            done = False
            continue
        match = inst.match(line)
        if not match or done:
            continue
        op, operands = match.groups()
        (vector if vf else scalar)[op] += 1
        if re.search(r"\[(?:SP|X29|X30)\b", operands):
            stack.append(line.strip())
        if vf:
            registers.update(re.findall(r"\b[VSAP]\d+\b", operands))
            if op.startswith("VLOOP"):
                loops.append(line.strip())
            done = op == "SEND"
    if not vector["SEND"] or not scalar["VF"]:
        raise ValueError("Missing vector function in disassembly")
    return dict(
        scalar=scalar,
        vector=vector,
        loops=loops,
        vf_registers=sorted(registers, key=lambda r: (r[0], int(r[1:]))),
        stack_candidates=stack,
    )


def inspect(kernel, destination, objdump="llvm-objdump"):
    entry = Path(kernel._tilelang_cache_path)
    manifest = json.loads((entry / "manifest.json").read_text())["files"]
    (source_name,) = [file for file in manifest if file.startswith("device_kernel.")]
    target = {"device_kernel.asc": "ascend", "device_kernel.ptodsl.py": "pto"}[
        source_name
    ]
    if os.getenv("TILELANG_DEFAULT_TARGET") == "pto" and target != "pto":
        raise ValueError("Expected a PTO kernel")
    source = checked_read(entry / source_name, manifest[source_name])
    if kernel.get_kernel_source().encode() != source:
        raise ValueError("JIT source differs from cached device source")
    executable = checked_read(entry / "executable.so", manifest["executable.so"])
    offset, binary = match_embedded(executable, entry.parents[2] / f"{target}-binaries")
    destination.mkdir(parents=True, exist_ok=False)
    tir = str(kernel.prim_func)
    if not tir or tir == "None":
        raise ValueError("No PrimFunc available for this JIT kernel")
    (destination / "kernel.tir").write_text(tir)
    (destination / source_name).write_bytes(source)
    (destination / "kernel.aibin").write_bytes(binary)
    asm = subprocess.check_output(
        [objdump, "-d", "kernel.aibin"], cwd=destination, text=True
    )
    (destination / "kernel.asm").write_text(asm)
    report = instruction_report(asm)
    hashes = {
        "target": target,
        "jit_key": entry.name,
        "source_sha256": digest(source),
        "tir_sha256": digest(tir.encode()),
        "executable_sha256": digest(executable),
        "embedded_offset": offset,
        "device_sha256": digest(binary),
    }
    (destination / "report.json").write_text(
        json.dumps({**hashes, **report}, indent=2) + "\n"
    )
    scalar, vector = report["scalar"], report["vector"]
    return {
        **hashes,
        "scalar_instructions": scalar.total(),
        "vector_function_instructions": vector.total(),
        "explicit_v_registers": sum(r.startswith("V") for r in report["vf_registers"]),
        "stack_candidates": len(report["stack_candidates"]),
        "set_flag": sum(v for k, v in scalar.items() if k.startswith("SET_FLAG")),
        "wait_flag": sum(v for k, v in scalar.items() if k.startswith("WAIT_FLAG")),
        "vector_opcodes": " ".join(f"{op}={n}" for op, n in vector.items()),
    }


def get_kernel(version, unpack, pairs, cores):
    if version == "current":
        from cann_ops_tilelang.quant.quant_fp4_pack_kernel import (
            get_quant_fp4_pack_kernel,
            select_schedule,
        )

        tile, stages, cache_packed = select_schedule(pairs, cores, unpack)
        return get_quant_fp4_pack_kernel(
            unpack, num_cores=cores, tile=tile, stages=stages, cache_packed=cache_packed
        )
    import variants

    return variants.get_kernel(version, unpack, pairs, cores)


def main():
    from benchmark import parse_shape

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New local artifact directory"
    )
    parser.add_argument("--versions", nargs="+", default=["current"])
    parser.add_argument(
        "--shapes", type=parse_shape, nargs="+", default=[(8192, 8192), (32, 4096)]
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=["pack", "unpack"],
        default=["pack", "unpack"],
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cores", type=int)
    parser.add_argument("--objdump", default="llvm-objdump")
    args = parser.parse_args()
    if args.cores is not None:
        os.environ["OPS_TILELANG_NUM_VECTOR_CORES"] = str(args.cores)

    import torch
    import torch_npu  # noqa: F401
    from cann_ops_tilelang.config import get_num_vector_cores

    torch.npu.set_device(args.device)
    cores = get_num_vector_cores()
    args.output.mkdir(parents=True, exist_ok=False)
    entries = {}
    with (args.output / "summary.csv").open("x", newline="") as stream:
        writer = None
        for name in args.versions:
            for m, k in args.shapes:
                for direction in args.directions:
                    kernel = get_kernel(name, direction == "unpack", m * k // 2, cores)
                    key = Path(kernel._tilelang_cache_path).name
                    if key not in entries:
                        entries[key] = inspect(kernel, args.output / key, args.objdump)
                    row = dict(
                        version=name,
                        rows=m,
                        width=k,
                        direction=direction,
                        cores=cores,
                        **entries[key],
                    )
                    if writer is None:
                        writer = csv.DictWriter(stream, row.keys(), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    print(
                        name,
                        m,
                        k,
                        direction,
                        row["target"],
                        row["device_sha256"][:16],
                        row["vector_opcodes"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
