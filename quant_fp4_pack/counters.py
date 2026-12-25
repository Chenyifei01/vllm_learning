"""Extract per-AIV Memory, L2, UB and pipeline samples from profile_pair.py."""

import argparse
import csv
from pathlib import Path


def read(folder, kind):
    (path,) = folder.glob(f"{kind}_*.csv")
    with path.open() as src:
        return list(csv.DictReader(src))


def collect(folder, direction):
    (header,) = read(folder, "OpBasicInfo")
    if header["Op Name"] != "quant_fp4_bytes_kernel" or header["Op Type"] != "vector":
        raise ValueError(f"Unexpected kernel in {folder}")
    fields = {
        "Memory": [
            "read_main_memory_datas(KB)",
            "write_main_memory_datas(KB)",
            "aiv_main_mem_read_bw(GB/s)",
            "aiv_main_mem_write_bw(GB/s)",
            "aiv_mte2_instructions",
            "aiv_mte3_instructions",
        ],
        "L2Cache": [
            f"aiv_{op}_{loc}_{event}"
            for op in ("read", "write")
            for loc in ("close", "far")
            for event in ("hit", "miss")
        ],
        "MemoryUB": ["aiv_ub_read_bw_vector(GB/s)", "aiv_ub_write_bw_vector(GB/s)"],
        "PipeUtilization": [
            "aiv_total_cycles",
            "aiv_time(us)",
            "aiv_mte2_ratio",
            "aiv_mte3_ratio",
            "aiv_vec_ratio",
            "aiv_scalar_ratio",
        ],
    }
    n = int(header["Block Dim"])
    rows = [
        dict(direction=direction, block=i, task_us=header["Task Duration(us)"])
        for i in range(n)
    ]
    for kind, names in fields.items():
        values = read(folder, kind)
        if sorted(int(v["block_id"]) for v in values) != list(range(n)):
            raise ValueError("Missing or duplicated blocks")
        for v in values:
            rows[int(v["block_id"])].update({k: v[k] for k in names})
    return rows


def describe(rows):
    def total(key):
        return sum(float(r[key]) for r in rows)

    def rate(op):
        hits, misses = (
            sum(total(f"aiv_{op}_{loc}_{event}") for loc in ("close", "far"))
            for event in ("hit", "miss")
        )
        return 100 * hits / (hits + misses)

    src = total("read_main_memory_datas(KB)")
    dst = total("write_main_memory_datas(KB)")
    us = float(rows[0]["task_us"])
    print(
        rows[0]["direction"],
        len(rows),
        "AIVs",
        us,
        "us",
        src,
        dst,
        "KiB read/write",
        (src + dst) * 1024 / us / 1000,
        "GB/s",
        rate("read"),
        rate("write"),
        "L2 read/write hit %",
        total("aiv_mte2_instructions"),
        total("aiv_mte3_instructions"),
        "MTE2/MTE3",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (root,) = args.directory.rglob("quant_fp4_bytes_kernel")
    pack, unpack = (collect(root / str(i), d) for i, d in enumerate(("pack", "unpack")))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pack[0]), lineterminator="\n")
        writer.writeheader()
        for data in (pack, unpack):
            describe(data)
            writer.writerows(data)


if __name__ == "__main__":
    main()
