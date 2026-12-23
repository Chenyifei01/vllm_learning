"""Evidence schema, statistics and exact matching for the 950 microbenchmarks."""

import re
from dataclasses import asdict, astuple, dataclass
from math import prod
from statistics import median

if __package__:
    from .evaluator import context_id, median_interval, positive, require, valid_text
else:
    from evaluator import context_id, median_interval, positive, require, valid_text


SCHEMA = "ascend950.bench.v1"
NAMES = {1: "copy", 2: "add", 3: "dual_copy", 4: "vf_add"}
IO = {1: (1, 1), 2: (2, 1), 3: (2, 2)}


def integer(n, lo, hi):
    return type(n) is int and lo <= n <= hi


@dataclass(frozen=True)
class Job:
    pattern: int
    elements: int
    blocks: int
    slots: int = 1
    rounds: int = 0
    chains: int = 0

    @property
    def name(self):
        if self.pattern == 4:
            return f"vf_add/{self.chains}x{self.rounds}"
        return f"{NAMES[self.pattern]}/{self.elements}/{self.blocks}/{self.slots}"

    @property
    def bytes_per_launch(self):
        return self.elements * 4 * sum(IO[self.pattern]) if self.pattern in IO else None

    @property
    def allocation(self):
        return (self.bytes_per_launch or 4096) * self.slots

    def check(self, cores, repeats):
        require(all(type(n) is int for n in astuple(self)), "探针参数必须为整数")
        require(1 <= self.slots <= 16 and repeats % self.slots == 0, "每批启动次数须为地址组数的倍数")
        if self.pattern == 4:
            require((self.elements, self.blocks, self.slots) == (512, 1, 1)
                    and self.chains in (1, 8) and 3 <= self.rounds <= 65535, "VF 参数不合法")
        else:
            require(self.pattern in IO and self.rounds == self.chains == 0, "未知流量模式")
            require(64 <= self.elements <= 2**26 and self.elements % 64 == 0, "元素数须为 64 的倍数且不超过 2^26")
            require(1 <= self.blocks <= min(cores, self.elements // 64), "分核超过有效工作量或可用核数")
        require(self.allocation <= 2**30, f"{self.name} 超过单点 1 GiB 分配上限")


def check_protocol(protocol):
    for key, lo, hi in (("batches", 12, 256), ("repeats", 1, 1024), ("warmup", 1, 128)):
        require(integer(protocol[key], lo, hi), f"{key} 须在 {lo} 至 {hi} 之间")


def plan(cores, protocol, sizes, slots, blocks=None):
    require(integer(cores, 1, 1024), "AIV 数量无效")
    check_protocol(protocol)
    counts = blocks or sorted({1, max(1, cores // 2), cores})
    # A minimum useful copy includes dispatch, queue setup and transfers.
    jobs = [Job(1, 64, 1)]
    for n in sizes:
        for b in counts:
            if blocks is None and b > n // 64:
                continue
            jobs.extend(Job(p, n, b, s) for s in slots for p in IO)
    jobs.extend(Job(4, 512, 1, 1, r, c) for r in (2048, 8192, 32768) for c in (1, 8))
    jobs = list(dict.fromkeys(jobs))
    require(len(jobs) <= 512, "每轮最多 512 个点")
    for job in jobs:
        job.check(cores, protocol["repeats"])
    return jobs


def check_device(meta):
    require(integer(meta["aiv"], 1, 1024) and meta["arch"] == 3510, "需要 3510 架构及有效 AIV 数")
    require(meta["soc"] in {"Ascend950PR", "Ascend950DT"}, "需要明确 950 子型号")
    require(valid_text(meta["device"]) and valid_text(meta["frequency"]), "需要设备标识与频率策略")
    name = meta["runtime_soc"].replace(" ", "")
    require(re.fullmatch(meta["soc"] + r"(?:[_-][A-Za-z0-9_-]+)?", name, flags=re.I),
            "运行时型号无法与目标 SKU 对齐，请核对设备 0 和运行时报告的型号")


def summarize(db):
    require(db["schema"] == SCHEMA and db["origin"] in ("demo", "board"), "未知标定记录")
    meta, protocol = db["hardware"], db["protocol"]
    check_device(meta)
    check_protocol(protocol)
    require(protocol["scope"] == "acl_event_batch", "未知计时范围")
    if db["origin"] == "board":
        require(meta["device"] != "simulated" and
                all(re.fullmatch("[0-9a-f]{64}", db[k]) for k in ("binary_sha256", "source_sha256")),
                "实板记录缺少构建信息")
    require(0 < len(db["points"]) <= 512, "无有效测量点或测量点过多")
    seen, rows = set(), []
    for point in db["points"]:
        job = Job(**point["job"])
        job.check(meta["aiv"], protocol["repeats"])
        require(job not in seen, "重复测量点")
        seen.add(job)
        require(point["verified"] is True, "探针未通过输出验证")
        samples = point["batch_ms"]
        require(isinstance(samples, list) and len(samples) == protocol["batches"]
                and all(positive(ms) for ms in samples), "计时样本缺失或非法")
        times = [ms * 1000 / protocol["repeats"] for ms in samples]
        stats = median_interval(times)
        low, high = stats["interval"]
        row = {"name": job.name, "job": asdict(job), "us": stats,
               "relative_width": (high - low) / stats["median"]}
        if job.bytes_per_launch:
            row.update(logical_bytes=job.bytes_per_launch,
                       logical_gb_s=job.bytes_per_launch / stats["median"] / 1000,
                       logical_gb_s_range=[job.bytes_per_launch / t / 1000 for t in (high, low)])
        rows.append(row)
    verified = db["origin"] == "demo" or db.get("vf_loop_add_counts") == [1, 8]
    return {"origin": db["origin"], "hardware": meta, "protocol": protocol,
            "points": rows, "vf": [_vf_slope(rows, c) if verified else
                                    {"chains": c, "status": "CHECK_ASSEMBLY"} for c in (1, 8)]}


def _vf_slope(rows, chains):
    """Estimate incremental wall time. Never infer a peak instruction rate."""
    pairs = sorted((r["job"]["rounds"], r["us"]) for r in rows if r["job"]["chains"] == chains)
    result = {"chains": chains, "status": "INSUFFICIENT"}
    if len(pairs) < 3:
        return result
    (x0, y0), (x1, y1) = pairs[0], pairs[-1]
    delta = y1["median"] - y0["median"]
    if y1["interval"][0] <= y0["interval"][1]:
        return dict(result, status="UNRESOLVED")
    slope = delta / (x1 - x0)
    error = max(abs(y["median"] - y0["median"] - (x - x0) * slope)
                for x, y in pairs[1:-1]) / delta
    if error > 0.10 or any(b[1]["median"] <= a[1]["median"] for a, b in zip(pairs, pairs[1:])):
        return dict(result, status="NONLINEAR", relative_error=error)
    return dict(result, status="ESTIMATE", relative_error=error, ns_per_round=slope * 1000,
                ns_per_vector_add=slope * 1000 / chains, elements_per_us=64 * chains / slope)


def compare(databases):
    """Compute an envelope of per-run intervals. Never pool launches across runs."""
    require(len(databases) >= 2, "跨轮检查需要至少两份独立采集")
    reports = [summarize(db) for db in databases]
    first = databases[0]
    require(first["origin"] == "board", "跨轮复核只接受实板采集")
    timestamps = set()
    grouped = {}
    for db, report in zip(databases, reports):
        require(all(db[key] == first[key] for key in
                    ("origin", "hardware", "protocol", "source_sha256", "binary_sha256")),
                "跨轮设备、协议或构建不一致")
        timestamp = db["collected_utc"]
        require(valid_text(timestamp) and timestamp not in timestamps, "缺少独立采集时间或重复提交同一轮")
        timestamps.add(timestamp)
        for row in report["points"]:
            if "logical_bytes" in row:
                grouped.setdefault(row["name"], []).append(row)
    points = []
    for name, rows in grouped.items():
        times = [r["us"]["median"] for r in rows]
        spread = max(times) / min(times) - 1
        width = max(r["relative_width"] for r in rows)
        status = "OK"
        if len(rows) < 2:
            status = "INSUFFICIENT"
        elif width > 0.05:
            status = "NOISY"
        elif spread > 0.05:
            status = "DRIFT"
        envelope = [min(r["us"]["interval"][0] for r in rows), max(r["us"]["interval"][1] for r in rows)]
        points.append({"name": name, "run_medians_us": times, "spread": spread, "max_width": width,
                       "status": status, "job": rows[0]["job"], "logical_bytes": rows[0]["logical_bytes"],
                       "us": {"median": median(times), "interval": envelope}})
    return {"origin": first["origin"], "hardware": first["hardware"], "protocol": first["protocol"],
            "runs": len(reports), "points": points,
            "usable": sum(p["status"] == "OK" for p in points)}


def with_reference(case, db, source, replicas=()):
    """Attach exactly one independently measured analogue. Never construct a bound."""
    report = compare([db, *replicas]) if replicas else summarize(db)
    ctx, meta, protocol = case["context"], report["hardware"], report["protocol"]
    require(case["origin"] == report["origin"], "模拟数据和实板数据不能混用")
    require(case["origin"] == "demo" or replicas, "单轮实板数据只用于诊断，自动匹配需追加独立的 --calibration")
    require(not any(t["kind"] == "reference" for t in case.get("resources", [])),
            "已有经验参照，请分别分析，避免叠加")
    for key in ("soc", "device", "frequency", "aiv"):
        require(ctx[key] == meta[key], f"标定与目标的 {key} 不同")
    require(ctx["scope"] == protocol["scope"] and ctx["repeats"] == protocol["repeats"],
            "计时边界或批内启动次数不匹配")
    require(ctx["mode"] == "SIMD" and ctx["layout"] == "ND" and ctx["dtype"] == "fp32"
            and ctx.get("contiguous") is True, "仅自动匹配连续 FP32 ND 的 SIMD 读写")
    slots, blocks = ctx["slots"], ctx["blocks"]
    require(integer(slots, 1, 16) and integer(blocks, 1, meta["aiv"]), "地址组数或分核无效")
    require(ctx["cache"] == ("warm" if slots == 1 else "rotating"), "缓存访问协议不同")
    tensors = case["tensors"]
    require(tensors and all(t["dtype"] == "fp32" and t["shape"] == tensors[0]["shape"]
                            and t["io"] in ("read", "write") for t in tensors),
            "只支持读写张量等长且同形状的参照")
    shape = tensors[0]["shape"]
    require(shape and all(type(n) is int and n > 0 for n in shape), "无效张量形状")
    require(ctx["shape"].lower().replace("×", "x").replace(" ", "") == "x".join(map(str, shape)),
            "context.shape 与张量形状不一致，自动匹配请使用 2048x2048 这样的格式")
    reads = sum(t["io"] == "read" for t in tensors)
    pair = (reads, len(tensors) - reads)
    jobs = [r for r in report["points"] if IO.get(r["job"]["pattern"]) == pair
            and (r["job"]["elements"], r["job"]["blocks"], r["job"]["slots"]) ==
            (prod(shape), blocks, slots)]
    require(len(jobs) == 1, "没有匹配的测量点，请按目标规模、读写模式、地址组数和分核重采")
    point = jobs[0]
    if replicas:
        require(point["status"] == "OK", f"{point['name']} 跨轮校验未通过，{point['status']}")
    else:
        require(point["relative_width"] <= 0.05, "参照计时区间过宽，请重新标定")
    term = {"kind": "reference", "resource": point["name"], "unit": "B", "work": "logical_bytes",
            "per_us": point["logical_bytes"] / point["us"]["median"],
            "interval_us": point["us"]["interval"], "source": source, "context_id": context_id(case),
            "soc": ctx["soc"], "scope": ctx["scope"], "cache": ctx["cache"],
            "calibration_runs": len(point.get("run_medians_us", [0]))}
    return {**case, "resources": [*case.get("resources", []), term]}
