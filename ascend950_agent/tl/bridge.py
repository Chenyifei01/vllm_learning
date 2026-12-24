"""Measure one C/V handoff at a time using matched, single-launch MIX kernels."""

import sys
from pathlib import Path
from statistics import median

from ..evaluator import median_interval, ordered_drift, require
from ..judge import read_case
from ..offline.agent import sha
from . import cv, pipeline, runtime
from .export import verify_export
from .plan import dataset, save, signature
from .policy import REPEATS, WARMUP, groups, measured
from .pto_routes import verify_control, verify_lowered
from .replay import replay

PREHEAT = 128


def variants(design):
    require(design["kind"] == "matmul_relu", "直通对照需要已验证的 MIX 算子")
    m, k, n = design["m"], design["k"], design["n"]
    # One tile per logical block avoids loop-carried reuse of workspace flags.
    options = [v for v in design["variants"] if v["stages"] == 1 and v["reuse"] == "none"]
    tile = max(options, key=lambda v: v["tile"] * v["width"])
    bm, bn = tile["tile"], tile["width"]
    blocks = (m // bm) * (n // bn)
    require(blocks <= 1024, "直通对照要求不超过 1024 个独立输出块")
    result = []
    for i, via in enumerate([None, "cv"] + (["vc"] if design["pre_relu"] else [])):
        size = 0 if not via else m * n if via == "cv" else blocks * bm * k
        v = dict(id=i, symbol=f"tl_bridge_v{i}", tile=bm, width=bn, blocks=blocks,
                 reuse="none", stages=1, via_gm=via, scratch=size)
        source = cv._emit(v, m, k, n, design["pre_relu"], via_gm=via)
        result.append(dict(v, source=source, sha256=sha(source.encode())))
    return result


def _inspect(text, v, pre):
    if v["via_gm"]:
        return verify_control(text, v["symbol"], pre, v["via_gm"])
    return verify_lowered(text, v["symbol"], pre)


def _scratch(design, v, inputs):
    import numpy as np
    x, w = inputs
    x = x.reshape(design["m"], design["k"])
    if design["pre_relu"]:
        x = np.maximum(x, 0)
    if v["via_gm"] == "vc":
        # Work is row-major. Every column tile gets its own copy of the left tile.
        return np.repeat(x.reshape(-1, v["tile"], design["k"]), design["n"] // v["width"], axis=0).ravel()
    if v["via_gm"] == "cv":
        return np.matmul(x, w.reshape(design["k"], design["n"]), dtype=np.float32).ravel()


def _execute(folder, design, cfg, jobs, meta):
    require(pipeline.probe() == meta["runtime_soc"], "对照设备与原实验不同")
    hardware = runtime.environment()
    require(dict(hardware, arch=3510) == meta, "对照环境或后端与原实验不同")
    import numpy as np
    import torch

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        buffers = runtime.Buffers(torch, design, cfg["seeds"])
        # Keep kernels, graphs and all captured pointers alive until the last replay.
        graphs, kernels, workspaces, records = {}, {}, {}, []

        def check_scratch(i, j, check):
            if i not in workspaces:
                return
            ref = _scratch(design, jobs[i], buffers.data[j][0])
            data = workspaces[i].cpu().numpy()
            require((data[:64] == 111).all() and (data[-64:] == 111).all()
                    and np.array_equal(data[64:-64], ref), "中间量或保护区不符")
            check["scratch"] = sha(ref)

        for v in jobs:
            i = v["id"]
            print(f"compile v{i}", flush=True)
            kernel, info = runtime.compile_one(v, meta["backend"])
            kernels[i] = kernel
            lowered = kernel.get_kernel_source()
            info["routes"] = _inspect(lowered, v, design["pre_relu"])
            (folder / f"lowered-v{i}.txt").write_bytes(lowered.encode())
            size = v["scratch"]
            if size:
                dtype = torch.float16 if v["via_gm"] == "vc" else torch.float32
                workspaces[i] = torch.empty((size + 128,), dtype=dtype, device="npu:0")
            buffers.args = [*buffers.inputs, *([workspaces[i][64:-64]] if size else []), buffers.out]
            records.append(dict(artifact=info, checked=[]))
            for j in (0, 1):
                buffers.reset(j)
                if size:
                    workspaces[i].fill_(111)
                    workspaces[i][64:-64].fill_(float("nan"))
                kernel(*buffers.args)
                stream.synchronize()
                check = buffers.verify(j)
                require(check["passed"], "直通对照精度错误")
                check_scratch(i, j, check)
                records[i]["checked"].append(check)
            graphs[i], check = runtime.capture(torch, stream, kernel, buffers)
            require(check["passed"], "图回放误差")
            check_scratch(i, 0, check)
            records[i]["graph"] = check
        save(folder / "checks.json", records)
        # Host reference work and compilation may leave the device idle.
        # Finish the same preheat for every graph before randomized timing.
        for _ in range(cfg["preheat"]):
            for graph in graphs.values():
                graph.replay()
        stream.synchronize()
        runtime.measure(torch, graphs, folder)("pairs", cfg["groups"], signature([cfg, records]))
        for i, graph in graphs.items():
            check_scratch(i, 0, {})
            buffers.reset(1)
            graph.replay()
            stream.synchronize()
            check = buffers.verify(1)
            require(check["passed"], "计时后图回放误差")
            check_scratch(i, 1, check)
            records[i]["final"] = check
        save(folder / "final.json", records)


def _summary(jobs, cfg, data):
    _, pairs, ordered = measured(data, 0, cfg["groups"])
    drift = ordered_drift(dict(ordered_baselines_us=ordered),
                          dict(trials=[dict(pairs_us=p) for p in pairs.values()]))
    results = []
    for v in jobs[1:]:
        times = pairs[v["id"]]
        gain = median_interval([1 - direct / staged for direct, staged in times], alpha=0.05 / len(pairs))
        results.append(dict(via_gm=v["via_gm"], direct_us=median(a for a, _ in times),
                            via_gm_us=median(b for _, b in times), reduction=gain,
                            extra_logical_bytes=2 * v["scratch"] * (2 if v["via_gm"] == "vc" else 4)))
    return dict(tile=[jobs[0]["tile"], jobs[0]["width"]], blocks=jobs[0]["blocks"],
                batches=cfg["batches"], pairs_sha256=signature(data), results=results, drift=drift,
                scope="每个逻辑块只处理一个 tile。同一核内分别改动一个交接方向，含相应同步和布局开销。"
                      "使用热态图回放。逻辑字节量不代表实测 HBM 流量。")


def _prepare(root):
    design, result = replay(root)
    verify_export(root, design, result)
    jobs = variants(design)
    settings = read_case(root / "settings.json")
    meta = read_case(root / "checks.json")["meta"]
    seed, batches = settings["seed"], settings["batches"]
    order = groups(0, list(range(1, len(jobs))), batches, seed + 20000, False)
    cfg = dict(protocol="cv-bridge-v2", preheat=PREHEAT, context=result["judge"]["context_id"], meta=meta,
               seeds=[seed, (seed + 1) % 2**32], batches=batches, groups=order, repeats=REPEATS,
               warmup=WARMUP, sources=[v["sha256"] for v in jobs])
    return design, jobs, cfg


def experiment(root, folder, *, offline=False, isolated=False):
    design, jobs, cfg = _prepare(root)

    def read(name):
        return read_case(folder / (name + ".json"))

    if offline and read("plan").get("protocol") == "cv-bridge-v1":
        cfg["protocol"] = "cv-bridge-v1"
        cfg.pop("preheat")
    if not offline:
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / "plan.json", cfg)
        for v in jobs:
            (folder / f"v{v['id']}.py").write_bytes(v["source"].encode())
        if isolated:
            pipeline.launch(folder, "bridge", [sys.executable, "-B", "-m", "ascend950_agent.tl.bridge",
                                               str(root.resolve()), str(folder.resolve())])
        else:
            _execute(folder, design, cfg, jobs, cfg["meta"])
    records, final = read("checks"), read("final")
    require(cfg == read("plan") and len(records) == len(final) == len(jobs), "对照实验参数或记录数已变化")
    refs = [dataset(design, seed) for seed in cfg["seeds"]]
    for i, v in enumerate(jobs):
        raw = (folder / f"lowered-v{i}.txt").read_bytes()
        info = records[i]["artifact"]
        require(sha((folder / f"v{i}.py").read_bytes()) == v["sha256"] == info["source"]
                and sha(raw) == info["lowered"] and info["routes"] == _inspect(raw.decode(), v, design["pre_relu"]),
                "对照源码、PTO 路径或摘要不符")
        checks = records[i]["checked"]
        require(len(checks) == 2 and final[i] == dict(records[i], final=final[i]["final"]), "对照复验缺失")
        for j, (inputs, expected, identity) in enumerate(refs):
            check = checks[j]
            if v["scratch"]:
                require(check.get("scratch") == sha(_scratch(design, v, inputs)), "GM 中间量摘要不符")
            graph = records[i]["graph"] if not j else final[i]["final"]
            require(check == graph and check["dataset"] == identity and check["output"] == sha(expected)
                    and check["passed"] is True and check["guards"] is True and check["checked"] == design["size"]
                    and check["max_abs"] == check["mismatches"] == check["nonfinite"] == check["atol"] == check["rtol"] == 0,
                    "对照精度记录不符")
    frozen = signature([cfg, records])
    data = read("pairs")
    require(read("pairs.plan") == dict(groups=cfg["groups"], frozen=frozen) and data["frozen"] == frozen,
            "对照配对计划与构建不符")
    summary = _summary(jobs, cfg, data)
    if not offline:
        save(folder / "result.json", summary)
    require(read("result") == summary, "对照原始计时或结论已变化")
    return summary


def compare(pairs):
    """Refuse a stable speedup when fresh launches disagree, even with tight within-run intervals."""
    require(len(pairs) >= 2, "需要至少两次直通对照实验")
    seen, identities, seeds = set(), set(), set()
    rows = []
    for root, folder in pairs:
        result = experiment(root, folder, offline=True)
        plan = read_case(folder / "plan.json")
        settings = read_case(root / "settings.json")
        artifacts = [c["artifact"] for c in read_case(folder / "checks.json")]
        fixed = {k: v for k, v in plan.items() if k not in ("context", "groups", "seeds")}
        identities.add(signature([settings["device"], settings["frequency"], settings["plan"], fixed, artifacts]))
        key = result["pairs_sha256"]
        require(key not in seen, "不可重复使用同一组计时")
        seen.add(key)
        seeds.add(plan["seeds"][0])
        rows.append(dict(seed=plan["seeds"][0], drift=result["drift"], results=result["results"]))
    require(len(identities) == 1, "实验的协议、构建、形状或设备不同")
    directions = []
    for column in zip(*(row["results"] for row in rows)):
        direct = [item["direct_us"] for item in column]
        staged = [item["via_gm_us"] for item in column]
        low, high = zip(*(item["reduction"]["interval"] for item in column))
        spread = max(max(x) / min(x) - 1 for x in (direct, staged))
        stable = (len(seeds) >= 2 and spread <= 0.05 and
                  all(row["drift"]["status"] == "OK" for row in rows))
        verdict = "REMEASURE"
        if stable:
            verdict = "DIRECT" if min(low) > 0 else "GM" if max(high) < 0 else "INCONCLUSIVE"
        directions.append(dict(via_gm=column[0]["via_gm"], max_spread=spread, decision=verdict))
    return dict(distinct_seeds=len(seeds), directions=directions, runs=rows)


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:])
    design, jobs, cfg = _prepare(source)
    require(read_case(destination / "plan.json") == cfg, "对照实验配置已变化")
    _execute(destination, design, cfg, jobs, cfg["meta"])
