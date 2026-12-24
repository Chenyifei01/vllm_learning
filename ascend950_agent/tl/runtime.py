"""Private worker for a single explicit device job. Never load a saved candidate."""
import importlib.util
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

from ..evaluator import require
from ..judge import read_case
from ..offline.agent import sha
from . import feedback
from .debug import diagnose, mismatch
from .plan import ATOL, RTOL, dataset, load, save, signature
from .policy import REPEATS, WARMUP, confirmation
from .pto_routes import verify_lowered
from .softmax_contract import properties

GUARD = 64


def environment():
    import torch
    import torch_npu
    import tilelang
    import tilelang.ascend.language as T

    require(os.getenv("TILELANG_DEFAULT_TARGET") in ("pto", "ascend"), "请在启动环境指定 TILELANG_DEFAULT_TARGET")
    require(torch.npu.device_count() == 1, "应仅让一张目标 NPU 可见")
    torch.npu.set_device(0)
    props = torch.npu.get_device_properties(0)
    require(re.fullmatch(r"Ascend950(?:DT|PR)(?:_\w+)?", props.name), "设备不是 Ascend 950")
    require(hasattr(T, "SimtVF") and hasattr(T, "SimdVF"), "缺少 TileLang Ascend 向量 API")
    return dict(runtime_soc=props.name, aiv=int(props.vector_core_num), aic=int(props.cube_core_num),
                torch=str(torch.__version__),
                torch_npu=str(torch_npu.__version__), tilelang=str(tilelang.__version__),
                backend=os.environ["TILELANG_DEFAULT_TARGET"])


def compile_one(v, backend):
    # Source inspection by the frontend requires a physical module path.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "op.py"
        path.write_bytes(v["source"].encode())
        spec = importlib.util.spec_from_file_location("generated_" + v["symbol"], path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = module.build()
        lowered = kernel.get_kernel_source()
        require(isinstance(lowered, str) and v["symbol"] in lowered, "无法确认实际编译的 kernel 名")
        is_pto = "pto.jit(" in lowered or "pto::" in lowered or "pto/pto-" in lowered
        require((backend == "pto" and is_pto) or
                (backend == "ascend" and not is_pto and ("__aicore__" in lowered or "AscendC" in lowered)),
                "编译产物与请求后端不符")
        return kernel, dict(source=v["sha256"], lowered=sha(lowered.encode()),
                            target=str(kernel.target), executor=str(kernel.execution_backend))


class Buffers:
    def __init__(self, torch, design, seeds):
        self.torch = torch
        self.softmax = design["kind"] == "softmax"
        self.exact = design["kind"] == "matmul_relu"
        self.shape = design["tensors"][-1]["shape"]
        self.data = [dataset(design, seed) for seed in seeds]
        self.inputs = [torch.from_numpy(x).npu() for x in self.data[0][0]]
        self.host = torch.full((design["size"] + 2 * GUARD,), 12345.0, dtype=torch.float32)
        self.host[GUARD:-GUARD].fill_(float("nan"))
        self.storage = self.host.npu()
        self.out = self.storage[GUARD:-GUARD]
        self.args = [*self.inputs, self.out]

    def reset(self, index):
        for target, value in zip(self.inputs, self.data[index][0]):
            target.copy_(self.torch.from_numpy(value))
        self.storage.copy_(self.host)

    def verify(self, index):
        import numpy as np
        inputs, expected, identity = self.data[index]
        data = self.storage.cpu().numpy()
        require((data[:GUARD] == 12345).all() and (data[-GUARD:] == 12345).all(), "输出保护区被改写")
        for x, base in zip(self.inputs, inputs):
            require(np.array_equal(x.cpu().numpy(), base), "输入保护区或只读输入被改写")
        x = data[GUARD:-GUARD]
        result = mismatch(x, expected, 0 if self.exact else ATOL, 0 if self.exact else RTOL, self.shape)
        if self.softmax:
            result["row_check"] = properties(x, self.shape)
            result["passed"] = result["passed"] and result["row_check"]["passed"]
        return dict(result, dataset=identity, output=sha(x), guards=True)


def capture(torch, stream, kernel, buffers):
    graph = torch.npu.NPUGraph()
    stream.synchronize()
    with torch.npu.graph(graph, stream=stream):
        for _ in range(REPEATS):
            kernel(*buffers.args)
    buffers.reset(0)
    graph.replay()
    stream.synchronize()
    return graph, buffers.verify(0)


def measure(torch, graphs, folder):
    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]

    def run(label, order, frozen=None):
        record = dict(groups=order, frozen=frozen)
        save(folder / (label + ".plan.json"), record)
        rows = []
        for group in order:
            for v in group:
                g = graphs[v]
                for _ in range(WARMUP):
                    g.replay()
                start.record()
                g.replay()
                end.record()
                end.synchronize()
                rows.append([v, start.elapsed_time(end) * 1000 / REPEATS])
        record["rows"] = rows
        save(folder / (label + ".json"), record)
        return record
    return run


def execute(root, settings, design, profile, *, explore=False):
    hardware = environment()
    import torch
    require(hardware["runtime_soc"] == settings["chip"] and hardware["backend"] == settings["backend"] and
            hardware["runtime_soc"].split("_")[0] == design["target"]["soc"] and
            hardware["aiv"] == design["target"]["aiv"], "设备或可用核数和设计不符")
    meta = dict(hardware, arch=settings["arch"])
    if design["kind"] == "matmul_relu":
        require(hardware["backend"] == "pto" and hardware["aic"] == design["target"]["aic"]
                and hardware["aiv"] == 2 * hardware["aic"], "MIX 需要匹配的 PTO 环境及 1:2 的 AIC/AIV 配置")
    else:
        meta.pop("aic", None)
    seeds = [settings["seed"]]
    if profile is None:
        seeds.append((seeds[0] + 1) % 2**32)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        buffers = Buffers(torch, design, seeds)
        order = [profile] if profile is not None else settings["order"]
        graphs, kernels, checks = {}, {}, {}
        for i in order:
            v = design["variants"][i]
            print(f"compile v{i}", flush=True)
            try:
                kernel, info = compile_one(v, hardware["backend"])
            except Exception:
                trace = traceback.format_exc()
                failure = diagnose("compile", trace)
                if i == 0 or profile is not None or failure["action"] != "skip_candidate":
                    raise
                (root / f"compile-v{i}.log").write_text(trace, encoding="utf-8")
                checks[str(i)] = dict(status="compile_error", diagnosis=failure)
                continue
            if design["kind"] == "matmul_relu":
                lowered = kernel.get_kernel_source()
                info["routes"] = verify_lowered(lowered, v["symbol"], design["pre_relu"])
                if profile is None and not explore:
                    with (root / f"lowered-v{i}.txt").open("xb") as f:
                        f.write(lowered.encode())
            report = dict(artifact=info, build=signature([meta, info]) + f"/v{i}", checks=[])
            checks[str(i)] = report
            for j in range(len(seeds)):
                buffers.reset(j)
                kernel(*buffers.args)
                stream.synchronize()
                check = buffers.verify(j)
                report["checks"].append(check)
                if not check["passed"]:
                    break
            if profile is None and check["passed"]:
                graph, check = capture(torch, stream, kernel, buffers)
                report["checks"].append(check)
                if check["passed"]:
                    graphs[i], kernels[i] = graph, kernel
            report["status"] = "pass" if check["passed"] else "precision_error"
            if not check["passed"]:
                report["diagnosis"] = diagnose("precision", "mismatches=1")
            print(f"verify v{i} {report['status']}", flush=True)
            if profile is not None:
                save(root / f"launch-v{i}.json", dict(meta=meta, entry=report))
                require(check["passed"], "采集期间精度未通过")
                return
            save(root / f"check-v{i}.json", report)
            require(i or check["passed"], "基线精度未通过")
        save(root / "checks.json", dict(meta=meta, entries=checks))
        buffers.reset(0)
        stream.synchronize()
        logs = {}
        sample = measure(torch, graphs, root)

        def record(label, order, frozen=None):
            data = sample(label, order, frozen)
            logs[label] = signature(data)
            return data

        if explore:
            save(root / "result.json", feedback.explore(settings, checks, record))
            save(root / "timing-digests.json", logs)
            return
        summary = confirmation(design, settings, meta, checks, record)
        save(root / "timing-digests.json", logs)
        winner = summary["version"]
        last = buffers.verify(0)
        require(last["passed"], "计时结束时精度未通过")
        buffers.reset(1)
        graphs[winner].replay()
        stream.synchronize()
        final = buffers.verify(1)
        save(root / "final.json", dict(version=winner, last=last, result=final))
        require(final["passed"], "胜出版本最终精度未通过")
        save(root / "result.json", summary)


if __name__ == "__main__":
    if sys.argv[1] == "doctor":
        print(json.dumps(environment()))
    else:
        folder = Path(sys.argv[1])
        config = read_case(folder / sys.argv[2])
        plan = load(folder / "golden.txt", folder / "spec.json")
        pilot = sys.argv[2] == feedback.EXPLORATION
        if plan["kind"] in feedback.KINDS and sys.argv[2] != "config.json":
            from .pipeline import diagnostic
            plan, settings, _, _ = feedback.reconstruct(folder, plan, read_case(folder / "config.json"),
                                                       diagnostic, exploratory=pilot)
            require(settings == config, "采集与追加候选不一致")
        require(signature(plan) == config["plan"], "输入已变化")
        index = int(sys.argv[3]) if len(sys.argv) == 4 else None
        exploring = pilot and index is None
        execute(folder / "explore" if exploring else folder, config, plan, index, explore=exploring)
