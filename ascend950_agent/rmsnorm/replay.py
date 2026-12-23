"""Re-run selection and confirmation from exported CSVs, logs and JSON files."""

from types import SimpleNamespace

from ..calibrate import read_device
from ..evaluator import context_id, require
from ..judge import read_case, run
from ..msopprof_reader import read_profile
from .board import parse, vs_original
from .policy import (REPEATS, VARIANTS, WARMUP, decide, freeze, plan, rivals_for,
                     schedule, search)


def replay(folder):
    def load(label):
        return read_case(folder / f"{label}.json")

    meta = load("hardware")
    manifest = load("manifest")
    n = manifest["rows"]
    seed = manifest["seed"]
    spec = plan(n, meta["aiv"])
    require(spec == load("plan"), "计划与当前契约不一致")
    versions = list(range(len(VARIANTS)))
    builds = manifest["binary"]
    inputs = load("target")["inputs"]

    def log(label, rows, jobs):
        raw = (folder / f"{label}.log").read_text(encoding="utf-8")
        require(meta == read_device(raw, SimpleNamespace(**meta)), f"{label} 设备不一致")
        return parse(raw, rows, jobs, meta["aiv"])

    def verify(label, rows, data_seed, variants):
        d = load(label)
        require(d["rows"] == rows and d["seed"] == data_seed and d["guards_intact"] is True,
                f"{label} 验证记录不匹配")
        if label in ("target", "final"):
            require(d["inputs"] == inputs, "目标输入不一致")
        log(label, rows, [(i, 0, 0) for i in variants])
        for i in variants:
            v = d["variants"][str(i)]
            require(v["passed"] is True and v["mismatches"] == v["nonfinite"] == 0 and
                    v["checked"] == rows * spec["contract"]["cols"] and
                    all(v[t] == spec["contract"]["tolerance"][t] for t in ("atol", "rtol")),
                    f"{label} v{i} 未通过全量精度验证")

    verify("single", 1, seed + 1, versions)
    verify("tail", 2 * meta["aiv"] + 1, seed + 2, versions)
    verify("target", n, seed, versions)

    def profile(v):
        label = f"profile-v{v}"
        launch = load(f"{label}/launch")
        require(launch["variant"] == v and launch["rows"] == n and launch["binary"] == builds and
                launch["hardware"] == meta and launch["inputs"] == inputs and launch["verified"] is True,
                f"{label} 采集绑定错误")
        log(label, n, [(v, 0, 0)])
        data = read_profile(folder / label)
        require(data == launch["diagnostic"], "CSV 与留存的诊断不一致")
        return data

    def measure(groups, label, key=None):
        raw = load(label)
        require(raw["context_id"] == key and raw["binary"] == builds and raw["inputs"] == inputs
                and raw["groups"] == groups and raw["repeats"] == REPEATS and raw["warmup"] == WARMUP,
                f"{label} 计时方案不一致")
        samples = log(label, n, [(i, REPEATS, WARMUP) for group in groups for i in group])
        require(samples == raw["samples_us"], f"{label} 批次记录不一致")
        return samples

    require(manifest.get("counter_check") in (None, "gm-to-ub-v1"), "未知计数器检查协议")
    result = search(profile, measure, spec, legacy_order="counter_check" not in manifest)
    require(load("selection") == {**result, "signals": {str(k): v for k, v in result["signals"].items()}},
            "重放与原始搜索不一致")
    v = result["winner"]
    saved = load("frozen")
    # Select the original protocol from the pre-measurement identity, never
    # from potentially missing or edited timing fields in the final case.
    context = saved["case"]["context"]
    legacy = "baseline_protocol" not in context and "confirmation_scope" not in context
    scope = "neighbors" if legacy else context.get("confirmation_scope")
    rivals = rivals_for(v, scope)
    frozen = freeze(v, n, meta, builds, inputs, manifest["golden"], scope=scope)
    if legacy:
        del frozen["context"]["baseline_protocol"]
        del frozen["context"]["confirmation_scope"]
    key = context_id(frozen)
    groups = schedule(v, rivals, manifest["batches"], seed + 3, True)
    require(saved == dict(case=frozen, context_id=key, groups=groups), "留出场景已改变")
    verify("final", n, seed, [v, *rivals])
    checks = load("verification")
    require(checks["context_id"] == key, "验证记录未绑定到当前场景")
    samples = measure(groups, "holdout", key)
    case, report, original = decide(frozen, v, groups, samples,
                                    {int(k): flag for k, flag in checks["results"].items()}, "holdout.json")
    if legacy:
        del case["timing"]["ordered_baselines_us"]
        report = run([case], [])
    if original:
        require(load("vs-original") == vs_original(original), "相对起始版本的统计与留出数据不符")
    require(case == load("case") and report == load("judge"), "重算与留存的判断不同")
    return report
