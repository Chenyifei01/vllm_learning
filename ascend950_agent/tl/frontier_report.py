"""Render a reproducible Markdown view of the evidence used by tl frontier."""


def _interval(bounds, fmt=".4f"):
    if not bounds:
        return "缺少区间"
    return "–".join(format(x, fmt) for x in bounds)


def _effects(run):
    lines = ["### 单项与组合对照", "",
             "正降幅表示保留版本更快。每对分别用对照的时延作分母，再求中位数。最后一列判断对照能否替代保留版本。"
             "各项效应不能相加。", "",
             "|对照|变化|类别|对数|保留 μs|对照 μs|降幅中位数|降幅区间|替代判断|",
             "|---|---|---|---:|---:|---:|---:|---|---|"]
    for x in sorted(run["effects"], key=lambda e: (not e["single"], e["version"])):
        label = "单项" if x["single"] else "组合或其它"
        keys = "、".join(x["changed"]) or "未分类"
        lines.append(f"|v{x['version']}|{keys}|{label}|{x['pairs']}|{x['winner_us']:.4f}|{x['other_us']:.4f}|"
                     f"{x['reduction']:.2%}|{_interval(x['interval'], '.2%')}|{x['decision']}|")
    return lines


def _profiles(run):
    lines = ["### 采集诊断", "",
             "msOpProf 流水均值和任务耗时来自单独采集，不能和图回放计时相加。缺少的计数保留为未知。", ""]
    rows = []
    for p in run["profiles"]:
        metrics = p["metrics"]
        prefix = f"- v{p['version']}" + (f"（第 {p['attempts']} 次采集）" if p["retry"] else "")
        if p["issue"]:
            lines.append(prefix + " 的采集有异常，暂停归因。" + p["issue"])
            continue
        pipes = [(k[:-8], t) for k, t in metrics.items() if k.endswith("_mean_us") and k.count("_") > 2]
        progress = "，".join(f"{k} {t:.4f} μs" for k, t in sorted(pipes, key=lambda t: -t[1])[:3])
        lines.append(prefix + " 的主要流水均值为 " + (progress or "未知") + "。")
        if p["windows"]:
            readings = "，".join(f"{k} {metrics[k]:.3f} KB" for k in (
                "gm_to_l1_kb", "gm_to_ub_kb", "l0c_to_gm_kb", "ub_to_gm_kb") if k in metrics)
            lines.append(f"- v{p['version']} 的搬运读数为 {readings}。")
            if metrics.get("residual_blocks"):
                size = metrics.get("residual_bytes_per_block", 128)
                lines.append(f"- v{p['version']} 的 AIC 分块 {metrics['residual_blocks']} 各出现 {size} B 额外配对读写，来源未明。")
            for role, d in p["windows"].items():
                pair = " + ".join(d["pair"])
                rows.append(f"|v{p['version']}|{role.upper()} × {d['rows']}|{', '.join(d['pipes'])}|"
                            f"{_interval(d['overlap_us'])}|{pair} {_interval(d['pair_us'])}|"
                            f"{_interval(d['uncovered_us'])}|{d['slowest']}|{d['tail_ratio']:.3f}|")
    if rows:
        lines += ["", "假设每列表示同一子块时间窗内的活跃时长。先逐子块算界，再按角色取均值。"
                  "这些是可行范围，未覆盖时长可能包含未列出的流水或停顿，不能据此确定同步等待。", "",
                  "|版本|子块|所列流水|至少两条同时活跃 μs|指定两条同时活跃 μs|未覆盖 μs|最慢子块|最大/均值|",
                  "|---|---|---|---|---|---|---|---:|", *rows]
        for name, bounds in run["uncovered_reduction_us"].items():
            if bounds[0] > 0:
                lines += ["", f"同窗假设下，{name.upper()} 所列流水平均未覆盖时长比 v0 至少减少 "
                          f"{bounds[0]:.4f} μs。这是采集窗口内的变化。"]
    return lines


def render(data):
    lines = [f"# {data['operator']} 性能极限评估", "", f"**{data['decision']}**　{data['advice']}", ""]
    cross = data["comparison"]
    if cross:
        lines.append(f"独立输入种子 {cross['distinct_seeds']} 个。")
        if cross["median_spread"] is not None:
            lines.append(f"同一版本的跨轮独立中位数相差 {cross['median_spread']:.3%}。")
    if data["required_us"] is not None:
        lines += ["", f"要证明剩余时延降幅不超过 5%，如果所有运行共用一个经复核的物理下界，"
                  f"它至少需要达到 **{data['required_us']:.5f} μs**。"
                  f"超过 {data['compatible_us']:.5f} μs 就会与至少一项实测区间重叠或冲突。"
                  "两个数字均从计时反推，不能作为物理证据。"]
        if data["required_us"] > data["compatible_us"]:
            lines.append("当前没有同时满足两项条件的公共值，需缩小计时区间或分场景复核。")
    if data["remaining_upper"] is not None:
        lines += ["", f"基于已提交的物理依据，跨轮剩余降幅上限为 {data['remaining_upper']:.3%}。"]
    if data["next_experiment"]:
        lines += ["", "## 下一项实板实验", "",
                  "两轮或更多运行中，分数使用融合指数差的单项对照区间均支持正收益。"
                  "用 [后续规格](next-spec.json) 另测行最大值变化时的修正系数。保留原有对照，"
                  "只改 alpha 计算并复验精度。对照无独立收益时保留原实现。"]
    lines += ["", f"初筛门槛为 2%，独立确认换版门槛为 {data['runs'][0]['min_gain']:.1%}。"
              "每轮使用最终独立确认样本。沿用候选数和确认轮数的校正，再按本次运行数分摊显著性水平。"
              "未拼接样本。原始搜索决定单独保留。", "",
              "|种子|保留|配对领先|通过/候选|独立中位数 μs|校正区间 μs|原行动|联合复核|物理界|经验参照|",
              "|---:|---|---|---|---:|---|---|---|---|---|"]
    for r in data["runs"]:
        timing = r["timing_us"]
        lines.append(f"|{r['seed']}|v{r['version']}|v{r['best_paired']}|{r['passed']}/{r['candidates']}|"
                     f"{timing['median']:.4f}|{_interval(timing['interval'])}|{r['original_action']}|"
                     f"{r['joint_action']}|{r['bound_status']}|{r['reference_status']}|")
    for r in data["runs"]:
        w = r["work"]
        lines += ["", f"## 种子 {r['seed']} 的 v{r['version']}", "",
                  "、".join(f"`{k}={v}`" for k, v in r["parameters"].items()), "",
                  f"语义读写共 {w['logical_bytes']:,} B，当前方案读写共 {w['plan_bytes']:,} B。"
                  f"按图回放中位数折算为 {w['logical_gb_s']:.2f} 和 {w['plan_gb_s']:.2f} GB/s。"
                  "逻辑流量不能直接当作 HBM 计数。", "",
                  "各张量读写遍数为 " + "、".join(f"{k} × {v}" for k, v in w["passes"].items()) + "。"]
        if "gemm_flops" in w:
            lines.append(f"每次乘加按两次运算，矩阵乘合计 {w['gemm_flops']:,} FLOP，"
                         f"折算为 {w['gemm_tflops']:.2f} TFLOP/s，未计向量操作。")
        if "query_schedule" in w:
            s = w["query_schedule"]
            q, tail = divmod(s["tiles"], s["blocks"])
            lines += ["", f"共 {s['tiles']} 个查询块。旧等分方案用 {s['uniform_blocks']} 个逻辑块，"
                      f"每块处理 {s['tiles'] // s['uniform_blocks']} 轮。新方案用 {s['blocks']} 个逻辑块，"
                      f"其中前 {s['blocks'] - tail} 个处理 {q} 轮，其余 {tail} 个处理 {q + 1} 轮。"
                      "不同工作量会影响最长子块与均值之比。"]
            peer = next((e for e in r["effects"] if e["single"] and e["changed"] == ["blocks"]), None)
            if peer:
                lines += ["", f"仅改变分核，对比 v{peer['version']}，保留版 v{r['version']} "
                          f"的配对时延降幅为 {peer['reduction']:.3%}，区间为 {_interval(peer['interval'], '.3%')}。"]
        for p in r["promotions"]:
            status = "通过" if p["passed"] else "暂缓换版"
            lines += ["", f"精调复验{status}。相对原版 v{p['previous']} 的独立配对降幅为 "
                      f"{p['reduction']:.3%}，联合复核区间为 {_interval(p['interval'], '.3%')}。"]
        for kind, term in r["dominant"].items():
            lines += ["", f"{kind} 中耗时最高的资源为 {term['resource']}，对应 {term['us']:.5f} μs。"]
        for note in r["gaps"] + (r["pending"] or []) + r["warnings"]:
            lines.append("- " + note)
        lines += ["", *_effects(r), "", *_profiles(r)]
    return "\n".join(lines) + "\n"
