"""Offline candidate models. Budgets constrain data buffers, not the complete kernel."""

from math import prod

from ..evaluator import SIZES, require, traffic


REDUCTIONS = {"sum", "mean", "amax", "softmax"}


def describe(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    ops = {n["op"] for n in nodes.values()} - {"input", "const"}
    tags, work = set(), []
    for node in nodes.values():
        op = node["op"]
        if op in {"const", "input"}:
            continue
        args = [nodes[k] for k in node["args"] if nodes[k]["op"] != "const"]
        count = prod(node["shape"])
        row = dict(node=node["id"], op=op, output_elements=count)
        if op == "matmul":
            tags.add("Contraction")
            row["multiply_accumulates"] = count * args[0]["shape"][-1]
        elif op == "transpose":
            tags.add("Transpose")
            row["axes"] = node["attrs"]["axes"]
        elif op in REDUCTIONS:
            tags.add("Reduction")
            row.update(axes=node["attrs"]["axes"], input_elements=prod(args[0]["shape"]))
        elif len(args) > 1 and any(a["shape"] != node["shape"] for a in args):
            tags.add("Broadcast")
            row["expanded"] = [a["id"] for a in args if a["shape"] != node["shape"]]
        work.append(row)
    if ops & {"exp", "softmax", "rsqrt", "div", "sinh", "sqrt"}:
        tags.add("NumericalStable")
    if "matmul" in ops:
        family = "matmul" if len(ops) == 1 else "mixed"
    elif "softmax" in ops or _stable_softmax(graph, nodes):
        family = "softmax"
    else:
        family = "reduction" if "Reduction" in tags else "elementwise"
    return dict(family=family, tags=sorted(tags), work=work, traffic=traffic(graph["tensors"]))


def _stable_softmax(graph, nodes):
    # Verify data dependencies, not a bag of op names.
    if len(graph["outputs"]) != 1:
        return False
    out = nodes[graph["outputs"][0]]
    if out["op"] != "div":
        return False
    exp, total = map(nodes.__getitem__, out["args"])
    if exp["op"] != "exp" or total["op"] != "sum" or total["args"] != [exp["id"]]:
        return False
    diff = nodes[exp["args"][0]]
    if diff["op"] != "sub":
        return False
    peak = nodes[diff["args"][1]]
    return (peak["op"] == "amax" and peak["args"] == diff["args"][:1]
            and peak["attrs"] == total["attrs"] and total["attrs"]["keepdim"])


def flow(graph, case, fuse):
    """One tile. Only the narrow, executable pointwise subset can eliminate UB edges."""
    nodes = [n for n in graph["nodes"] if n["op"] != "const"]
    ids = {n["id"] for n in nodes}
    inputs = [n["id"] for n in nodes if n["op"] == "input"]
    outputs = graph["outputs"]
    dag = []
    for n in nodes:
        deps = list(dict.fromkeys(k for k in n["args"] if k in ids))
        op = "CopyIn" if n["op"] == "input" else n["op"]
        dag.append(dict(id=n["id"], op=op, inputs=deps, outputs=[n["id"]]))
    dag += [dict(id="store_" + k, op="CopyOut", inputs=[k], outputs=[]) for k in outputs]
    steps = [dict(id=s["id"], op=s["op"], reads=s["inputs"], writes=s["outputs"]) for s in dag]
    if fuse:
        vf = dict(id="vf", op="VF", reads=inputs, writes=outputs)
        steps = [s for s in steps if s["op"] == "CopyIn"] + [vf] + [
            s for s in steps if s["op"] == "CopyOut"]
    # Reserve I/O buffers, including persistent broadcast inputs, across a tile.
    return dict(case=case, dag=dict(steps=dag, pinned=[], exclusive_branches=[]),
                alloc=dict(steps=steps, pinned=inputs + outputs, inputs=inputs,
                           outputs=outputs, exclusive_branches=[]))


def _parts(units, cores):
    blocks = min(cores, units)
    base, extra = divmod(units, blocks)
    return dict(blocks=blocks, units_per_block=base, extra_blocks=extra,
                heaviest=base + bool(extra))


def _fits_emit(graph):
    nodes, outputs = graph["nodes"], graph["outputs"]
    return (len(outputs) == 1 and all(n["dtype"] == "fp32" and n["op"] in {"input", "mul", "add", "square"}
                                    and n["shape"] == nodes[0]["shape"] for n in nodes)
            and prod(nodes[0]["shape"]) % 64 == 0
            and prod(nodes[0]["shape"]) < 2**30
            and sum(n["op"] == "input" for n in nodes) <= 4
            and sum(n["op"] != "input" for n in nodes) <= 8)


def _domain(graph, desc):
    """Return a work unit and its tensor footprint, or a reason to avoid unsafe splitting."""
    tensors = [n for n in graph["nodes"] if n["op"] != "const"]
    if any(n["op"] == "transpose" for n in tensors):
        return dict(reason="转置会改变行列映射，即使方阵形状不变也需单独规划布局和分块。")
    ids = {n["id"]: n for n in tensors}
    if desc["family"] == "elementwise" and "Broadcast" not in desc["tags"]:
        if any(n["shape"] != tensors[0]["shape"] for n in tensors):
            return dict(reason="多个输出的迭代域不相同，需要分别切分或证明映射一致。")
        count = prod(tensors[0]["shape"])
        return dict(unit="group64", units=(count + 63) // 64, valid_elements=count,
                    tail_elements=count % 64, width=64, fixed=[],
                    per_unit={n["id"]: 64 for n in tensors})
    if desc["family"] in ("matmul", "mixed"):
        return dict(reason="需补充 Cube 可用核数、片上各级预算和布局约束，不能套用向量行切分。")
    full = max((n["shape"] for n in tensors), key=lambda s: (prod(s), len(s)))
    if len(full) != 2:
        return dict(reason="当前行切分仅覆盖二维主张量，先证明高维合轴不改变广播与归约。")
    rows, cols = full
    if any(ids[k]["shape"] not in (full, [rows], [rows, 1]) for k in graph["outputs"]):
        return dict(reason="存在不随主行切分的独立输出，需要明确写回归属。")
    per_unit, fixed, row_values = {}, [], set()
    for n in tensors:
        name, shape = n["id"], n["shape"]
        if n["op"] in REDUCTIONS:
            src = ids[n["args"][0]]
            if src["shape"] != full or n["attrs"]["axes"] != [1]:
                return dict(reason="存在跨行归约或多轴归约，先规划部分结果合并和同步。")
            if n["op"] != "softmax" and not n["attrs"]["keepdim"]:
                row_values.add(name)
        if any(k in row_values for k in n["args"]):
            if shape != [rows]:
                return dict(reason="挤压后的归约结果再次广播到二维，需先核对跨行依赖。")
            row_values.add(name)
        if name in row_values:
            per_unit[name] = 1
        elif shape == full:
            per_unit[name] = cols
        elif shape == [rows, 1]:
            per_unit[name] = 1
        elif n["op"] == "input" and shape in ([cols], [1, cols], [1], [], [1, 1]):
            fixed.append(name)
            per_unit[name] = prod(shape)
        else:
            return dict(reason=f"节点 {name} 的广播或输出需要单独的行映射，暂不确定切分。")
    if any(n["shape"] == [rows] and n["id"] not in row_values for n in tensors) and row_values:
        return dict(reason="一维参数可能与去维归约按行配对，需补充分核映射。")
    return dict(unit="row", units=rows, width=cols, fixed=fixed, per_unit=per_unit)


def design(graph, desc, target, identity, auditor=None):
    """Estimate layouts using explicit, user-supplied data-buffer budgets."""
    cores = target.get("aiv")
    budget = target.get("ub_budget_bytes")
    for key, value in (("aiv", cores), ("ub_budget_bytes", budget)):
        require(value is None or type(value) is int and 0 < value <= 2**31, f"{key} 需要正整数")
    domain = _domain(graph, desc)
    result = dict(domain=domain, candidates=[], codegen_supported=False, status="NEEDS_DESIGN")
    if "reason" in domain:
        return result
    if not cores or not budget:
        result["status"] = "NEEDS_BUDGET"
        return result
    blocks = _parts(domain["units"], cores)
    fuse = _fits_emit(graph)
    request = flow(graph, identity, fuse)
    result.update(partition=blocks, buffer_request=request, fused_pointwise=fuse)
    inputs, outputs = request["alloc"]["inputs"], request["alloc"]["outputs"]
    live = {k for step in request["alloc"]["steps"] for k in step["writes"]}
    nodes = {n["id"]: n for n in graph["nodes"] if n["id"] in live}
    if auditor:
        proof = auditor(request)
        result["evidence"] = proof
        proof_result = proof["result"]
        if proof_result["status"] != "passed":
            result["status"] = "REVIEW_ALLOCATION"
            return result
        mapping = proof_result["allocation"]["tensor_to_slot"]
        require(set(mapping) == live, "槽位映射缺少物化节点")
    else:
        mapping = {k: k for k in live}
    # Only the first buffer set may reuse materialized intermediate slots.
    # A second queue set uses independent allocations for all non-resident I/O.
    def costs(size, copies, resident):
        slots, extra = {}, {}
        for k, n in nodes.items():
            count = domain["per_unit"][k] * (1 if k in domain["fixed"] else size)
            aligned = (count * SIZES[n["dtype"]] + 31) // 32 * 32
            slot = str(mapping[k])
            slots[slot] = max(slots.get(slot, 0), aligned)
            if copies == 2 and k in inputs + outputs and not (resident and k in domain["fixed"]):
                extra[k] = aligned
        return dict(slot_bytes=slots, second_queue_bytes=extra,
                    total_bytes=sum(slots.values()) + sum(extra.values()))

    for copies in (1, 2):
        for resident in ([False, True] if domain["fixed"] else [False]):
            lo, hi = 0, min(1023, blocks["heaviest"]) if fuse else blocks["heaviest"]
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if costs(mid, copies, resident)["total_bytes"] <= budget:
                    lo = mid
                else:
                    hi = mid - 1
            if lo:
                result["candidates"].append(dict(buffers=copies, reuse=resident, capacity=lo))
    if not result["candidates"]:
        result.update(status="REPLAN_SPLIT", one_unit=costs(1, 1, False))
        return result
    # Freeze one common tile for the first comparisons. Larger capacities remain available later.
    tile = min(c["capacity"] for c in result["candidates"])
    base, extra = blocks["units_per_block"], blocks["extra_blocks"]
    launches = ((base + tile - 1) // tile * (blocks["blocks"] - extra)
                + (base + tile) // tile * extra)
    fixed = sum(prod(nodes[k]["shape"]) * SIZES[nodes[k]["dtype"]] for k in domain["fixed"])
    for i, c in enumerate(result["candidates"]):
        reads = blocks["blocks"] if c["reuse"] else launches
        c.update(id=f"v{i}", tile_units=tile, tiles=launches,
                 plan_read_bytes=desc["traffic"]["read"] + (reads - 1) * fixed,
                 plan_write_bytes=desc["traffic"]["write"],
                 **costs(tile, c["buffers"], c["reuse"]))
    result.update(status="PROVISIONAL", codegen_supported=fuse)
    return result
