"""Verify explicit mixed-kernel copy sites in generated PTO Python without loading it."""

import ast

from ..evaluator import require


_SECTIONS = {"mte_l0c_ub": "cube", "mte_ub_gm": "vector", "mte_ub_l1": "vector", "mte_gm_ub": "vector"}
_FLAGS = ("ascend_cross_core_set_flag", "ascend_cross_core_wait_flag")


def _attr(node, module):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == module:
        return node.attr


def _keywords(call):
    args = {kw.arg: kw.value for kw in call.keywords}
    require(None not in args and len(args) == len(call.keywords), f"PTO 第 {call.lineno} 行关键字参数不明确")
    return args


def _literal(node, value):
    return isinstance(node, ast.Constant) and type(node.value) is type(value) and node.value == value


class _Calls(ast.NodeVisitor):
    def __init__(self, via_gm):
        self.section = None
        self.sections = dict(_SECTIONS)
        if via_gm:
            self.sections["mte_gm_l1_frac"] = "cube"
        if via_gm == "cv":
            self.sections["mte_l0c_gm"] = "cube"
        self.counts = dict.fromkeys((*self.sections, "mte_l0c_gm", *_FLAGS), 0)

    def visit_FunctionDef(self, node):
        # Helpers have their own execution scopes. Their calls cannot establish
        # that the selected kernel contains a transfer or a synchronization site.
        pass

    visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef

    def visit_With(self, node):
        previous = self.section
        for item in node.items:
            call = item.context_expr
            if isinstance(call, ast.Call) and _attr(call.func, "tl") == "mixed_kernel_section":
                require(self.section is None and len(call.args) == 1 and not call.keywords
                        and any(_literal(call.args[0], s) for s in ("cube", "vector")),
                        f"PTO 第 {call.lineno} 行混合核分区不明确")
                self.section = call.args[0].value
            else:
                self.visit(call)
        for stmt in node.body:
            self.visit(stmt)
        self.section = previous

    def visit_Call(self, node):
        op = _attr(node.func, "pto")
        require(op != "mte_l0c_gm" or op in self.sections, f"PTO 第 {node.lineno} 行出现 mte_l0c_gm 中间写回")
        if op in self.sections:
            require(self.section == self.sections[op], f"PTO 第 {node.lineno} 行 {op} 分区不符")
            if op == "mte_l0c_ub":
                args = _keywords(node)
                split = args.get("split")
                require(isinstance(split, ast.Attribute) and split.attr == "M"
                        and _attr(split.value, "pto") == "SplitMode" and _literal(args.get("layout"), "nz2nd"),
                        f"PTO 第 {node.lineno} 行 mte_l0c_ub 需要 SplitMode.M 和 nz2nd")
            self.counts[op] += 1
        flag = _attr(node.func, "tl")
        if flag in _FLAGS:
            self.counts[flag] += 1
        self.generic_visit(node)


def _inspect(source, symbol, pre_relu, via_gm):
    require(isinstance(source, str) and isinstance(symbol, str) and symbol.isidentifier()
            and type(pre_relu) is bool, "PTO 产物、符号或前置 ReLU 参数无效")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"PTO 产物第 {exc.lineno} 行语法错误") from exc
    name = f"{symbol}_kernel"
    functions = [f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and f.name == name]
    require(len(functions) == 1 and isinstance(functions[0], ast.FunctionDef), f"PTO 需要唯一的 {name} 函数")
    kernel = functions[0]
    jit = [d for d in kernel.decorator_list if isinstance(d, ast.Call) and _attr(d.func, "pto") == "jit"]
    require(len(jit) == 1, f"{name} 需要唯一的 @pto.jit")
    args = _keywords(jit[0])
    for key, value in dict(name=name, target="a5", mode="explicit", insert_sync=True).items():
        require(_literal(args.get(key), value), f"{name} 的 @pto.jit 参数 {key} 不符")

    visitor = _Calls(via_gm)
    for stmt in kernel.body:
        visitor.visit(stmt)
    counts = visitor.counts
    cube_out = "mte_l0c_gm" if via_gm == "cv" else "mte_l0c_ub"
    for op in (cube_out, "mte_ub_gm", *_FLAGS):
        require(counts[op] > 0, f"{name} 缺少 {op}")
    if via_gm == "vc":
        require(counts["mte_ub_l1"] == 0, f"{name} V→GM→C 对照仍有 mte_ub_l1")
        for op in ("mte_gm_ub", "mte_gm_l1_frac"):
            require(counts[op] > 0, f"{name} V→GM→C 对照缺少 {op}")
        require(counts["mte_ub_gm"] >= 4, f"{name} V→GM→C 对照需至少 4 处 mte_ub_gm")
    elif pre_relu:
        for op in ("mte_gm_ub", "mte_ub_l1"):
            require(counts[op] > 0, f"{name} 前置 ReLU 缺少 {op}")
    else:
        require(counts["mte_ub_l1"] == 0, f"{name} 未启用前置 ReLU 却出现 mte_ub_l1")
    if via_gm == "cv":
        require(counts["mte_l0c_ub"] == 0, f"{name} C→GM→V 对照仍有 mte_l0c_ub")
        require(counts["mte_gm_ub"] > 0, f"{name} C→GM→V 对照缺少 mte_gm_ub")
    return counts


def verify_lowered(source: str, symbol: str, pre_relu: bool) -> dict:
    """Count lowered call sites, without inferring runtime frequency or flag pairing."""
    return _inspect(source, symbol, pre_relu, None)


def verify_control(source: str, symbol: str, pre_relu: bool, via_gm: str) -> dict:
    """Check the separate GM control with one direct transfer direction replaced."""
    require(via_gm in ("cv", "vc"), "GM 对照方向必须是 cv 或 vc")
    require(via_gm != "vc" or pre_relu is True, "V→GM→C 对照需要前置 ReLU")
    return _inspect(source, symbol, pre_relu, via_gm)
