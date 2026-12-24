"""Statically lower a small Python tensor expression language into a typed DAG."""

import ast
import math
from itertools import zip_longest


_DTYPES = {"fp16", "bf16", "fp32"}
_LIBS = {"torch": "torch", "np": "numpy", "numpy": "numpy"}
_BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.MatMult: "matmul"}
_UNARY = {"exp", "sinh", "sqrt", "rsqrt", "square", "neg", "relu"}
_REDUCE = {"sum", "mean", "amax"}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(expr):
    sign = 1
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(expr.op, ast.USub) else 1
        expr = expr.operand
    _check(isinstance(expr, ast.Constant) and type(expr.value) in (int, float)
           and abs(expr.value) <= 2**63 and math.isfinite(expr.value), "需要有限的数值字面量")
    return sign * expr.value


def _broadcast(a, b):
    dims = []
    for x, y in zip_longest(reversed(a), reversed(b), fillvalue=1):
        _check(x == y or 1 in (x, y), f"无法广播 {a} 和 {b}")
        dims.append(max(x, y))
    return dims[::-1]


class _Graph:
    def __init__(self, args, inputs):
        self.nodes = {}
        self.env = {}
        self.dialect = None
        names = [a.arg for a in args.args]
        _check(not (args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs)
               and len(names) == len(set(names)) and not set(names).intersection(_LIBS),
               "参数必须唯一，不能使用可变参数或遮蔽模块名")
        required = len(names) - len(args.defaults)
        _check(inputs and set(inputs) == set(names[:required]), "张量签名与 Golden 的必需参数不匹配")
        for name in names[:required]:
            spec = inputs[name]
            _check(isinstance(spec, dict), f"{name} 缺少张量描述")
            shape, dtype = spec.get("shape"), spec.get("dtype")
            _check(isinstance(shape, list) and len(shape) <= 64
                   and all(type(d) is int and 0 < d < 2**63 for d in shape)
                   and math.prod(shape) < 2**63, f"{name} 需要静态正整数维度")
            _check(isinstance(dtype, str) and dtype in _DTYPES, f"{name} 需要 fp16、bf16 或 fp32")
            self.env[name] = self.emit("input", [], shape, dtype, name=name)
        for name, expr in zip(names[required:], args.defaults):
            self.env[name] = self.constant(expr)

    def library(self, name):
        _check(self.dialect in (None, name), "不能混用 NumPy 和 PyTorch 的张量语义")
        self.dialect = name

    def emit(self, op, args, shape, dtype, **attrs):
        key = f"n{len(self.nodes)}"
        _check(math.prod(shape) < 2**63, "推导形状的元素数过大")
        node = dict(id=key, op=op, args=[a["id"] for a in args],
                    shape=list(shape), dtype=dtype, attrs=attrs)
        self.nodes[key] = node
        return node

    def constant(self, expr):
        return self.emit("const", [], [], "scalar", value=_number(expr))

    def binary(self, op, a, b):
        x, y = a["shape"], b["shape"]
        dtypes = {a["dtype"], b["dtype"]} - {"scalar"}
        _check(dtypes, "二元运算需要张量输入")
        if op == "matmul":
            _check(len(x) >= 2 and len(y) >= 2 and x[-1] == y[-2] and len(dtypes) == 1,
                   "matmul 需要同类型矩阵且收缩维度相等")
            shape = _broadcast(x[:-2], y[:-2]) + [x[-2], y[-1]]
        else:
            shape = _broadcast(x, y)
        _check(len(dtypes) == 1 or (x and y), "零维张量混合精度提升规则不明确")
        dtype = next(iter(dtypes)) if len(dtypes) == 1 else "fp32"
        return self.emit(op, [a, b], shape, dtype)

    def reduce(self, op, src, args, kwargs):
        rank = len(src["shape"])
        softmax = op == "softmax"
        if softmax or ("dim" in kwargs or "keepdim" in kwargs):
            self.library("torch")
        if "axis" in kwargs or "keepdims" in kwargs:
            self.library("numpy")
        if not softmax and len(args) == 2 and "keepdim" not in kwargs:
            self.library("torch")
            kwargs["keepdim"] = args.pop()
        axis_key, keep_key = ("axis", "keepdims") if self.dialect == "numpy" else ("dim", "keepdim")
        _check(rank and len(args) <= 1 and not (args and axis_key in kwargs),
               "归约轴有歧义，仅支持一个位置轴参数")
        axis = args[0] if args else kwargs.pop(axis_key, None)
        if axis is None or (isinstance(axis, ast.Constant) and axis.value is None):
            _check(not softmax, "softmax 必须明确指定 dim")
            axes = list(range(rank))
        else:
            multi = isinstance(axis, (ast.List, ast.Tuple))
            _check(not (softmax and multi), "softmax 只能指定一个整数轴")
            if isinstance(axis, ast.List):
                self.library("torch")
            dims = [_number(d) for d in (axis.elts if multi else [axis])]
            _check(dims and all(type(d) is int and -rank <= d < rank for d in dims),
                   "归约轴越界或不是静态整数")
            axes = [d % rank for d in dims]
            _check(len(axes) == len(set(axes)), "归约轴重复")
        if softmax:
            _check(not kwargs, "softmax 不支持额外参数")
            return self.emit(op, [src], src["shape"], src["dtype"], axes=axes)
        keep = kwargs.pop(keep_key, ast.Constant(value=False))
        _check(not kwargs and isinstance(keep, ast.Constant) and type(keep.value) is bool,
               "归约只支持明确的轴和布尔 keepdim/keepdims")
        shape = [1 if i in axes else d for i, d in enumerate(src["shape"]) if keep.value or i not in axes]
        return self.emit(op, [src], shape, src["dtype"], axes=axes, keepdim=keep.value)

    def call(self, expr):
        fn = expr.func
        _check(isinstance(fn, ast.Attribute), "仅支持明确的张量方法和 torch / np 调用")
        name = fn.attr
        args = list(expr.args)
        kwargs = {item.arg: item.value for item in expr.keywords}
        _check(None not in kwargs and len(kwargs) == len(expr.keywords), "关键字参数重复或含展开")
        method = not (isinstance(fn.value, ast.Name) and fn.value.id in _LIBS)
        if method:
            if name not in {"sum", "mean", "max"}:
                self.library("torch")
            src = self.expr(fn.value)
        else:
            self.library(_LIBS[fn.value.id])
            _check(args, "函数缺少输入张量")
            src = self.expr(args.pop(0))
        _check(src["dtype"] != "scalar", "函数首个输入需要张量")
        if name == "max":
            _check(self.dialect == "numpy",
                   "max 可能返回索引，请显式使用 amax 或 np.max")
            self.library("numpy")
            name = "amax"
        if name in _REDUCE or name == "softmax":
            return self.reduce(name, src, args, kwargs)
        _check(not kwargs, f"{name} 不支持关键字参数")
        if name == "float" and method and not args:
            return src if src["dtype"] == "fp32" else self.emit("cast", [src], src["shape"], "fp32")
        if name == "transpose" and method:
            dims = tuple(_number(arg) for arg in args)
            _check(len(src["shape"]) == 2 and all(type(d) is int for d in dims)
                   and dims in ((0, 1), (-2, -1)), "仅支持二维张量的 transpose(0, 1) 或 transpose(-2, -1)")
            return self.emit(name, [src], src["shape"][::-1], src["dtype"], axes=[0, 1])
        if name == "pow" and len(args) == 1 and _number(args[0]) == 2:
            self.library("torch")
            name, args = "square", []
        if name in _UNARY and not args:
            if name in {"rsqrt", "neg", "relu"}:
                self.library("torch")
            return self.emit(name, [src], src["shape"], src["dtype"])
        if self.dialect == "numpy":
            name = {"subtract": "sub", "multiply": "mul", "divide": "div",
                    "add": "add", "matmul": "matmul"}.get(name)
        if name in _BINARY.values() and len(args) == 1:
            return self.binary(name, src, self.expr(args[0]))
        raise ValueError(f"未支持的调用或签名 {fn.attr}，第 {expr.lineno} 行")

    def expr(self, expr):
        if isinstance(expr, ast.Name):
            _check(expr.id in self.env, f"无法解析名称 {expr.id}")
            return self.env[expr.id]
        if isinstance(expr, ast.Call):
            return self.call(expr)
        if isinstance(expr, ast.BinOp):
            a = self.expr(expr.left)
            if isinstance(expr.op, ast.Pow) and _number(expr.right) == 2 and a["dtype"] != "scalar":
                return self.emit("square", [a], a["shape"], a["dtype"])
            _check(type(expr.op) in _BINARY, "不支持该二元运算")
            return self.binary(_BINARY[type(expr.op)], a, self.expr(expr.right))
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub) and not isinstance(expr.operand, ast.Constant):
            a = self.expr(expr.operand)
            _check(a["dtype"] != "scalar", "仅支持直接的负数字面量")
            return self.emit("neg", [a], a["shape"], a["dtype"])
        if isinstance(expr, (ast.Constant, ast.UnaryOp)):
            return self.constant(expr)
        raise ValueError(f"未支持的表达式 {type(expr).__name__}，第 {expr.lineno} 行")

    def storage(self, node):
        # Transpose creates a view, so different graph nodes can still alias.
        while node["op"] == "transpose":
            node = self.nodes[node["args"][0]]
        return node["id"]

    def finish(self, body):
        _check(isinstance(body[-1], ast.Return), "函数必须以 return 结束")
        for i, stmt in enumerate(body[:-1]):
            if i == 0 and _docstring(stmt):
                continue
            _check(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                   and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id not in _LIBS,
                   f"仅支持单变量赋值，第 {stmt.lineno} 行")
            self.env[stmt.targets[0].id] = self.expr(stmt.value)
        ret = body[-1].value
        _check(ret is not None, "不能返回空值")
        outputs = [self.expr(expr) for expr in (ret.elts if isinstance(ret, ast.Tuple) else [ret])]
        _check(outputs and all(n["op"] not in {"const", "input"} for n in outputs)
               and len({self.storage(n) for n in outputs}) == len(outputs), "需要互不别名的计算结果")
        live = {n["id"] for n in outputs}
        for key, node in reversed(self.nodes.items()):
            if key in live:
                live.update(node["args"])
        nodes = [node for key, node in self.nodes.items() if key in live]
        if self.dialect == "numpy":
            _check(all(n["dtype"] != "bf16" for n in nodes), "NumPy 模式不能确定 bf16 语义")
        tensors = [dict(name=n["attrs"]["name"], io="read", shape=n["shape"], dtype=n["dtype"])
                   for n in nodes if n["op"] == "input"]
        tensors.extend(dict(name=f"out{i}", io="write", shape=n["shape"], dtype=n["dtype"])
                       for i, n in enumerate(outputs))
        _check(len({t["name"] for t in tensors}) == len(tensors), "输入名与输出名冲突")
        return dict(nodes=nodes, outputs=[n["id"] for n in outputs], tensors=tensors)


def _docstring(stmt):
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def analyze(source: str, inputs: dict[str, dict], function="golden") -> dict:
    """Read one straight-line function. Never import its modules or run its code."""
    _check(isinstance(source, str) and len(source) <= 65536 and isinstance(inputs, dict),
           "需要至多 65536 字符的源码和张量签名字典")
    try:
        module = ast.parse(source)
        _check(sum(1 for _ in ast.walk(module)) <= 2048, "Golden 语法树过大")
        _check(module.body and isinstance(module.body[-1], ast.FunctionDef), "仅支持单个 Golden 函数")
        fn = module.body[-1]
        _check(fn.name == function and fn.name not in _LIBS and not fn.decorator_list
               and not getattr(fn, "type_params", []), "函数名不符或含装饰器、类型参数")
        for hint in [fn.returns, *(arg.annotation for arg in fn.args.args)]:
            _check(hint is None or isinstance(hint, ast.Name)
                   or (isinstance(hint, ast.Attribute) and isinstance(hint.value, ast.Name)
                       and hint.value.id in _LIBS), "仅支持简单类型注解")
        graph = _Graph(fn.args, inputs)
        imported = set()
        for i, stmt in enumerate(module.body[:-1]):
            if i == 0 and _docstring(stmt):
                continue
            _check(isinstance(stmt, ast.Import) and all(_LIBS.get(a.asname or a.name) == a.name
                   for a in stmt.names), "模块顶层只支持 import torch 或 import numpy as np")
            imported.update(a.name for a in stmt.names)
        if len(imported) == 1:
            graph.library(imported.pop())
        return graph.finish(fn.body)
    except (SyntaxError, RecursionError, OverflowError, UnicodeError) as exc:
        raise ValueError("Golden 语法无效或嵌套过深") from exc
