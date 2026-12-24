"""Inspect explicit TileLang copy sites without importing or executing the module."""

import ast
import math
from dataclasses import dataclass


_SPACES = {"Tensor": "GM", "Buffer": "GM", "alloc_l1": "L1", "alloc_l0a": "L0A",
           "alloc_l0b": "L0B", "alloc_l0c": "L0C", "alloc_shared": "UB"}
_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int32": 4, "uint32": 4,
          "int16": 2, "uint16": 2, "int8": 1, "uint8": 1}


@dataclass(frozen=True)
class _Buffer:
    space: str
    shape: tuple | None
    dtype: str | None


def _arg(call, index, name):
    if index < len(call.args):
        return call.args[index]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _elements(shape):
    if shape and all(type(d) is int and 0 < d < 2**63 for d in shape):
        size = math.prod(shape)
        if size < 2**63:
            return size


def _logical_bytes(op, src, dst, transpose):
    if not src or not dst or src.dtype not in _BYTES or src.dtype != dst.dtype:
        return None
    left, right = _elements(src.shape), _elements(dst.shape)
    if not left or not right:
        return None
    if op == "copy":
        if transpose is not None and (not isinstance(transpose, ast.Constant) or type(transpose.value) is not bool):
            return None
        expected = src.shape
        if transpose and transpose.value:
            if len(expected) != 2:
                return None
            expected = expected[::-1]
        if expected == dst.shape:
            return left * _BYTES[src.dtype]
        return None
    # A dual copy splits exactly one axis of the full tile across two AIVs.
    # Count that tile once, excluding layout padding and physical DMA overhead.
    if (src.space == "UB") == (dst.space == "UB"):
        return None
    half, full = (src, dst) if src.space == "UB" else (dst, src)
    if len(half.shape) == len(full.shape):
        different = [(a, b) for a, b in zip(half.shape, full.shape) if a != b]
        if len(different) == 1 and different[0][0] * 2 == different[0][1]:
            return max(left, right) * _BYTES[full.dtype]


class _Routes(ast.NodeVisitor):
    def __init__(self):
        self.env = {}
        self.copies = []

    def _attr(self, node):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "T" and "T" not in self.env):
            return node.attr

    def _int(self, node):
        value = self._value(node)
        if type(value) is int and abs(value) < 2**63:
            return value

    def _region(self, shape, index):
        indices = index.elts if isinstance(index, ast.Tuple) else [index]
        if not shape or len(indices) > len(shape):
            return None
        result = []
        for dim, item in zip(shape, indices):
            if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id == "slice":
                if len(item.args) != 2:
                    return None
                item = ast.Slice(lower=item.args[0], upper=item.args[1])
            if not isinstance(item, ast.Slice):
                # Integer indexing removes a dimension. Unknown index modes
                # (ellipsis, masks, advanced indexing) do not imply a size.
                index_value = self._int(item)
                if index_value is None and not isinstance(item, ast.Name):
                    return None
                if index_value is not None and dim is not None and index_value >= dim:
                    return None
                continue
            if item.step is not None and self._int(item.step) != 1:
                return None
            start = 0 if item.lower is None else self._int(item.lower)
            stop = dim if item.upper is None else self._int(item.upper)
            if start is not None and stop is not None:
                if start < 0 or (dim is not None and stop > dim):
                    return None
                result.append(stop - start)
            elif (isinstance(item.lower, ast.Name) and isinstance(item.upper, ast.BinOp)
                  and isinstance(item.upper.op, ast.Add) and isinstance(item.upper.left, ast.Name)
                  and item.lower.id == item.upper.left.id):
                # A symbolic offset with a fixed extent, e.g. row:row + BM.
                result.append(self._int(item.upper.right))
                if result[-1] is not None and dim is not None and result[-1] > dim:
                    return None
            else:
                return None
        return tuple(result) + shape[len(indices):]

    def _buffer(self, node):
        value = self._value(node)
        return value if isinstance(value, _Buffer) else None

    def _value(self, node):
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Constant) and type(node.value) in (int, str):
            return node.value
        if isinstance(node, ast.Attribute):
            return self._attr(node)
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self._int(d) for d in node.elts)
        if isinstance(node, ast.BinOp):
            a, b = self._int(node.left), self._int(node.right)
            if a is not None and b is not None:
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.FloorDiv) and b:
                    return a // b
        if isinstance(node, ast.Subscript):
            base = self._buffer(node.value)
            if base:
                return _Buffer(base.space, self._region(base.shape, node.slice), base.dtype)
        if isinstance(node, ast.Call):
            fn = self._attr(node.func)
            if fn in _SPACES:
                if any(kw.arg == "scope" for kw in node.keywords):
                    return None
                shape = self._value(_arg(node, 0, "shape"))
                dtype = self._value(_arg(node, 1, "dtype"))
                return _Buffer(_SPACES[fn], shape if isinstance(shape, tuple) else None,
                               dtype if isinstance(dtype, str) else None)
            if fn == "reshape" and node.args:
                base = self._buffer(node.args[0])
                if base:
                    shape = self._value(_arg(node, 1, "shape"))
                    if not isinstance(shape, tuple) or _elements(shape) != _elements(base.shape):
                        shape = None
                    return _Buffer(base.space, shape, base.dtype)

    def visit_FunctionDef(self, node):
        outer = self.env
        self.env = outer.copy()
        # Never infer a macro argument's storage from a same-named outer variable.
        for arg in ast.iter_child_nodes(node.args):
            if isinstance(arg, ast.arg):
                self.env[arg.arg] = self._buffer(arg.annotation)
        for stmt in node.body:
            self.visit(stmt)
        self.env = outer
        self.env[node.name] = None

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.env[node.id] = None

    def visit_Import(self, node):
        for item in node.names:
            name = item.asname or item.name.split(".")[0]
            module = f"{node.module}.{item.name}" if isinstance(node, ast.ImportFrom) else item.name
            if name == "T" and module in ("tilelang.ascend.language", "tilelang.language"):
                self.env.pop(name, None)
            else:
                self.env[name] = None

    visit_ImportFrom = visit_Import

    def visit_Assign(self, node):
        self.visit(node.value)
        value = self._value(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.env[target.id] = value
            else:
                self.visit(target)

    def _merge(self, other):
        for name in other.keys() | self.env.keys():
            if name not in other or name not in self.env or other[name] != self.env[name]:
                self.env[name] = None

    def visit_If(self, node):
        self.visit(node.test)
        before = self.env.copy()
        for stmt in node.body:
            self.visit(stmt)
        taken, self.env = self.env, before
        for stmt in node.orelse:
            self.visit(stmt)
        self._merge(taken)

    def visit_For(self, node):
        before = self.env.copy()
        self.generic_visit(node)
        self._merge(before)  # A loop with no iterations leaves prior bindings in place.

    visit_While = visit_For

    def visit_Call(self, node):
        op = self._attr(node.func)
        if op in ("copy", "dual_copy"):
            a, b = _arg(node, 0, "src"), _arg(node, 1, "dst")
            src, dst = self._buffer(a), self._buffer(b)
            route = f"{src.space}->{dst.space}" if src and dst else "unknown"
            transpose = next((kw.value for kw in node.keywords if kw.arg == "transpose"), None)
            self.copies.append(dict(line=node.lineno, op=op, route=route,
                                    src=ast.unparse(a) if a else None, dst=ast.unparse(b) if b else None,
                                    src_space=src.space if src else "unknown", dst_space=dst.space if dst else "unknown",
                                    logical_bytes=_logical_bytes(op, src, dst, transpose)))
        self.generic_visit(node)


def inspect_routes(source: str) -> dict:
    """Count syntactic copy sites once, without expanding loops or calling macros.

    Unknown endpoints give an unknown route. A known route with an uncertain
    extent, conversion or partition still has a line number but no byte estimate.
    This is a source inventory, not proof of the generated hardware instructions.
    """
    audit = _Routes()
    audit.visit(ast.parse(source))
    counts = dict.fromkeys(("L0C->UB", "UB->L1", "L0C->GM", "UB->GM", "unknown"), 0)
    for site in audit.copies:
        route = site["route"]
        counts[route] = counts.get(route, 0) + 1
    return dict(counts=counts, copies=audit.copies)
