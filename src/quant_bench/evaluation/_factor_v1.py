import ast
import operator
import re

import numpy as np
import pandas as pd
from qlib.data import ops
from qlib.data.base import Expression

from quant_bench.contracts import CandidateError
from quant_bench.data.policy import FIELDS
from .qlib_data import PanelField

BINARY = {ast.Add: ops.Add, ast.Sub: ops.Sub, ast.Mult: ops.Mul, ast.Div: ops.Div}
SCALAR_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
POINTWISE = {"Log": ops.Log, "Abs": ops.Abs, "Sign": ops.Sign}
WINDOWED = {name: getattr(ops, name) for name in
            ("Mean", "Std", "Sum", "Min", "Max", "Rank", "Ref", "Delta", "Corr")}


def operation(op, *args):
    expression = op(*args)
    # Each call owns its panel. Bypass Qlib's process-global expression cache,
    # whose keys assume a globally registered data provider.
    expression.load = expression._load_internal
    return expression


def parse(node):
    if isinstance(node, ast.Name) and node.id.startswith("field_") and node.id[6:] in FIELDS:
        return PanelField(node.id[6:])
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 1e12:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = parse(node.operand)
        if isinstance(node.op, ast.UAdd):
            return value
        return operation(ops.Mul, -1, value) if isinstance(value, Expression) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = parse(node.left), parse(node.right)
        if isinstance(left, Expression) or isinstance(right, Expression):
            return operation(BINARY[type(node.op)], left, right)
        try:
            return SCALAR_BINARY[type(node.op)](left, right)
        except ArithmeticError as exc:
            raise CandidateError("invalid formula arithmetic") from exc
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name, args = node.func.id, node.args
        if name in POINTWISE and len(args) == 1:
            operand = parse(args[0])
            if isinstance(operand, Expression):
                return operation(POINTWISE[name], operand)
            return {"Log": np.log, "Abs": np.abs, "Sign": np.sign}[name](operand)
        if name in WINDOWED and len(args) == (3 if name == "Corr" else 2):
            window = args[-1]
            if not isinstance(window, ast.Constant) or type(window.value) is not int or not 1 <= window.value <= 252:
                raise CandidateError("window must be a positive literal in [1,252]")
            series = [parse(arg) for arg in args[:-1]]
            if not all(isinstance(arg, Expression) for arg in series):
                raise CandidateError("expected series")
            return operation(WINDOWED[name], *series, window.value)
    raise CandidateError("unknown field, operator or unsupported syntax")


def syntax_tree(source):
    if len(source) > 512 or "_" in source:
        raise CandidateError("invalid formula length or field")
    try:
        tree = ast.parse(re.sub(r"\$([a-z]+)", r"field_\1", source.strip()), mode="eval")
    except SyntaxError as exc:
        raise CandidateError("invalid formula syntax") from exc
    return tree.body


def formula(source, panel):
    expr = parse(syntax_tree(source))
    results = {}
    for symbol, bars in panel.groupby(level="symbol"):
        frame = bars.droplevel("symbol")
        values = expr.load(symbol, 0, len(frame)-1, frame) if isinstance(expr, Expression) else expr
        if not isinstance(values, pd.Series):
            raise CandidateError("factor must return an instrument panel")
        results[symbol] = values.astype("float32")
    return pd.DataFrame(results).replace([np.inf, -np.inf], np.nan)
