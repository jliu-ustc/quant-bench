"""Factor expression evaluation, Qlib PanelField, and Alpha158."""

"""Qlib field backed by the current evaluation panel."""
from qlib.data.base import Feature


class PanelField(Feature):
    def load(self, instrument, start_index, end_index, frame):
        # The evaluator supplies exactly one instrument and its stage-bounded calendar.
        return frame[self._name].iloc[start_index:end_index + 1].astype("float32")


import ast
from contextvars import ContextVar
import operator
import re

import numpy as np
import pandas as pd
from qlib.data import ops
from qlib.data.base import Expression

from quant_bench.contracts import CandidateError, MissingCapability
from quant_bench.data.session import FIELDS

# Set only by the trusted regrader for records bound to the original parser.


BINARY = {ast.Add: ops.Add, ast.Sub: ops.Sub, ast.Mult: ops.Mul, ast.Div: ops.Div}
SCALAR_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
POINTWISE = {"Log": ops.Log, "Abs": ops.Abs, "Sign": ops.Sign}
PAIRWISE = {"Greater": ops.Greater, "Less": ops.Less}
COMPARISONS = {ast.Gt: ops.Gt, ast.Lt: ops.Lt}
WINDOWED = {name: getattr(ops, name) for name in
            ("Mean", "Std", "Sum", "Min", "Max", "Rank", "Ref", "Delta", "Corr",
             "Slope", "Rsquare", "Resi", "IdxMax", "IdxMin")}


def operation(op, *args):
    expression = op(*args)
    # Each call owns its panel. Bypass Qlib's process-global expression cache,
    # whose keys assume a globally registered data provider.
    expression.load = expression._load_internal
    return expression


def literal_window(node):
    if not isinstance(node, ast.Constant) or type(node.value) is not int or not 1 <= node.value <= 252:
        raise CandidateError("window must be a positive literal in [1,252]")
    return node.value


def pair(op, left, right):
    a, b = parse(left), parse(right)
    if not isinstance(a, Expression) and not isinstance(b, Expression):
        raise CandidateError("expected series")
    return operation(op, a, b)


def parse(node):
    if isinstance(node, ast.Name) and node.id.startswith("field_") and node.id[6:] in (*FIELDS, "vwap"):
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
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS:
        return pair(COMPARISONS[type(node.ops[0])], node.left, node.comparators[0])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name, args = node.func.id, node.args
        if name in POINTWISE and len(args) == 1:
            operand = parse(args[0])
            if isinstance(operand, Expression):
                return operation(POINTWISE[name], operand)
            return {"Log": np.log, "Abs": np.abs, "Sign": np.sign}[name](operand)
        if name in PAIRWISE and len(args) == 2:
            return pair(PAIRWISE[name], *args)
        if name == "Quantile" and len(args) == 3:
            series, window, q = parse(args[0]), literal_window(args[1]), args[2]
            if not isinstance(series, Expression):
                raise CandidateError("expected series")
            if not isinstance(q, ast.Constant) or type(q.value) not in (int, float) or not 0 <= q.value <= 1:
                raise CandidateError("quantile must be a numeric literal in [0,1]")
            return operation(ops.Quantile, series, window, q.value)
        if name in WINDOWED and len(args) == (3 if name == "Corr" else 2):
            window = literal_window(args[-1])
            series = [parse(arg) for arg in args[:-1]]
            if not all(isinstance(arg, Expression) for arg in series):
                raise CandidateError("expected series")
            return operation(WINDOWED[name], *series, window)
    raise CandidateError("unknown field, operator or unsupported syntax")


def syntax_tree(source):
    if len(source) > 512 or "_" in source:
        raise CandidateError("invalid formula length or field")
    try:
        tree = ast.parse(re.sub(r"\$([a-z]+)", r"field_\1", source.strip()), mode="eval")
    except SyntaxError as exc:
        raise CandidateError("invalid formula syntax") from exc
    return tree.body


def vwap(bars, *, strict=True):
    """Convert raw daily VWAP once to the price basis used by the task."""
    traded = bars.volume.gt(0)
    required = traded & bars.get("in_universe", True)
    if "raw_vwap" in bars:
        # The snapshot resolved raw amount/volume and the sparse supplement before adjustment.
        values = bars.raw_vwap.where(traded)
    elif "amount" in bars:
        values = pd.to_numeric(bars.amount, errors="coerce") / bars.volume.where(traded)
    elif strict:
        raise MissingCapability("Alpha158 requires amount or raw VWAP")
    else:
        return pd.Series(np.nan, index=bars.index)
    valid = np.isfinite(values) & (values > 0)
    if strict and (required & ~valid).any():
        raise MissingCapability("Alpha158 requires a valid VWAP for every traded member-day")
    return values.where(valid) * bars.get("hfq_factor", 1.0)


def factor_bars(bars):
    """The same training columns for research agents and mechanical searches."""
    return bars[list(FIELDS)].assign(vwap=vwap(bars, strict=False))


def formula(source, panel):
    expr = parse(syntax_tree(source))
    if "$vwap" in source and "vwap" not in panel:
        panel = panel.assign(vwap=vwap(panel, strict=False))
    results = {}
    for symbol, bars in panel.groupby(level="symbol"):
        frame = bars.droplevel("symbol")
        values = expr.load(symbol, 0, len(frame)-1, frame) if isinstance(expr, Expression) else expr
        if not isinstance(values, pd.Series):
            raise CandidateError("factor must return an instrument panel")
        results[symbol] = values.astype("float32")
    return pd.DataFrame(results).replace([np.inf, -np.inf], np.nan)


"""Standard Qlib Alpha158 evaluated on the run's research-price AKTools panel."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import ops
from qlib.data.base import Expression
from qlib.utils import parse_field

# same module:  vwap


def _use_panel(node):
    if isinstance(node, PanelField):
        return
    for child in vars(node).values():
        if isinstance(child, Expression):
            _use_panel(child)
    # Qlib's global expression cache assumes one provider for all runs.
    node.load = node._load_internal


@lru_cache(maxsize=1)
def _expressions():
    formulas, names = Alpha158DL.get_feature_config()
    operators = SimpleNamespace(**{**vars(ops), "Feature": PanelField})
    expressions = {}
    # These expressions come exclusively from the pinned library, never from a submission.
    for name, source in zip(names, formulas, strict=True):
        node = eval(parse_field(source), {"__builtins__": {}, "Operators": operators})
        _use_panel(node)
        expressions[name] = node
    return expressions


def factors(panel, *, names=None, need_vwap=True):
    expressions = _expressions()
    if names is not None:
        expressions = {k: v for k, v in expressions.items() if k in names}
    frames = {}
    for symbol, rows in panel.groupby(level="symbol", sort=False):
        bars = rows.droplevel("symbol").copy()
        if need_vwap:
            bars["vwap"] = vwap(bars)
        values = {name: expr.load(symbol, 0, len(bars) - 1, bars)
                  for name, expr in expressions.items()}
        frames[symbol] = pd.DataFrame(values, index=bars.index)
    return pd.concat(frames, names=["symbol", "date"]).replace([np.inf, -np.inf], np.nan)

