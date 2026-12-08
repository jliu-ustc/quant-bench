"""Standard Qlib Alpha158 evaluated on the run's research-price AKTools panel."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import ops
from qlib.data.base import Expression
from qlib.utils import parse_field

from quant_bench.contracts import MissingCapability
from .qlib_data import PanelField


def vwap(bars):
    # AKShare stock_zh_a_hist_sina declares amount in yuan and volume in shares.
    if "amount" not in bars:
        raise MissingCapability("Alpha158 requires amount in CNY from stock_zh_a_hist_sina")
    amount = pd.to_numeric(bars.amount, errors="coerce")
    traded = bars.volume.gt(0)
    values = amount / bars.volume.where(traded)
    if (traded & (~np.isfinite(values) | (values <= 0))).any():
        raise MissingCapability("Alpha158 requires a valid traded amount for each positive-volume bar")
    return values * bars.get("hfq_factor", 1.0)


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
