"""Single-source BaoStock market data collection package."""
from .collector import (
    BAOSTOCK_WORKERS,
    DEFAULT_END,
    DEFAULT_START,
    DEFAULT_UNIVERSE,
    DELISTING_CONSOLIDATION_START,
    EXCHANGE_NO_LIMIT_EVENTS,
    EX_REFERENCE_OVERRIDES,
    a_share_limit_ratio,
    collapse_suspension_intervals,
    collect_snapshot,
    compute_no_price_limit_mask,
    compute_price_limits,
    confirmed_full_day_halts,
)

__all__ = [
    "BAOSTOCK_WORKERS",
    "DEFAULT_END",
    "DEFAULT_START",
    "DEFAULT_UNIVERSE",
    "DELISTING_CONSOLIDATION_START",
    "EXCHANGE_NO_LIMIT_EVENTS",
    "EX_REFERENCE_OVERRIDES",
    "a_share_limit_ratio",
    "collapse_suspension_intervals",
    "collect_snapshot",
    "compute_no_price_limit_mask",
    "compute_price_limits",
    "confirmed_full_day_halts",
]
