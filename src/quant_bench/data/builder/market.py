"""Compatibility facade exporting A-share market rules from quant_bench.data.market.collector."""
from __future__ import annotations

from quant_bench.data.market.collector import (
    DELISTING_CONSOLIDATION_START,
    EXCHANGE_NO_LIMIT_EVENTS,
    EX_REFERENCE_OVERRIDES,
    a_share_limit_ratio as _a_share_limit_ratio,
    compute_no_price_limit_mask as _compute_no_price_limit_mask,
    compute_price_limits as _compute_price_limits,
    confirmed_full_day_halts,
)

__all__ = [
    "DELISTING_CONSOLIDATION_START",
    "EXCHANGE_NO_LIMIT_EVENTS",
    "EX_REFERENCE_OVERRIDES",
    "_a_share_limit_ratio",
    "_compute_no_price_limit_mask",
    "_compute_price_limits",
    "confirmed_full_day_halts",
]
