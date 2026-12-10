from .allocation import AllocationMonitor, RiskHistory, remaining, rules_digest, score_portfolio, score_trial, signal_version, strategy_process
from .backtest import OpenFills, match_open, score, share_caps
from .controls import allocate


from ...contracts import DataUnavailable
from ...data.session import Session


class FixedHoldingsSession(Session):
    """Read bars by stock code and mark every listed stock as a member on every date."""

    def _load_partition(self, period):
        if self.snapshot_store is None:
            raise DataUnavailable("fixed portfolio tasks require a frozen market snapshot")
        panel = super()._load_partition(period)
        return panel.assign(in_universe=True)
