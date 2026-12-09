from datetime import datetime
from typing import Literal, get_args
from zoneinfo import ZoneInfo

BarField = Literal["open", "high", "low", "close", "volume"]
FIELDS = get_args(BarField)
BARS = "stock_zh_a_hist_sina"
TENCENT_BARS = "stock_zh_a_hist_tx"
BAOSTOCK_HFQ = "baostock_hfq"
HFQ_SOURCE_OVERRIDES = {"sh689009": BAOSTOCK_HFQ}
CALENDAR = "calendar_trade_date_hist_sina"
SHANGHAI = ZoneInfo("Asia/Shanghai")


def research_visible(available_at, cutoff):
    try:
        stamp = datetime.fromisoformat(available_at)
    except (TypeError, ValueError):
        return False
    return stamp.tzinfo is not None and stamp <= cutoff


import math
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from quant_bench.contracts import DataConflict, DataUnavailable, MissingCapability
from quant_bench.report import fingerprint
from quant_bench.report import safe_error


def member_rows(panel):
    """Rows observable by submitted code, using decision-day eligibility."""
    return panel.loc[panel["in_universe"]] if "in_universe" in panel else panel


class PartitionUnavailable(DataUnavailable):
    def __init__(self, period, cause):
        super().__init__(str(cause))
        self.period = period


def _align_hfq_prices(symbol, raw, adjusted, factors, portfolio):
    if not raw.index.equals(adjusted.index):
        raise DataConflict(f"{symbol}: raw and hfq trading dates differ")
    if portfolio:
        absent = adjusted[list(FIELDS)].isna().all(axis=1)
        if not absent.equals(raw[list(FIELDS)].isna().all(axis=1)):
            raise DataConflict(f"{symbol}: raw and hfq missing sessions differ")
        checked = adjusted.loc[~absent]
    else:
        checked = adjusted
    required = ["high", "low", "close", "volume"] if portfolio else list(FIELDS)
    if checked[required].isna().any().any() or (checked.low <= 0).any():
        raise DataConflict(f"{symbol}: incomplete or invalid upstream hfq quotes")
    factor = factors.reindex(factors.index.union(raw.index)).sort_index().ffill().reindex(raw.index)
    if portfolio:
        factor = factor.where(~raw[list(FIELDS)].isna().all(axis=1))
    if factor.loc[checked.index].isna().any() or (factor.loc[checked.index] <= 0).any():
        raise MissingCapability(f"{symbol}: missing historical hfq factor or price")
    diff = (raw.loc[checked.index, "close"] * factor.loc[checked.index] - checked.close).abs()
    if (diff > 0.00500001).any():
        day = diff.idxmax()
        raise DataConflict(
            f"{symbol} {day.date()}: raw close {raw.close[day]} x {factor[day]} differs from hfq {adjusted.close[day]}"
        )
    return adjusted.assign(hfq_factor=factor, volume=raw.volume)


class Session:
    def __init__(self, task, skill, event, *, snapshot_store=None):
        self.task = task
        self.skill = skill
        self.event = event
        self.snapshot_store = snapshot_store
        self.partitions = {}
        self.memberships = {}
        if task.dynamic_universe and snapshot_store is None:
            raise DataUnavailable("dynamic index tasks require a frozen market snapshot")
        self.adjustment_factors = {}
        self.feature_panels = {}
        self.days = None
        self.observed = {}

    def fetch(self, name, params):
        try:
            rows = self.skill.fetch(name, params)
        except Exception as exc:
            self.event("source_error", interface=name, params=params, reason=safe_error(exc),
                       error_type=type(exc).__name__)
            raise
        self.event("source", interface=name, params=params, rows=len(rows), sha256=fingerprint(rows))
        if name == BARS:
            for row in rows:
                key = (params["symbol"], params.get("adjust", ""), str(row["date"])[:10])
                digest = fingerprint(row)
                if self.observed.setdefault(key, digest) != digest:
                    raise DataConflict(f"online response changed for {key}")
        return rows

    def confirmed_open_halt(self, symbol, date, source_row_missing):
        if self.snapshot_store is None:
            raise DataUnavailable(f"{symbol} {date.date()}: suspension lookup requires a frozen snapshot")
        confirmed = self.snapshot_store.confirmed_open_halt(symbol, date, market=self.task.market)
        self.event("suspension_check", symbol=symbol, date=str(date.date()), confirmed=confirmed,
                   source_row_missing=source_row_missing)
        return confirmed

    def membership(self, stage):
        """Only resolve members known through this stage. Never send the future union to an agent."""
        if stage not in self.memberships:
            if self.days is None:
                self.days = self.snapshot_store.calendar(self.task.market)
            lo, hi = self.task.train[0], getattr(self.task, stage)[1]
            dates = self.days[(self.days >= str(lo)) & (self.days <= str(hi))]
            if dates.empty:
                raise DataUnavailable("no trading sessions for the requested universe")
            self.memberships[stage] = self.snapshot_store.membership_panel(
                self.task.universe, dates, market=self.task.market)
            if self.task.prediction_level == "hard":
                from ..evaluation.prediction import task_cohort
                frame = self.memberships[stage]
                allowed = {"train", stage}
                self.memberships[stage] = frame.loc[:, [s for s in frame if task_cohort(self.task, s) in allowed]]
        return self.memberships[stage]

    def partition(self, period, *, include_gap=False):
        """Return the named period, optionally including sessions since the previous period."""
        if period not in self.partitions:
            try:
                self.partitions[period] = self._load_partition(period)
            except (DataConflict, MissingCapability):
                raise
            except DataUnavailable as exc:
                raise PartitionUnavailable(period, exc) from exc
        panel = self.partitions[period]
        if period == "train":
            return panel
        if include_gap:
            if not self.task.dynamic_universe:
                return panel
            previous = self.task.periods[self.task.periods.index(period) - 1]
            return panel.loc[panel.index.get_level_values("date") > pd.Timestamp(getattr(self.task, previous)[1])]
        start, _ = getattr(self.task, period)
        return panel.loc[panel.index.get_level_values("date") >= pd.Timestamp(start)]

    def history(self, stage):
        """Continuous market history from training start through this stage's end."""
        if self.task.dynamic_universe:
            # Each stage has its own symbol union. Load continuous pre-entry prices for rolling
            # features, and post-exit prices for pending liquidations, without exposing either.
            if stage not in self.partitions:
                self.partition(stage)
            return self.partitions[stage]
        periods = self.task.periods[:self.task.periods.index(stage) + 1]
        return pd.concat([self.partition(p, include_gap=True) for p in periods]).sort_index()

    def _load_partition(self, period):
        start, end = getattr(self.task, period)
        minimum = 2 if self.task.version == 1 and self.task.portfolio is not None else 3
        if self.snapshot_store is not None:
            if self.days is None:
                self.days = self.snapshot_store.calendar(self.task.market)
                self.event("source", interface="local_snapshot_calendar", params={"market": self.task.market},
                           rows=len(self.days), sha256=self.snapshot_store.snapshot_sha256)
            dates = self.days[(self.days >= str(start)) & (self.days <= str(end))]
            if len(dates) < minimum:
                raise DataUnavailable("calendar missing or evaluation period too short")
            if period != "train" and not self.task.dynamic_universe:
                previous = self.task.periods[self.task.periods.index(period) - 1]
                previous_end = getattr(self.task, previous)[1]
                dates = self.days[(self.days > str(previous_end)) & (self.days <= str(end))]
            members = self.membership(period) if self.task.dynamic_universe else None
            symbols = self.task.universe
            if members is not None:
                dates, symbols = members.index, members.columns.tolist()
            research_panel, execution_panel = self.snapshot_store.load_market_panels(
                symbols,
                dates,
                research_price=self.task.research_price,
                portfolio=(self.task.portfolio is not None),
                market=self.task.market,
            )
            if members is not None:
                research_panel["in_universe"] = members.T.stack().reindex(research_panel.index)
            if execution_panel is not None:
                research_panel = research_panel.join(execution_panel)
            self.event(
                "source",
                interface="local_snapshot_partition",
                params={
                    "period": period,
                    "start": str(dates[0].date()),
                    "end": str(dates[-1].date()),
                    "research_price": self.task.research_price,
                    "symbols": len(symbols),
                },
                rows=len(research_panel),
                sha256=self.snapshot_store.snapshot_sha256,
            )
            return research_panel

        if self.days is None:
            self.days = pd.DatetimeIndex(pd.to_datetime([
                r["trade_date"] for r in self.fetch(CALENDAR, {})])).normalize().sort_values()
            if self.days.has_duplicates:
                raise DataConflict("duplicate trading sessions")
        dates = self.days[(self.days >= str(start)) & (self.days <= str(end))]
        if len(dates) < minimum:
            raise DataUnavailable("calendar missing or evaluation period too short")
        if period != "train":
            previous = self.task.periods[self.task.periods.index(period) - 1]
            previous_end = getattr(self.task, previous)[1]
            dates = self.days[(self.days > str(previous_end)) & (self.days <= str(end))]
        workers = min(len(self.task.universe), getattr(self.skill, "concurrency", 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if self.task.portfolio is not None:
                load = self._portfolio_panel
            elif self.task.research_price == "hfq":
                load = self._adjusted_panel
            else:
                load = self._unadjusted_panel
            frames = list(pool.map(lambda symbol: load(symbol, dates), self.task.universe))
        return pd.concat(frames, keys=self.task.universe, names=["symbol", "date"])

    def _factors(self, symbol):
        if symbol not in self.adjustment_factors:
            factors = pd.DataFrame(self.fetch(BARS, {"symbol": symbol, "adjust": "hfq-factor"}))
            if factors.empty or not {"date", "hfq_factor"}.issubset(factors):
                raise DataUnavailable(f"{symbol}: missing hfq-factor series")
            factors.index = pd.to_datetime(factors.date).dt.normalize()
            series = pd.to_numeric(factors.hfq_factor).sort_index()
            if series.index.has_duplicates:
                raise DataConflict(f"{symbol}: duplicate hfq factor date")
            self.adjustment_factors[symbol] = series
        return self.adjustment_factors[symbol]

    def _portfolio_panel(self, symbol, dates):
        raw = self._bars(symbol, dates, "")
        adjusted = self._bars(symbol, dates, "hfq")
        panel = _align_hfq_prices(symbol, raw, adjusted, self._factors(symbol), True)
        panel = panel.loc[:, [*FIELDS, "hfq_factor", *(["amount"] if "amount" in panel else [])]].copy()
        panel["raw_open"] = raw.open
        for col in ("limit_up", "limit_down", "no_price_limit", "suspended"):
            if col in raw:
                panel[col] = raw[col]
        panel = panel.reindex(dates)
        panel["source_row_missing"] = ~dates.isin(raw.index)
        return panel

    def _unadjusted_panel(self, symbol, dates):
        return self._bars(symbol, dates, "").reindex(dates)

    def _adjusted_panel(self, symbol, dates):
        raw = self._bars(symbol, dates, "")
        hfq = self._bars(symbol, dates, "hfq")
        return _align_hfq_prices(symbol, raw, hfq, self._factors(symbol), False).reindex(dates)

    def _bars(self, symbol, dates, adjustment):
        rows = self.fetch(BARS, {"symbol": symbol, "adjust": adjustment, "start_date": dates[0].strftime("%Y%m%d"),
                                 "end_date": dates[-1].strftime("%Y%m%d")})
        if not rows and self.task.portfolio is not None:
            return pd.DataFrame(columns=FIELDS, index=pd.DatetimeIndex([], name="date"), dtype=float)
        if not rows:
            raise DataUnavailable(f"no bars for {symbol}")
        frame = pd.DataFrame(rows)
        if not {"date", *FIELDS}.issubset(frame):
            raise DataUnavailable(f"incomplete bars for {symbol}")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("date"))).normalize()
        if frame.index.has_duplicates or not frame.index.isin(dates).all():
            raise DataConflict("duplicate or out-of-range bar")
        frame[list(FIELDS)] = frame[list(FIELDS)].apply(pd.to_numeric, errors="raise")
        checked = frame
        if self.task.portfolio is not None:
            absent = frame[list(FIELDS)].isna().all(axis=1)
            if "suspended" in frame:
                halted = frame["suspended"].eq(True).fillna(False)
                frame.loc[halted, list(FIELDS)] = float("nan")
                absent |= halted
            checked = frame.loc[~absent]
        for field in FIELDS:
            values = checked[field]
            if self.task.portfolio is not None and field == "open":
                values = values.dropna()
            if not values.map(math.isfinite).all():
                raise DataUnavailable("non-finite OHLCV")
        if (checked.volume < 0).any() or (checked.low <= 0).any() or (
                checked.low > checked[["open", "close"]].min(axis=1)).any() or (
                checked.high < checked[["open", "close"]].max(axis=1)).any():
            raise DataUnavailable("invalid OHLCV")
        return frame.sort_index()

    def prediction_features(self, stage):
        if stage not in self.feature_panels:
            history = self.history(stage)
            features = self.task.feature_library.compute(history)
            if self.task.prediction_inputs == "mixed":
                from .session import FIELDS
                if self.task.prediction_level:
                    from ..evaluation.factor import factor_bars
                    features = factor_bars(history).join(features).astype("float32")
                else:
                    features = history[list(FIELDS)].join(features)
            self.feature_panels[stage] = features
        return self.feature_panels[stage]
