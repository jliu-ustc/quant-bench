import json
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from quant_bench.contracts import CandidateError, DataConflict, DataUnavailable, MissingCapability
from quant_bench.report import fingerprint
from quant_bench.trace import safe_error
from . import corporate_actions, suspensions
from .policy import BARS, CALENDAR, FIELDS, query_bounds


class PartitionUnavailable(DataUnavailable):
    def __init__(self, period, cause):
        super().__init__(str(cause))
        self.period = period


class Session:
    def __init__(self, task, skill, event, *, snapshot_store=None):
        self.task = task
        self.skill = skill
        self.event = event
        self.snapshot_store = snapshot_store
        self.halt_reports = {}
        self.partitions = {}
        self.adjustment_factors = {}
        self.dividend_records = {}
        self.feature_panels = {}
        self.handles = {}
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
        if self.snapshot_store is not None:
            confirmed = self.snapshot_store.confirmed_open_halt(symbol, date)
            self.event("suspension_check", symbol=symbol, date=str(date.date()), confirmed=confirmed,
                       source_row_missing=source_row_missing)
            return confirmed
        if date not in self.halt_reports:
            try:
                self.halt_reports[date] = self.fetch(suspensions.REPORT, {"date": date.strftime("%Y%m%d")})
            except DataUnavailable as exc:
                raise DataUnavailable(f"{symbol} {date.date()}: suspension report unavailable") from exc
        confirmed = suspensions.confirmed_at_open(self.halt_reports[date], symbol, date.date())
        self.event("suspension_check", symbol=symbol, date=str(date.date()), confirmed=confirmed,
                   source_row_missing=source_row_missing)
        return confirmed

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
        if include_gap or period == "train":
            return panel
        start, _ = getattr(self.task, period)
        return panel.loc[panel.index.get_level_values("date") >= pd.Timestamp(start)]

    def history(self, stage):
        """Continuous market history from training start through this stage's end."""
        periods = self.task.periods[:self.task.periods.index(stage) + 1]
        return pd.concat([self.partition(p, include_gap=True) for p in periods]).sort_index()

    def _load_partition(self, period):
        start, end = getattr(self.task, period)
        minimum = 2 if self.task.kind == "portfolio" else 3
        if self.snapshot_store is not None:
            if self.days is None:
                self.days = self.snapshot_store.calendar("cn")
                self.event("source", interface="local_snapshot_calendar", params={"market": "cn"},
                           rows=len(self.days), sha256=self.snapshot_store.snapshot_sha256)
            dates = self.days[(self.days >= str(start)) & (self.days <= str(end))]
            if len(dates) < minimum:
                raise DataUnavailable("calendar missing or evaluation period too short")
            if period != "train":
                previous = self.task.periods[self.task.periods.index(period) - 1]
                previous_end = getattr(self.task, previous)[1]
                dates = self.days[(self.days > str(previous_end)) & (self.days <= str(end))]
            research_panel, execution_panel = self.snapshot_store.load_market_panels(
                self.task.universe,
                dates,
                research_price=self.task.research_price,
                portfolio=(self.task.kind == "portfolio"),
                market="cn",
            )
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
                    "symbols": len(self.task.universe),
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
        # One job per symbol keeps each stock's adjustment checks in order.
        workers = min(len(self.task.universe), getattr(self.skill, "concurrency", 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if self.task.kind == "portfolio":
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
        panel = corporate_actions.adjusted_prices(symbol, raw, adjusted, self._factors(symbol), True)
        panel = panel.loc[:, [*FIELDS, "hfq_factor", *(["amount"] if "amount" in panel else [])]].copy()
        panel["raw_open"] = raw.open
        for col in ("limit_up", "limit_down", "no_price_limit", "suspended"):
            if col in raw:
                panel[col] = raw[col]
        panel = panel.reindex(dates)
        panel["source_row_missing"] = ~dates.isin(raw.index)
        return panel

    def _unadjusted_panel(self, symbol, dates):
        frame = self._bars(symbol, dates, "")
        return frame.reindex(dates)

    def _adjusted_panel(self, symbol, dates):
        # Include pre-period quotes for the opening reference and ex-date audit.
        prior = self.days[self.days < dates[0]][-30:]
        span = prior.append(dates)
        raw = self._bars(symbol, span, "")
        if not raw.loc[raw.index < dates[0], "close"].notna().any() and len(prior) == 30:
            span = self.days[self.days <= dates[-1]]
            raw = self._bars(symbol, span, "")
        hfq = self._bars(symbol, span, "hfq")
        factors = self._factors(symbol)
        if symbol not in self.dividend_records:
            self.dividend_records[symbol] = self.fetch("stock_dividend_cninfo", {"symbol": symbol[2:]})
        records = self.dividend_records[symbol]
        before = raw.close.loc[raw.index < dates[0]].dropna()
        audit_dates = span[span > before.index.max()] if not before.empty else dates
        events = corporate_actions.distributions(symbol, records, audit_dates[0], audit_dates[-1])
        research, _ = corporate_actions.reconcile(symbol, audit_dates, raw, hfq, factors, events,
                                                          False)
        return research.loc[dates]

    def _bars(self, symbol, dates, adjustment):
        rows = self.fetch(BARS, {"symbol": symbol, "adjust": adjustment, "start_date": dates[0].strftime("%Y%m%d"),
                                 "end_date": dates[-1].strftime("%Y%m%d")})
        if not rows and self.task.kind == "portfolio":
            return pd.DataFrame(columns=FIELDS, index=pd.DatetimeIndex([], name="date"), dtype=float)
        if not rows:
            raise DataUnavailable(f"no online bars for {symbol}")
        frame = pd.DataFrame(rows)
        if not {"date", *FIELDS}.issubset(frame):
            raise DataUnavailable("missing required OHLCV fields")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("date"))).normalize()
        if frame.index.has_duplicates or not frame.index.isin(dates).all():
            raise DataConflict("duplicate or out-of-range bar")
        frame[list(FIELDS)] = frame[list(FIELDS)].apply(pd.to_numeric, errors="raise")
        checked = frame
        if self.task.kind == "portfolio":
            # Absent bars and explicit halts need no quote for order execution.
            absent = frame[list(FIELDS)].isna().all(axis=1)
            if "suspended" in frame:
                halted = frame["suspended"].eq(True).fillna(False)
                frame.loc[halted, list(FIELDS)] = float("nan")
                absent |= halted
            checked = frame.loc[~absent]
        for field in FIELDS:
            values = checked[field]
            if self.task.kind == "portfolio" and field == "open":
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
            self.feature_panels[stage] = self.task.feature_library.compute(self.history(stage))
        return self.feature_panels[stage]

    def query(self, symbol, start, end, columns):
        start, end = query_bounds(self.task, symbol, start, end)
        if not columns or not set(columns) <= set(FIELDS):
            raise CandidateError("unknown or empty field selection")
        if self.snapshot_store is not None and "train" not in self.partitions:
            frame = self.snapshot_store.query_bars(
                symbol, start, end, columns, research_price=self.task.research_price, market="cn"
            )
        else:
            frame = self.partition("train").loc[symbol].loc[str(start):str(end), columns]
        handle = uuid.uuid4().hex
        self.handles[handle] = frame
        preview = frame.head(8).copy()
        preview.index = preview.index.strftime("%Y-%m-%d")
        return {"result_id": handle, "symbol": symbol, "columns": columns, "row_count": len(frame),
                "preview": json.loads(preview.rename_axis("date").reset_index().to_json(orient="records")),
                "preview_complete": len(preview) == len(frame), "adjustment": self.task.research_price,
                "units": {c: "shares" if c == "volume" else "CNY/share" for c in columns}}

    def aggregate(self, result_id, column, operation):
        if result_id not in self.handles or column not in self.handles[result_id]:
            raise CandidateError("unknown result or column")
        if operation not in {"mean", "min", "max", "std", "count", "sum"}:
            raise CandidateError("unsupported aggregation")
        value = float(self.handles[result_id][column].agg(operation))
        return {"value": value if math.isfinite(value) else None}

    def compute(self, result_id, source):
        from quant_bench.evaluation.execution import Worker
        if result_id not in self.handles:
            raise CandidateError("unknown result")
        if not isinstance(source, str) or len(source) > 8192:
            raise CandidateError("invalid computation")
        data = self.handles[result_id].copy()
        data.index = data.index.strftime("%Y-%m-%d")
        records = json.loads(data.rename_axis("date").reset_index().to_json(orient="records"))
        with Worker(source) as worker:
            answer = worker.call("compute", records)
        if len(json.dumps(answer)) > 8192:
            raise CandidateError("summarize result within 8192 characters")
        return {"value": answer}
