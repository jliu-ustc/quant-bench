"""US daily bars. The archived constituent intervals and all caches are independent of scoring.

The bundled S&P history is a dated input, not today's constituents projected backwards.
Amounts are the vendor's dollar turnover or null. Never substitute price times volume.
"""
from __future__ import annotations

import ast
import csv
import gzip
import json
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa

from quant_bench.data.online import data_proxy_env
from quant_bench.data.snapshot.schema import (
    TABLE_SCHEMAS, SnapshotManifest, SnapshotCoverage, atomic_write_bytes,
    atomic_write_json, atomic_write_parquet, compute_snapshot_sha256, sha256_file,
)
from quant_bench.data.snapshot.verify import verify_snapshot

NY = ZoneInfo("America/New_York")
CONSTITUENTS = Path(__file__).resolve().parent / "assets" / "sp500.csv"
SECURITIES = Path(__file__).resolve().parent / "assets" / "us_security_events.csv"
STOPS = Path(__file__).resolve().parent / "assets" / "us_trading_stops.csv"
FIRST, LAST = "2019-01-02", "2026-11-30"
OHLC = ["open", "high", "low", "close"]
FIELDS = OHLC + ["volume"]
# Historical tickers whose Yahoo records are now under a successor's symbol.
# Apply only to the original symbol's dates. Never fill turnover from a successor.
YAHOO_ALIAS = {
    "UTX": "RTX", "HCP": "DOC", "PEAK": "DOC", "HRS": "LHX", "SYMC": "GEN",
    "NLOK": "GEN", "BBT": "TFC", "FB": "META", "FI": "FISV", "ARNC": "HWM",
    "PSKY": "SKYD", "LB": "BBWI", "VIAC": "SKYD", "PARA": "SKYD",
    "ANTM": "ELV", "PKI": "RVTY", "ABC": "COR", "FLT": "CPAY", "WLTW": "WTW",
    "BLL": "BALL", "MMC": "MRSH", "BK": "BNY", "RE": "EG", "JEC": "J",
    "TMK": "GL", "BHGE": "BKR", "CTL": "LUMN",
}
# Vendor histories can span ticker changes. These windows select the dated ticker
# series, independently of the requested universe. None denotes an open boundary.
TICKER_INTERVALS = {
    "ABC": ((None, '2023-08-29'),),
    "ANTM": ((None, '2022-06-27'),),
    "ARNC": ((None, '2020-03-31'),),
    "BALL": (('2022-05-10', None),),
    "BBT": ((None, '2019-12-06'),),
    "BBWI": (('2021-08-03', None),),
    "BHGE": ((None, '2019-10-17'),),
    "BK": ((None, '2026-05-20'),),
    "BKR": (('2019-10-18', None),),
    "BLL": ((None, '2022-05-09'),),
    "BNY": (('2026-05-21', None),),
    "COR": (('2023-08-30', None),),
    "CPAY": (('2024-03-25', None),),
    "CTL": ((None, '2020-09-17'),),
    "DOC": (('2024-03-04', None),),
    "EG": (('2023-07-10', None),),
    "ELV": (('2022-06-28', None),),
    "FB": ((None, '2022-06-08'),),
    "FI": (('2023-06-07', '2025-11-10'),),
    "FISV": ((None, '2023-06-06'), ('2025-11-11', None)),
    "FLT": ((None, '2024-03-22'),),
    "GEN": (('2022-11-08', None),),
    "GL": (('2019-08-08', None),),
    "HCP": ((None, '2019-11-04'),),
    "HRS": ((None, '2019-06-28'),),
    "HWM": (('2020-04-01', None),),
    "J": (('2019-12-10', None),),
    "JEC": ((None, '2019-12-09'),),
    "LB": ((None, '2021-08-02'),),
    "LHX": (('2019-07-01', None),),
    "LUMN": (('2020-09-18', None),),
    "META": (('2022-06-09', None),),
    "MMC": ((None, '2026-01-13'),),
    "MRSH": (('2026-01-14', None),),
    "NLOK": (('2019-11-05', '2022-11-07'),),
    "PARA": (('2022-02-17', '2025-08-06'),),
    "PEAK": (('2019-11-05', '2024-03-01'),),
    "PKI": ((None, '2023-05-15'),),
    "PSKY": (('2025-08-07', '2026-10-05'),),
    "RE": ((None, '2023-07-07'),),
    "RTX": (('2020-04-03', None),),
    "RVTY": (('2023-05-16', None),),
    "SKYD": (('2026-10-06', None),),
    "SYMC": ((None, '2019-11-04'),),
    "TFC": (('2019-12-09', None),),
    "TMK": ((None, '2019-08-07'),),
    "UTX": ((None, '2020-04-02'),),
    "VIAC": (('2019-12-05', '2022-02-16'),),
    "WLTW": ((None, '2022-01-07'),),
    "WTW": (('2022-01-10', None),),
}
# Snapshot key, trading symbol at the time, and vendor lookup key can differ.
# Never use the new Fox's when-issued prices for the old issuer.
QUIVER_WINDOWS = {
    #              first           last         traded  vendor
    "FOXA": (FIRST,         "2019-03-18", "FOXA", "TFCFA"),
    "AMCR": ("2019-06-07", "2019-06-10", "BMS",  "BMS"),
    "FBHS": ("2022-12-15", "2022-12-16", "FBIN", "FBIN"),
    "BKR":  ("2019-10-18", "2019-10-18", "BKR",  "BKR"),
    "NLOK": ("2019-11-05", "2019-11-05", "NLOK", "NLOK"),
    "CTRA": ("2023-06-05", "2023-06-05", "CTRA", "CTRA"),
    "PXD":  ("2023-06-05", "2023-06-05", "PXD",  "PXD"),
}
ISSUER_STARTS = {
    "IR": "2020-03-02", "FOX": "2019-03-19", "FOXA": "2019-03-19",
    "AMCR": "2019-06-07",  # Bemis lineage starts here, not the earlier OTC series.
}
RENAMES = (("BHGE", "BKR", "2019-10-18"), ("SYMC", "NLOK", "2019-11-05"),
           ("NLOK", "GEN", "2022-11-08"))


@lru_cache(maxsize=1)
def _stops():
    with STOPS.open(encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


@lru_cache(maxsize=1)
def _membership():
    return pd.read_csv(CONSTITUENTS, parse_dates=["start_date", "end_date"])


def _exchange_days(start_date, end_date):
    import exchange_calendars as xc
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start > end:
        raise ValueError("Expected start <= end")
    days = xc.get_calendar("XNYS", start=start - pd.Timedelta(days=10),
                           end=end + pd.Timedelta(days=10)).sessions_in_range(start, end)
    if not len(days):
        raise ValueError("No exchange sessions in the requested interval")
    return days.tz_localize(None)


def get_index_members(index, start_date, end_date):
    """Return historical constituent intervals for the requested US index."""
    if str(index).strip().lower() != "sp500":
        raise ValueError(f"Unsupported US index: {index}")
    days = _exchange_days(start_date, end_date)
    if days[0] < pd.Timestamp(FIRST) or days[-1] > pd.Timestamp(LAST):
        raise ValueError(f"Bundled S&P 500 history covers {FIRST} through {LAST}; supply a constituent CSV for this period")
    return _clip_members(_membership(), days)


def _clip_members(frame, days):
    lo, hi = days[0], days[-1]
    frame = frame[(frame.start_date <= hi) & (frame.end_date >= lo)].copy()
    active = np.zeros(len(days)+1,dtype=int)
    np.add.at(active, days.searchsorted(frame.start_date), 1)
    np.add.at(active, days.searchsorted(frame.end_date,side="right"), -1)
    if (np.cumsum(active)[:-1] == 0).any():
        raise ValueError("membership intervals leave an exchange session without constituents")
    frame["start_date"] = frame.start_date.clip(lower=lo)
    frame["end_date"] = frame.end_date.clip(upper=hi)
    return frame.assign(market="us", universe="sp500")


def _csv_members(path, days):
    frame = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    if frame[["symbol","start_date","end_date"]].isna().any().any():
        raise ValueError("membership intervals require symbol, start_date and end_date")
    frame["symbol"] = frame.symbol.str.strip().str.upper()
    if not frame.symbol.str.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}").all() or (frame.start_date>frame.end_date).any():
        raise ValueError("invalid US symbol or membership interval")
    frame = frame.sort_values(["symbol","start_date"])
    previous = frame.groupby("symbol").end_date.shift()
    if (previous >= frame.start_date).any():
        raise ValueError("overlapping membership intervals for the same symbol")
    return _clip_members(frame, days)


def resolve_universe(spec, days):
    """Resolve the snapshot's membership table. Explicit symbols require no index lookup."""
    value = str(spec or "").strip()
    if value.lower().endswith(".csv"):
        return _csv_members(value, days)
    if not value or value.lower() == "sp500":
        return get_index_members("sp500", days[0], days[-1])
    tokens = [s.strip().upper() for s in value.split(",") if s.strip()]
    lo, hi = days[0], days[-1]
    if not tokens or any(not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", t) or t == "SP500" for t in tokens):
        raise ValueError("Expected sp500 or a comma-separated US ticker list")
    return pd.DataFrame({"symbol": sorted(set(tokens)), "start_date": lo, "end_date": hi,
                         "market": "us", "universe": "custom"})


def membership_mask(spans, days):
    mask = np.zeros(len(days), bool)
    for row in spans.itertuples():
        mask |= (days >= row.start_date) & (days <= row.end_date)
    return mask


class MarketAPI:
    """Cache only successful responses. Network errors must not look like delistings."""

    def __init__(self, cache, start, end):
        # Initialise V8 on the calling thread before starting any I/O workers.
        # MiniRacer's process-wide initialisation must not race between threads.
        import py_mini_racer
        from akshare.stock.cons import zh_js_decode
        self.decoder = py_mini_racer.MiniRacer()
        self.decoder.eval(zh_js_decode)
        self.decode_lock = threading.Lock()
        self.cache = Path(cache)
        self.local = threading.local()
        self.start, self.end = start, end
        self.proxies = {k: v for k, v in data_proxy_env().items() if k.islower()}
        self.cache.mkdir(parents=True, exist_ok=True)

    def fetch(self, symbol, kind):
        from curl_cffi import requests
        path = self.cache / kind / f"{symbol}.gz"
        yahoo = kind == "yahoo"
        if yahoo and path.with_suffix(".absent").exists() and time.time() - path.with_suffix(".absent").stat().st_mtime < 86400:
            return None
        if path.exists() and datetime.fromtimestamp(path.stat().st_mtime, NY).date() >= self.end:
            raw = gzip.decompress(path.read_bytes())
            if not yahoo:
                return raw
            result = json.loads(raw)["chart"]["result"][0]
            stamps = result.get("timestamp", [])
            if not stamps or datetime.fromtimestamp(stamps[0], NY).date() <= self.start or self.start.year >= datetime.now(NY).year - 9:
                return raw
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session(impersonate="chrome",
                proxies={k: self.proxies[k + "_proxy"] for k in ("http", "https") if k + "_proxy" in self.proxies})
        url = {
            "sina": f"https://finance.sina.com.cn/staticdata/us/{symbol}",
            "factors": f"https://finance.sina.com.cn/us_stock/company/reinstatement/{symbol}_qfq.js",
            "yahoo": "https://query1.finance.yahoo.com/v8/finance/chart/" + symbol.replace(".", "-"),
            "quiver": f"https://www.quiverquant.com/stock/{symbol}/historical-prices/data/",
        }[kind]
        params = {"range": "max" if self.start.year < datetime.now(NY).year - 9 else "10y",
                  "interval": "1d", "events": "div,splits"} if yahoo else None
        for attempt in range(3):
            try:
                r = self.local.session.get(url, params=params, timeout=25)
                if r.status_code == 404:
                    if yahoo:
                        atomic_write_bytes(path.with_suffix(".absent"), b"404")
                    return None
                if r.status_code in (403, 429):
                    time.sleep(30 * (attempt + 1))
                r.raise_for_status()
                if yahoo:
                    if not r.json()["chart"]["result"]:
                        return None
                elif kind == "quiver":
                    quiver_bars(r.json(), symbol)  # validate before caching
                elif b"=" not in r.content:
                    raise ValueError(f"{kind}: unexpected response for {symbol}")
                atomic_write_bytes(path, gzip.compress(r.content))
                return r.content
            except (requests.RequestsError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    def sina(self, symbol):
        raw = self.fetch(symbol, "sina")
        if not raw:
            return empty_quotes()
        data = raw.decode().split("=", 1)[1].split(";", 1)[0].strip().strip('"')
        with self.decode_lock:
            rows = self.decoder.call("d", data) if data and data != "null" else []
        if not rows:
            return empty_quotes()
        bars = pd.DataFrame(rows)
        bars.index = pd.to_datetime(bars.pop("date").str[:10])
        return bars.reindex(columns=FIELDS + ["amount"]).astype(float).sort_index()

    def factors(self, symbol):
        raw = self.fetch(symbol, "factors")
        if not raw:
            return pd.DataFrame(columns=["split", "div"], dtype=float)
        rows = ast.literal_eval(raw.decode().split("=", 1)[1].splitlines()[0].rstrip(";"))["data"]
        return sina_actions(rows)

    def yahoo(self, symbol):
        raw = self.fetch(symbol, "yahoo")
        if not raw:
            return empty_quotes()
        return yahoo_bars(json.loads(raw)["chart"]["result"][0])

    def quiver(self, symbol):
        raw = self.fetch(symbol, "quiver")
        if not raw:
            raise ValueError(f"No Quiver history for {symbol}")
        return quiver_bars(json.loads(raw), symbol)


def quiver_bars(payload, symbol):
    """Use unadjusted OHLCV only. Adjusted close incorporates later events."""
    if payload.get("ticker") != symbol or not payload.get("rows"):
        raise ValueError(f"Unexpected Quiver history for {symbol}")
    frame = pd.DataFrame(payload["rows"], columns=["date", *OHLC, "adjusted", "volume", "event"])
    frame.index = pd.to_datetime(frame.pop("date"), format="%Y-%m-%d")
    if frame.index.has_duplicates:
        raise ValueError(f"Duplicate Quiver dates for {symbol}")
    return frame[FIELDS].astype(float).assign(event=frame.event).sort_index()


def empty_quotes():
    return pd.DataFrame(index=pd.DatetimeIndex([]), columns=FIELDS + ["amount", "split", "div"], dtype=float)


def sina_actions(rows):
    if not rows:
        return empty_quotes()[["split", "div"]]
    a = pd.DataFrame(rows)
    a.index = pd.to_datetime(a.d)
    a = a.sort_index().reindex(columns=["f", "c"], fill_value=0).astype(float)
    # f = cumulative split scale, c = cumulative additive adjustment.
    return pd.DataFrame({"split": a.f / a.f.shift(), "div": a.c.diff() / a.f}).dropna()


def _day(epoch):
    return pd.Timestamp(datetime.fromtimestamp(epoch, NY).date())


def yahoo_bars(result):
    if not result.get("timestamp"):
        return empty_quotes()
    timestamps = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    days = timestamps.tz_convert(NY).tz_localize(None).normalize()
    y = pd.DataFrame(result["indicators"]["quote"][0], index=days)
    y = y[~y.index.duplicated(keep="last")].sort_index()
    events = result.get("events") or {}
    y["split"], y["div"] = 1., 0.
    for event in events.get("splits", {}).values():
        day = _day(event["date"])
        if day in y.index:
            y.loc[day, "split"] *= event["numerator"] / event["denominator"]
    for event in events.get("dividends", {}).values():
        day = _day(event["date"])
        if day in y.index:
            y.loc[day, "div"] += event["amount"]
    # Yahoo applies later splits to OHLC, shares and dividends. Undo that convention
    # once. Each ex-date is already quoted in the new units, so exclude that date.
    future = y.split.iloc[::-1].cumprod().iloc[::-1] / y.split
    y[OHLC + ["div"]] = y[OHLC + ["div"]].mul(future, axis=0).round(4)
    y["volume"] = (y.volume / future).round()
    return y


def adjustment(close, actions):
    """Forward-running total return scale, anchored at the first valid raw quote."""
    previous = close.ffill().shift()
    split = actions.split.fillna(1.)
    cash = actions["div"].fillna(0.)
    ex = previous / split - cash
    unusable = previous.notna() & ((ex <= 0) | (split <= 0))
    if unusable.any():
        raise ValueError(f"Invalid ex-price on {unusable[unusable].index[0]}")
    ratio = (previous / ex).where(previous.notna(), 1.)
    return ratio.cumprod().where(close.notna())


def valid(bars):
    return (bars[FIELDS].gt(0).all(axis=1) &
            (bars.low <= bars[["open", "close"]].min(axis=1)) &
            (bars.high >= bars[["open", "close"]].max(axis=1)))


def _in_range(unit, bars):
    return unit.between(bars.low * .9999, bars.high * 1.0001)


def _quiver_fill(symbol, api, bars, events, missing):
    """Only fill reviewed issuer/date ranges, and only as a complete OHLCV bar."""
    selected = pd.Series(False, index=bars.index)
    if symbol not in QUIVER_WINDOWS:
        return selected
    start, end, _, vendor = QUIVER_WINDOWS[symbol]
    selected.loc[start:end] = missing.loc[start:end]
    if not selected.any():
        return selected
    quotes = api.quiver(vendor).reindex(bars.index[selected])
    ok = valid(quotes) & np.isfinite(quotes[FIELDS]).all(axis=1)
    if not ok.all():
        raise ValueError(f"Invalid Quiver bar for {vendor} on {quotes.index[~ok][0].date()}")
    bars.loc[selected, FIELDS] = quotes[FIELDS]
    events.loc[selected, ["split", "div"]] = [1., 0.]
    # Quiver records the MasterBrand distribution as a cash-equivalent adjustment.
    if symbol == "FBHS" and pd.Timestamp("2022-12-15") in quotes.index:
        event = quotes.at[pd.Timestamp("2022-12-15"), "event"]
        match = re.search(r"\$([\d.]+) dividend", str(event))
        if not match:
            raise ValueError("Missing MasterBrand distribution in FBIN history")
        events.loc["2022-12-15", "div"] = float(match[1])
    return selected


def get_stock_quotes(symbol, start_date, end_date):
    """Collect one ticker's daily market rows on the requested exchange sessions."""
    symbol = str(symbol).strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", symbol):
        raise ValueError("Expected one US ticker")
    days = _exchange_days(start_date, end_date)
    api = MarketAPI(Path(".us-cache"), days[0].date(), days[-1].date())
    daily, _ = _stock_quotes(symbol, days, api)
    return daily


def _stock_quotes(symbol, days, api):
    """Shared single-stock implementation for standalone calls and batched snapshots."""
    allowed = np.ones(len(days), bool)
    if symbol in TICKER_INTERVALS:
        allowed[:] = False
        for first, last in TICKER_INTERVALS[symbol]:
            interval = np.ones(len(days), bool)
            if first:
                interval &= days >= first
            if last:
                interval &= days <= last
            allowed |= interval
    if symbol == "AXON":
        allowed &= days >= "2021-01-26"
    if symbol == "CZR":
        allowed &= days >= "2020-07-21"
    if symbol == "P":
        allowed &= days >= "2026-04-17"
    if symbol == "TT":
        allowed &= days >= "2020-03-02"
    s = api.sina(symbol).reindex(days)
    y = api.yahoo(YAHOO_ALIAS.get(symbol, symbol)).reindex(days)
    if symbol == "IR" and days[0] < pd.Timestamp("2020-03-02"):
        # Same string, different issuers. Old IR survived as TT; new IR was Gardner Denver.
        early = days < "2020-03-02"
        y.loc[early] = api.yahoo("TT").reindex(days).loc[early, y.columns]
    if symbol in {"FOX", "FOXA"}:
        y.loc[days < "2019-03-19"] = np.nan  # new company's when-issued quotes
    if symbol == "HCP":
        s.loc[:] = np.nan  # HashiCorp, not Healthpeak
    if symbol == "AVB":
        y.loc[:] = np.nan  # one terminal observation, wrong scale
    suspended = np.zeros(len(days), bool)
    for stop in _stops():
        if stop["symbol"] == symbol:
            if stop["reason"] == "merger_exit":
                allowed &= days < stop["start_date"]
            suspended |= (days >= stop["start_date"]) & (days <= stop["end_date"])
    # An exchange notice takes precedence over stray off-session prints.
    allowed &= ~suspended
    vs, vy = valid(s), valid(y)
    # Select a single set of OHLC for each date. Never splice individual fields.
    use_y = vy & allowed
    if symbol == "ARNC":
        use_y &= ~vs
    bars = y[FIELDS].where(use_y, s[FIELDS], axis=0)
    observed = (vy | vs) & allowed
    bars.loc[~observed] = np.nan
    # Use the matching share count for Sina's directly reported turnover. EW's
    # pre-split volume has already been multiplied by three, so keep Yahoo's units.
    paired = vs & allowed
    if symbol == "EW":
        paired &= days >= "2020-06-01"
    bars.loc[paired, "volume"] = s.volume[paired]
    # Reconcile vendors on every observed session, including pre-entry history.
    reported = s.amount.where(observed & s.amount.gt(0) & s.volume.gt(0))
    sina_unit = reported / s.volume
    fits = _in_range(reported / bars.volume, bars)
    # A bad Sina open/close need not invalidate independently checked turnover.
    recovered = (~vs & use_y & np.isclose(s.volume, y.volume, rtol=.01, atol=0)
                 & _in_range(sina_unit, y) & fits)
    amount = reported.where((vs & fits) | recovered)
    suspect = vs & reported.notna() & ~fits
    # If only the cross-source combination fails, retain Yahoo's entire bar.
    conflict = use_y & suspect & _in_range(sina_unit, s)
    bars.loc[conflict, "volume"] = y.volume[conflict]
    events = y[["split", "div"]].copy()
    if (observed & ~use_y).any():
        sf = api.factors(symbol).reindex(days)
        events = events.where(use_y, sf, axis=0)
    quiver = _quiver_fill(symbol, api, bars, events, allowed & ~observed)
    observed |= quiver
    # One Bemis share was exchanged for 5.1 Amcor shares on the first AMCR session.
    if symbol == "AMCR" and pd.Timestamp("2019-06-11") in days:
        events.loc["2019-06-11", "split"] = 5.1
    events.loc[~allowed] = np.nan
    factor = adjustment(bars.close, events)
    if symbol in ISSUER_STARTS:
        boundary = ISSUER_STARTS[symbol]
        factor.loc[boundary:] = adjustment(bars.close.loc[boundary:], events.loc[boundary:])
    for old, new, effective in RENAMES:
        if new != symbol or not (days[0] < pd.Timestamp(effective) <= days[-1]):
            continue
        # The predecessor can contribute a scale even when the caller asks only for the new ticker.
        previous, _ = _stock_quotes(old, days[days < effective], api)
        scale = previous.hfq_factor.iloc[-1]
        if pd.notna(scale):
            factor.loc[effective:] *= scale
    daily = pd.DataFrame({"market": "us", "symbol": symbol, "date": days,
                          **{"raw_" + c: bars[c].to_numpy() for c in OHLC},
                          "volume": bars.volume.to_numpy(), "amount": amount.to_numpy(),
                          **{"hfq_" + c: (bars[c] * factor).to_numpy() for c in OHLC},
                          "hfq_factor": factor.to_numpy(), "limit_up": np.nan, "limit_down": np.nan,
                          "no_price_limit": True, "suspended": suspended,
                          "source_row_missing": ~observed.to_numpy()})
    reason = np.select(
        [suspended, ~allowed, ~observed & (s.volume.eq(0) | y.volume.eq(0)),
         ~observed & s.volume.gt(0), ~observed, quiver, conflict, suspect, observed & ~vs & ~recovered, amount.isna()],
        ["confirmed_halt", "outside_ticker_window", "zero_volume_placeholder",
         "invalid_ohlc", "no_verified_quote", "quiver_no_amount", "turnover_source_conflict", "turnover_outside_range",
         "no_matching_sina_bar", "turnover_absent"],
        default="complete")
    stats = pd.DataFrame({"reason": reason, "yahoo": use_y.to_numpy(),
                          "quiver": quiver.to_numpy()})
    return daily, stats


def _columns(frame):
    n = len(frame)
    return {col: {"present": n - int(missing), "missing": int(missing),
                  "percent": round(100 * (n - missing) / n, 6) if n else None}
            for col, missing in frame.isna().sum().items()}


def _report(daily, flags):
    ok = ~daily.source_row_missing
    result = {"rows": len(daily), "columns": _columns(daily),
              "reasons": flags.reason.value_counts().to_dict(),
              "yahoo_bars": int(flags.yahoo.sum()), "sina_bars": int((ok & ~flags.yahoo & ~flags.quiver).sum()),
              "quiver_bars": int(flags.quiver.sum()),
              "unresolved_quotes": daily.loc[~ok & ~daily.suspended].groupby("symbol").size().to_dict(),
              "amount_missing_with_quotes": daily.loc[ok & daily.amount.isna()].groupby("symbol").size().to_dict()}
    if not daily.loc[ok, ["hfq_" + x for x in OHLC] + ["hfq_factor"]].gt(0).all().all():
        raise ValueError("Incomplete adjusted OHLC on tradable days")
    return result


def _metadata(symbols, days):
    # Distinct from index membership: entry/exit are not IPO/delisting dates.
    securities = pd.read_csv(SECURITIES, parse_dates=["effective_date"])
    by_symbol = {s: g for s, g in securities.groupby("symbol")}
    rows = []
    for symbol in symbols:
        events = by_symbol.get(symbol)
        state = {"list_date": None, "delist_date": None, "exchange": None}
        versions = {days[0]: state.copy()}
        if events is not None:
            for event in events.itertuples():
                if event.effective_date > days[-1]:
                    continue
                effective = max(event.effective_date, days[0])
                if event.field == "list_date" and event.effective_date > days[0]:
                    versions.pop(days[0], None)
                state[event.field] = event.value if event.field == "exchange" else date.fromisoformat(event.value)
                versions[effective] = state.copy()
        for day, fields in versions.items():
            rows.append(dict(market="us", symbol=symbol, effective_date=day.date(),
                             available_at=day.tz_localize(NY).isoformat(), is_st=False, **fields))
    return pd.DataFrame(rows)


def _halts(symbols, days):
    rows = []
    for stop in _stops():
        active = days[(days >= stop["start_date"]) & (days <= stop["end_date"])]
        if stop["symbol"] in symbols and len(active):
            rows.append(dict(stop, market="us", start_date=active[0].date(),
                             end_date=active[-1].date(), term="full_session"))
    return pd.DataFrame(rows, columns=TABLE_SCHEMAS["market/suspensions.parquet"].names)


def collect_snapshot(*, start_date, end_date, output_dir, universe_spec=None, cache_dir=None,
                     workers=4, snapshot_id=None, overwrite=False, verify=True,
                     progress_cb=None, client=None, parent_snapshot_sha256=None):
    import exchange_calendars as xc

    if workers < 1:
        raise ValueError("Expected positive workers")
    days = _exchange_days(start_date, end_date)
    members = resolve_universe(universe_spec, days)
    root = Path(output_dir).resolve()
    if root.exists() and not overwrite:
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    notify = progress_cb or (lambda msg: print(msg, flush=True))
    api = client or MarketAPI(cache_dir or root.parent / ".us-cache", days[0].date(), days[-1].date())
    groups = list(members.groupby("symbol", sort=True))
    symbols = [s for s, _ in groups]
    notify(f"Collecting {len(groups)} symbols on {len(days)} sessions")
    frames, audits = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(_stock_quotes, symbol, days, api) for symbol in symbols]
        for k, task in enumerate(tasks, 1):
            try:
                frame, audit = task.result()
            except Exception as exc:
                for queued in tasks:
                    queued.cancel()
                raise RuntimeError(f"Collection failed for {symbols[k-1]}: {exc}") from exc
            if (frame.source_row_missing.all() and not frame.suspended.any()
                    and members.universe.iloc[0] == "custom"):
                raise ValueError(f"No verified quotes for {symbols[k-1]}")
            frames.append(frame)
            audits.append(audit.assign(member=membership_mask(groups[k-1][1], days)))
            if k % 50 == 0 or k == len(groups):
                notify(f"Collected {k}/{len(groups)}")
    daily = pd.concat(frames, ignore_index=True)
    flags = pd.concat(audits, ignore_index=True)
    member = flags.member
    tables = {"calendar": pd.DataFrame({"market": "us", "trade_date": days}),
              "market_daily": daily, "universe_membership": members,
              "suspensions": _halts(symbols, days), "stock_meta_pit": _metadata(symbols, days)}
    report = {"all": _report(daily, flags), "members": _report(daily[member], flags[member]),
              "auxiliary": {k: _columns(df) for k, df in tables.items() if k != "market_daily"}}
    universe = members.universe.iloc[0]
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".us-build-") as tmp:
        staged = Path(tmp)
        files = {}
        for name, frame in tables.items():
            key = f"market/{name}.parquet"
            table = pa.Table.from_pandas(frame, schema=TABLE_SCHEMAS[key], preserve_index=False)
            files[key] = atomic_write_parquet(staged / key, table)
        manifest = SnapshotManifest(
            snapshot_id=snapshot_id or root.name, built_at_utc=datetime.now(timezone.utc).isoformat(),
            parent_snapshot_sha256=parent_snapshot_sha256, builder_version="2.0.3-us", source_versions={"exchange_calendars": xc.__version__},
            provenance={"universe_spec":str(Path(universe_spec).resolve()) if str(universe_spec).lower().endswith(".csv") else universe_spec or "sp500", "timezone": "America/New_York", "currency": "USD",
                        "prices": "Yahoo Chart (split basis undone), Sina US, then verified Quiver OHLCV",
                        "quiver_windows": {k: dict(start=a, end=b, traded=t, lookup=v)
                                           for k, (a, b, t, v) in QUIVER_WINDOWS.items() if k in symbols},
                        "issuer_starts": {k: v for k, v in ISSUER_STARTS.items() if k in symbols},
                        "renames": [list(t) for t in RENAMES if t[1] in symbols],
                        "trading_stops_sha256": sha256_file(STOPS),
                        "volume": "Use Yahoo shares on turnover conflicts or invalid Sina bars",
                        "turnover": "Sina USD amount only; unverified values null",
                        "adjustment": "forward accumulation of split and cash ex-date ratios",
                        "membership": "fja05680/sp500 history plus dated S&P and issuer notices"
                                      if universe == "sp500" else "explicit",
                        "membership_file_sha256": sha256_file(Path(universe_spec) if str(universe_spec).lower().endswith(".csv") else CONSTITUENTS) if set(members.universe) == {"sp500"} else None,
                        "security_events_sha256": sha256_file(SECURITIES),
                        "security_metadata": "Partial; only dated observations from us_security_events.csv",
                        "halts": "confirmed events only", "index_daily_limits": False},
            coverage=SnapshotCoverage(markets=["us"], universes=[universe],
                first_date=days[0].date(), last_date=days[-1].date(), symbols_count=len(symbols),
                membership_mode="point_in_time_custom" if universe == "sp500" else "explicit_universe"),
            files=files, snapshot_sha256=compute_snapshot_sha256(files))
        atomic_write_json(staged / "manifest.json", manifest.model_dump(mode="json"))
        verification = verify_snapshot(staged, check_reconciliation=True) if verify else None
        if root.exists():
            if not (root / "manifest.json").is_file() or not overwrite:
                raise FileExistsError(root)
            old = json.loads((root / "manifest.json").read_text())
            if old.get("coverage", {}).get("markets") != ["us"]:
                raise ValueError("Refusing to overwrite another market's snapshot")
            backup = root.with_name(root.name + ".previous")
            if backup.exists():
                raise FileExistsError(backup)
            root.rename(backup)
            try:
                staged.rename(root)
            except OSError:
                backup.rename(root)
                raise
        else:
            staged.rename(root)
    atomic_write_json(root.with_suffix(root.suffix + ".coverage.json"), report)
    notify(f"Published {root}: {report['members']['rows']} constituent sessions")
    return {"manifest": manifest.model_dump(mode="json"), "verification": verification, "coverage": report}

