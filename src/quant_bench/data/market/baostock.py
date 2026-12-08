"""Thread-safe, HTTP-CONNECT-proxy-aware BaoStock client for offline snapshot enrichment."""
from __future__ import annotations

import gzip
import json
import os
import socket
import sys
import threading
import time
import urllib.parse
import zlib
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd

from quant_bench.data.market.akshare import data_proxy_env
from quant_bench.data.snapshot.schema import normalize_symbol


def to_bs_code(symbol: str) -> str:
    s = normalize_symbol(symbol, market="cn")
    return f"{s[:2]}.{s[2:]}"


def from_bs_code(bs_code: str) -> str:
    return normalize_symbol(bs_code.replace(".", ""), market="cn")


def _resolve_proxy_url() -> str | None:
    env = data_proxy_env()
    for key in ("https_proxy", "http_proxy", "HTTPS_PROXY", "HTTP_PROXY"):
        val = env.get(key) or os.getenv(key)
        if val:
            return val
    return None


def _patch_baostock_transport(timeout: float = 25.0) -> None:
    """Configure BaoStock TCP transport with timeout, EOF protection, and optional HTTP CONNECT proxy."""
    import baostock.common.contants as bs_const
    import baostock.common.context as bs_ctx
    import baostock.util.socketutil as bs_sock

    proxy_url = _resolve_proxy_url()
    parsed = urllib.parse.urlparse(proxy_url) if proxy_url else None

    def connect_safe(self, api_key: str = ""):
        target_ip = (
            bs_const.BAOSTOCK_VIP_SERVER_IP
            if str(api_key).startswith("bs-")
            else bs_const.BAOSTOCK_SERVER_IP
        )
        target_port = int(bs_const.BAOSTOCK_SERVER_PORT)
        if parsed and parsed.hostname and parsed.port:
            sock = socket.create_connection((parsed.hostname, parsed.port), timeout=timeout)
            sock.settimeout(timeout)
            host = f"{target_ip}:{target_port}"
            sock.sendall(f"CONNECT {host} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode("ascii"))
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    sock.close()
                    raise ConnectionError("HTTP proxy closed during BaoStock CONNECT")
                buf += chunk
            status_line = buf.split(b"\r\n", 1)[0].decode("ascii", "ignore")
            if " 200 " not in status_line:
                sock.close()
                raise ConnectionError(f"HTTP proxy CONNECT failed for BaoStock: {status_line}")
        else:
            sock = socket.create_connection((target_ip, target_port), timeout=timeout)
            sock.settimeout(timeout)
        setattr(bs_ctx, "default_socket", sock)

    def send_msg_safe(msg: str) -> str:
        sock = getattr(bs_ctx, "default_socket", None)
        if sock is None:
            raise ConnectionError("BaoStock socket is not connected")
        sock.sendall((msg + "\n").encode("utf-8"))
        receive = b""
        while True:
            chunk = sock.recv(8192)
            if not chunk:
                raise ConnectionError(f"BaoStock socket closed unexpectedly after {len(receive)} bytes")
            receive += chunk
            if receive.endswith(b"<![CDATA[]]>\n"):
                break
        head_bytes = receive[: bs_const.MESSAGE_HEADER_LENGTH]
        head_str = head_bytes.decode("utf-8")
        head_arr = head_str.split(bs_const.MESSAGE_SPLIT)
        if head_arr[1] in bs_const.COMPRESSED_MESSAGE_TYPE_TUPLE:
            inner_len = int(head_arr[2])
            body_str = zlib.decompress(
                receive[bs_const.MESSAGE_HEADER_LENGTH : bs_const.MESSAGE_HEADER_LENGTH + inner_len]
            ).decode("utf-8")
            return head_str + body_str
        return receive.decode("utf-8")

    bs_sock.SocketUtil.connect = connect_safe
    for mname, mod in list(sys.modules.items()):
        if mname.startswith("baostock") and mod is not None and hasattr(mod, "send_msg"):
            setattr(mod, "send_msg", send_msg_safe)


def _read_cache_json(path: Path):
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return None


def _write_cache_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as stream:
        json.dump(payload, stream, ensure_ascii=False)
    tmp.replace(path)


class BaoStockClient:
    """Serialized, auto-reconnecting offline client over BaoStock's free TCP API."""

    def __init__(self, *, timeout: float = 25.0, retries: int = 3):
        self.timeout = timeout
        self.retries = retries
        self._lock = threading.Lock()
        self._logged_in = False
        self._bs = None

    def _ensure_login(self) -> None:
        if self._bs is None:
            import baostock as bs

            self._bs = bs
            _patch_baostock_transport(timeout=self.timeout)
        if not self._logged_in:
            lg = self._bs.login()
            if lg.error_code != "0":
                raise ConnectionError(f"BaoStock login failed: {lg.error_code} {lg.error_msg}")
            self._logged_in = True

    def _reset_session(self) -> None:
        if self._bs is not None:
            try:
                self._bs.logout()
            except Exception:
                pass
        self._logged_in = False

    def close(self) -> None:
        with self._lock:
            self._reset_session()

    def __enter__(self) -> BaoStockClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _run_query(self, fn: Callable) -> list[list[str]]:
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(1, self.retries + 1):
                try:
                    self._ensure_login()
                    rs = fn(self._bs)
                    if rs.error_code != "0":
                        raise RuntimeError(f"BaoStock query error {rs.error_code}: {rs.error_msg}")
                    rows: list[list[str]] = []
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    if rs.error_code != "0":
                        raise RuntimeError(f"BaoStock pagination error {rs.error_code}: {rs.error_msg}")
                    return rows
                except Exception as exc:
                    last_exc = exc
                    self._reset_session()
                    if attempt < self.retries:
                        time.sleep(0.5 * attempt)
            raise RuntimeError(f"BaoStock query failed after {self.retries} attempts: {last_exc}") from last_exc

    def fetch_stock_basic(self, symbol: str, cache_dir: Path | None = None) -> dict | None:
        sym = normalize_symbol(symbol, market="cn")
        cpath = (cache_dir / f"bs_basic_{sym}.json.gz") if cache_dir is not None else None
        if cpath is not None:
            cached = _read_cache_json(cpath)
            if cached is not None:
                return cached or None
        bs_code = to_bs_code(sym)
        rows = self._run_query(lambda bs: bs.query_stock_basic(code=bs_code))
        out = {}
        if rows:
            r = rows[0]
            out = {
                "symbol": sym,
                "name": r[1] if len(r) > 1 else "",
                "ipo_date": r[2] if len(r) > 2 and r[2] else None,
                "out_date": r[3] if len(r) > 3 and r[3] else None,
                "type": r[4] if len(r) > 4 else "",
                "status": r[5] if len(r) > 5 else "",
            }
        if cpath is not None:
            _write_cache_json(cpath, out)
        return out or None

    def fetch_daily_supplement(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        cache_dir: Path | None = None,
    ) -> list[dict]:
        """Fetch daily preclose, volume, turn (%), tradestatus, and isST from BaoStock."""
        sym = normalize_symbol(symbol, market="cn")
        s_str = start_date.isoformat()
        e_str = end_date.isoformat()
        cpath = (
            cache_dir / f"bs_daily_{sym}_{s_str.replace('-', '')}_{e_str.replace('-', '')}.json.gz"
            if cache_dir is not None
            else None
        )
        if cpath is not None:
            cached = _read_cache_json(cpath)
            if cached is not None:
                return cached
        bs_code = to_bs_code(sym)
        fields = "date,preclose,volume,turn,tradestatus,isST"
        rows = self._run_query(
            lambda bs: bs.query_history_k_data_plus(
                bs_code,
                fields,
                start_date=s_str,
                end_date=e_str,
                frequency="d",
                adjustflag="3",
            )
        )
        out: list[dict] = []
        for r in rows:
            if len(r) < 6 or not r[0]:
                continue
            out.append({
                "date": r[0][:10],
                "preclose": float(r[1]) if r[1] else None,
                "volume": float(r[2]) if r[2] else None,
                "turn": float(r[3]) if r[3] else None,
                "tradestatus": int(r[4]) if r[4] else None,
                "is_st": r[5] == "1",
            })
        if cpath is not None:
            _write_cache_json(cpath, out)
        return out

    def fetch_hfq_bars(self, symbol, start, end):
        fields = "date,open,high,low,close,volume"
        rows = self._run_query(lambda bs: bs.query_history_k_data_plus(
            to_bs_code(symbol), fields, start_date=start.isoformat(), end_date=end.isoformat(),
            frequency="d", adjustflag="1"))
        return [dict(zip(fields.split(","), row, strict=True)) for row in rows]

    def fetch_hfq_factors(self, symbol, end):
        # Include the last adjustment before the first requested bar.
        rows = self._run_query(lambda bs: bs.query_adjust_factor(
            to_bs_code(symbol), start_date="1990-01-01", end_date=end.isoformat()))
        return [{"date": row[1], "hfq_factor": row[3]} for row in rows]

    def fetch_valuations(self, symbol, start, end):
        code = to_bs_code(symbol)
        rows = self._run_query(lambda bs: bs.query_history_k_data_plus(
            code, "date,peTTM,pbMRQ,psTTM", start_date=start.isoformat(),
            end_date=end.isoformat(), frequency="d", adjustflag="3"))
        return [dict(zip(("date", "pe_ttm", "pb", "ps_ttm"), row)) for row in rows]

    def fetch_profits(self, symbol, start, end):
        code = to_bs_code(symbol)
        records = []
        for year in range(start.year - 1, end.year + 1):
            for quarter in range(1, 5):
                if date(year, quarter * 3, 1) > end:
                    break
                rows = self._run_query(lambda bs: bs.query_profit_data(
                    code=code, year=year, quarter=quarter))
                for _, pub, period, roe, *_ in rows:
                    records.append({"published": pub, "period": period, "roe": roe})
        return records

    def fetch_index_members_on_date(self, universe: str, query_date: date) -> tuple[str | None, list[str]]:
        uni = universe.lower()
        d_str = query_date.isoformat()
        if uni == "csi300":
            rows = self._run_query(lambda bs: bs.query_hs300_stocks(date=d_str))
        elif uni == "csi500":
            rows = self._run_query(lambda bs: bs.query_zz500_stocks(date=d_str))
        else:
            raise ValueError(f"BaoStock does not support exact constituent lookup for universe={universe}")
        if not rows:
            return None, []
        update_date = rows[0][0] if rows[0] else None
        syms = sorted({from_bs_code(r[1]) for r in rows if len(r) > 1 and r[1]})
        return update_date, syms

    def resolve_exact_index_membership(
        self,
        universe: str,
        trade_dates: list[date],
        *,
        cache_dir: Path | None = None,
        coarse_step: int = 10,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pd.DataFrame:
        """Resolve exact trading-day constituent intervals via coarse scan + recursive binary search."""
        uni = universe.lower()
        ordered = sorted(set(trade_dates))
        if not ordered:
            return pd.DataFrame(columns=["universe", "market", "symbol", "start_date", "end_date"])

        cpath = (
            cache_dir / f"bs_membership_{uni}_{ordered[0].strftime('%Y%m%d')}_{ordered[-1].strftime('%Y%m%d')}.json.gz"
            if cache_dir is not None
            else None
        )
        if cpath is not None:
            cached = _read_cache_json(cpath)
            if cached is not None:
                return pd.DataFrame(
                    [
                        {
                            "universe": uni,
                            "market": "cn",
                            "symbol": r["symbol"],
                            "start_date": date.fromisoformat(r["start_date"]),
                            "end_date": date.fromisoformat(r["end_date"]),
                        }
                        for r in cached
                    ],
                    columns=["universe", "market", "symbol", "start_date", "end_date"],
                )

        memo: dict[int, frozenset[str]] = {}
        query_count = 0

        def get_set(idx: int) -> frozenset[str]:
            nonlocal query_count
            if idx not in memo:
                _, syms = self.fetch_index_members_on_date(uni, ordered[idx])
                memo[idx] = frozenset(syms)
                query_count += 1
            return memo[idx]

        # Coarse anchor points covering start, every coarse_step trading days, and end
        anchors = list(range(0, len(ordered), max(1, coarse_step)))
        if anchors[-1] != len(ordered) - 1:
            anchors.append(len(ordered) - 1)

        if progress_cb:
            progress_cb(f"Scanning {uni} constituents via BaoStock ({len(anchors)} coarse anchors)...")

        # transitions maps exact change index -> new constituent set active from ordered[idx]
        transitions: dict[int, frozenset[str]] = {0: get_set(0)}

        def bisect_interval(lo: int, hi: int, lo_set: frozenset[str], hi_set: frozenset[str]) -> None:
            if lo_set == hi_set:
                return
            if hi <= lo + 1:
                transitions[hi] = hi_set
                return
            mid = (lo + hi) // 2
            mid_set = get_set(mid)
            if mid_set != lo_set:
                bisect_interval(lo, mid, lo_set, mid_set)
            if mid_set != hi_set:
                bisect_interval(mid, hi, mid_set, hi_set)

        prev_idx = anchors[0]
        prev_set = transitions[0]
        for k, idx in enumerate(anchors[1:], start=1):
            curr_set = get_set(idx)
            if curr_set != prev_set:
                bisect_interval(prev_idx, idx, prev_set, curr_set)
            prev_idx = idx
            prev_set = curr_set
            if progress_cb and (k % 50 == 0 or k == len(anchors) - 1):
                progress_cb(f"Resolved {uni} anchor {k}/{len(anchors) - 1} (queries={query_count}, changes={len(transitions) - 1})")

        # Compress exact daily membership regimes into [start_date, end_date] intervals per symbol
        change_indices = sorted(transitions.keys())
        active_start: dict[str, date] = {}
        intervals: list[dict] = []

        for pos, start_idx in enumerate(change_indices):
            regime_start = ordered[start_idx]
            regime_end = ordered[change_indices[pos + 1] - 1] if pos + 1 < len(change_indices) else ordered[-1]
            curr_members = transitions[start_idx]
            prev_members = set(active_start.keys())

            # Close intervals for dropped symbols at the day before regime_start
            dropped = prev_members - curr_members
            if dropped:
                drop_end = ordered[start_idx - 1]
                for sym in sorted(dropped):
                    intervals.append({
                        "universe": uni,
                        "market": "cn",
                        "symbol": sym,
                        "start_date": active_start.pop(sym),
                        "end_date": drop_end,
                    })

            # Open intervals for newly added symbols at regime_start
            for sym in sorted(curr_members - prev_members):
                active_start[sym] = regime_start

            # At final regime, close all remaining active symbols at ordered[-1]
            if pos == len(change_indices) - 1:
                for sym in sorted(active_start.keys()):
                    intervals.append({
                        "universe": uni,
                        "market": "cn",
                        "symbol": sym,
                        "start_date": active_start[sym],
                        "end_date": regime_end,
                    })

        intervals.sort(key=lambda r: (r["symbol"], r["start_date"]))
        if cpath is not None:
            _write_cache_json(
                cpath,
                [
                    {
                        "symbol": r["symbol"],
                        "start_date": r["start_date"].isoformat(),
                        "end_date": r["end_date"].isoformat(),
                    }
                    for r in intervals
                ],
            )
        return pd.DataFrame(intervals, columns=["universe", "market", "symbol", "start_date", "end_date"])
