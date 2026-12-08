"""Stage the default historical fields of Tushare's A-share financial statements."""
import argparse
import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pyarrow.parquet as parquet
import requests

from quant_bench.data.akshare_skill import data_proxy_env


TABLES = ("income", "balancesheet", "cashflow")


def fetch(session, token, table, symbol, start, end):
    payload = dict(api_name=table, token=token,
                   params=dict(ts_code=symbol, start_date=start.strftime("%Y%m%d"),
                               end_date=end.strftime("%Y%m%d")), fields="")
    for attempt in range(4):
        time.sleep((1, 5, 15, 40)[attempt])
        try:
            response = session.post("https://api.tushare.pro", json=payload,
                                    timeout=(10, 45), allow_redirects=False)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            body = response.json()
            if body.get("code") != 0:
                raise RuntimeError(str(body.get("msg") or body.get("code")).replace(token, "[redacted]")[:200])
            break
        except (ValueError, requests.RequestException, RuntimeError):
            if attempt == 3:
                raise
    data = body["data"]
    if data.get("has_more") or len(data["items"]) >= 1000:
        if start == end:
            raise RuntimeError(f"Daily result truncated for {symbol} {table} {start}")
        mid = start + (end - start) // 2
        return (fetch(session, token, table, symbol, start, mid)
                + fetch(session, token, table, symbol, mid + timedelta(days=1), end))
    return [dict(zip(data["fields"], row, strict=True)) for row in data["items"]]


def collect(snapshot, out):
    token = os.environ["TUSHARE_TOKEN"]
    os.environ.update(data_proxy_env())
    market = snapshot / "market"
    members = parquet.read_table(market / "universe_membership.parquet", columns=["symbol"])
    symbols = sorted({s[2:] + "." + s[:2].upper() for s in members["symbol"].to_pylist()})
    days = parquet.read_table(market / "calendar.parquet", columns=["trade_date"])["trade_date"].to_pylist()
    start, end = min(days), max(days)
    out.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(out)) as db, requests.Session() as session:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS batches(
                symbol TEXT, statement TEXT, start_date TEXT, end_date TEXT, nrows INTEGER,
                PRIMARY KEY(symbol,statement,start_date,end_date));
            CREATE TABLE IF NOT EXISTS statements(
                symbol TEXT, statement TEXT, report_period TEXT, disclosed TEXT, payload TEXT,
                PRIMARY KEY(symbol,statement,payload));
        """)
        print(f"{len(symbols)} symbols, {start} to {end}", flush=True)
        for symbol in symbols:
            for table in TABLES:
                batch = (symbol, table, start.isoformat(), end.isoformat())
                if db.execute("SELECT 1 FROM batches WHERE (symbol,statement,start_date,end_date)=(?,?,?,?)", batch).fetchone():
                    continue
                rows = fetch(session, token, table, symbol, start, end)
                if any(r.get("ts_code") != symbol for r in rows):
                    raise ValueError(f"Unexpected symbol for {symbol} {table}")
                with db:
                    db.executemany("INSERT OR IGNORE INTO statements VALUES(?,?,?,?,?)",
                                   [(symbol, table, r["end_date"], r.get("f_ann_date"),
                                     json.dumps(r, ensure_ascii=False, sort_keys=True)) for r in rows])
                    db.execute("INSERT INTO batches VALUES(?,?,?,?,?)", (*batch, len(rows)))
                print(symbol, table, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.snapshot, args.output)
