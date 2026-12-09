"""Offline financial statement collectors (SEC & Tushare)."""

# === SEC ===
"""Stage SEC submissions and numeric statements for a historical US index universe."""
import argparse
from calendar import monthrange
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import csv
import fcntl
import json
import os
import re
from email.utils import parsedate_to_datetime
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv_reader
import pyarrow.parquet as pq
import requests

from quant_bench.data.online import data_proxy_env

FORMS = {"10-Q", "10-K", "20-F", "40-F", "10-QT", "10-KT"}
STATEMENTS = {"BS", "IS", "CF"}


def download(session, url, path):
    for attempt in range(8):
        try:
            return download_once(session, url, path)
        except requests.HTTPError as error:
            if error.response.status_code != 429 or attempt == 7:
                raise
            headers = error.response.headers
            retry = headers.get("Retry-After", "")
            reset = re.search(r"\bt=(\d+)", headers.get("RateLimit", ""))
            seconds = min(3600, 300 * 2 ** attempt)
            if retry.isdigit():
                seconds = int(retry)
            elif retry:
                try:
                    seconds = int(parsedate_to_datetime(retry).timestamp() - time.time())
                except (TypeError, ValueError, OverflowError):
                    pass
            if reset:
                seconds = max(seconds, int(reset.group(1)))
            wait = max(1, seconds) + 2
            print(f"Rate limited: waiting {wait}s before retrying {path.name}", flush=True)
            time.sleep(wait)


def download_once(session, url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    for delay in (1, 5, 20):
        time.sleep(delay)
        try:
            with session.get(url, stream=True, timeout=(12, 90)) as r:
                r.raise_for_status()
                with tmp.open("wb") as stream:
                    for chunk in r.iter_content(1024 * 1024):
                        stream.write(chunk)
            if path.suffix == ".parquet":
                pq.ParquetFile(tmp)
            elif path.suffix == ".zip":
                with ZipFile(tmp) as archive:
                    if not archive.namelist():
                        raise ValueError("Empty ZIP")
            tmp.replace(path)
            return path
        except (requests.RequestException, ValueError, OSError) as ex:
            if isinstance(ex, requests.HTTPError) and ex.response.status_code in (403, 404, 429):
                raise
            if delay == 20:
                raise


def norms(symbol):
    return str(symbol).strip().upper().replace("-", ".")


def file_batch(reader):
    return reader.iter_batches(batch_size=65536) if isinstance(reader, pq.ParquetFile) else reader


def write_filtered(reader, predicate, path):
    schema = reader.schema_arrow if isinstance(reader, pq.ParquetFile) else reader.schema
    n = 0
    with pq.ParquetWriter(path, schema, compression="zstd") as out:
        for batch in file_batch(reader):
            selected = pa.Table.from_batches([batch]).filter(predicate(batch))
            if len(selected):
                out.write_table(selected)
                n += len(selected)
    return n


def stage(read, ciks, start, end, out):
    if out.exists():
        return json.loads((out / "counts.json").read_text())
    with TemporaryDirectory(dir=out.parent) as temp:
        tmp = Path(temp)
        def wanted(b):
            rows = zip(*(b.column(k).to_pylist() for k in ("cik", "form", "filed")))
            return pa.array([str(c).lstrip("0") in ciks and str(f).removesuffix("/A") in FORMS
                             and start <= str(d) <= end for c, f, d in rows], type=pa.bool_())
        n = write_filtered(read("sub"), wanted, tmp / "filings.parquet")
        ids = pq.read_table(tmp / "filings.parquet", columns=["adsh"])["adsh"]
        def presented(b):
            return pc.and_(pc.is_in(b.column("adsh"), value_set=ids),
                           pc.is_in(b.column("stmt"), value_set=pa.array(sorted(STATEMENTS))))
        lines = write_filtered(read("pre"), presented, tmp / "presentation.parquet")
        # Preserve units, dimensions, comparative periods and restatements as filed.
        # Link facts to specific statement lines by (adsh,tag,version).
        facts = write_filtered(read("num"), lambda b: pc.is_in(b.column("adsh"), value_set=ids),
                               tmp / "numbers.parquet")
        counts = dict(filings=n, statement_lines=lines, numeric_facts=facts)
        if n and not (facts and lines):
            raise ValueError(f"Incomplete financial tables: {counts}")
        (tmp / "counts.json").write_text(json.dumps(counts))
        tmp.rename(out)
    return counts


def read_tsv(zipfile, name):
    member = next(n for n in zipfile.namelist() if n.split("/")[-1].lower() == name + ".tsv")
    with zipfile.open(member) as f:
        names = f.readline().decode("utf-8-sig").strip().split("\t")
    return csv_reader.open_csv(zipfile.open(member),
        read_options=csv_reader.ReadOptions(block_size=8*1024*1024),
        parse_options=csv_reader.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=csv_reader.ConvertOptions(column_types={s: pa.string() for s in names}))


INDEX_URL = "https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets"


def archives(html, start, end):
    """Select the monthly and consolidated quarterly files actually published by the SEC."""
    files = {}
    for link in BeautifulSoup(html, "html.parser").select("a[href]"):
        label = link.get_text(" ", strip=True).upper()
        match = re.fullmatch(r"(\d{4})\s+(Q[1-4]|0[1-9]|1[0-2])", label)
        if not match or not link["href"].lower().endswith(".zip"):
            continue
        year, period = int(match[1]), match[2]
        last = int(period[1:])*3 if period.startswith("Q") else int(period)
        first = last - 2 if period.startswith("Q") else last
        lo, hi = date(year,first,1), date(year,last,monthrange(year,last)[1])
        if lo <= end and hi >= start:
            files[lo] = (hi, label.replace(" ", "_"), urljoin(INDEX_URL, link["href"]))
    cursor = start
    for lo, (hi, name, url) in sorted(files.items()):
        if lo > cursor:
            raise ValueError(f"SEC index has no archive covering {cursor}")
        if hi >= cursor:
            yield name, url
            cursor = date.fromordinal(hi.toordinal()+1)
    if cursor <= end:
        raise ValueError(f"SEC index has no archive covering {cursor}")


def collect_sec(issuers, start, end, out, contact):
    """Collect SEC filings and output a unified PIT SQLite database, cleaning .work on success."""
    from quant_bench.collect import cleanup_work
    from quant_bench.data.snapshot.financials import build as build_financials_sqlite

    if end < start or not issuers:
        raise ValueError("expected issuers and start <= end")
    out = Path(out).resolve()
    output_sqlite = out if out.suffix == ".sqlite" else out / "financials_us.sqlite"
    work = output_sqlite.parent / ".work"
    work.mkdir(parents=True, exist_ok=True)
    matched = {norms(symbol): {str(int(cik)): []} for symbol, cik in issuers.items()}
    ciks = {cik for values in matched.values() for cik in values}
    request = dict(start=str(start), end=str(end), matched=matched)
    mapping = work / "mapping.json"
    if mapping.exists() and json.loads(mapping.read_text()) != request:
        raise ValueError("work directory already contains a different issuer set or period")
    mapping.write_text(json.dumps(request, sort_keys=True))
    periods = work / "periods"
    periods.mkdir(exist_ok=True)
    with requests.Session() as session:
        session.headers["User-Agent"] = contact
        index = session.get(INDEX_URL, timeout=(10, 60))
        index.raise_for_status()
        for period, url in archives(index.text, start, end):
            archive = download(session, url, work / "raw" / (period + ".zip"))
            with ZipFile(archive) as z:
                stage(lambda table: read_tsv(z, table), ciks, start.strftime("%Y%m%d"),
                      end.strftime("%Y%m%d"), periods / period)
            print(period, flush=True)
    build_financials_sqlite(cn=None, us=work, output=output_sqlite)
    cleanup_work(work, output_sqlite)
    return output_sqlite

# === Tushare ===
"""Stage the default historical fields of Tushare's A-share financial statements."""
import argparse
import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import re

import requests

from quant_bench.data.online import data_proxy_env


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


def collect_tushare(symbols, start, end, out):
    from quant_bench.collect import cleanup_work
    from quant_bench.data.snapshot.financials import build as build_financials_sqlite

    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise ValueError("TUSHARE_TOKEN is required for the tushare source")
    os.environ.update(data_proxy_env())
    if end < start:
        raise ValueError("end precedes start")
    symbols = sorted({s.upper() for s in symbols})
    if not symbols or any(not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", s) for s in symbols):
        raise ValueError("expected Tushare stock codes such as 600000.SH")
    out = Path(out).resolve()
    output_sqlite = out if out.suffix == ".sqlite" else out / "financials_cn.sqlite"
    work = output_sqlite.parent / ".work"
    work.mkdir(parents=True, exist_ok=True)
    staging = work / "staging.sqlite"
    with closing(sqlite3.connect(staging)) as db, requests.Session() as session:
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
    build_financials_sqlite(cn=staging, us=None, output=output_sqlite)
    cleanup_work(work, output_sqlite)
    return output_sqlite
