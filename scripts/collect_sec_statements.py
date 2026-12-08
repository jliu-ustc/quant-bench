"""Stage SEC submissions and numeric statements for a historical US index universe."""
import argparse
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

from quant_bench.data.akshare_skill import data_proxy_env

REV = "10990903244941e14a354db9882057f32968a2a7"
BASE = f"https://huggingface.co/datasets/syncster-data/economic-data/resolve/{REV}/sec"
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


def collect(snapshot, out):
    market = snapshot / "market"
    pool = defaultdict(list)
    for r in pq.read_table(market / "universe_membership.parquet").to_pylist():
        pool[norms(r["symbol"])].append((r["start_date"], r["end_date"]))
    days = pq.read_table(market / "calendar.parquet", columns=["trade_date"])["trade_date"].to_pylist()
    start, end = min(days), max(days)
    quarters = [f"{y}q{q}" for y in range(start.year, end.year+1) for q in range(1,5)
                if date(y, 3*q-2, 1) <= end and f"{y}q{q}" <= "2026q3"]
    raw = out / "raw"
    dest = out / "periods"
    dest.mkdir(exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "QuantBench research (https://github.com/jliu-ustc/quant-bench)"
    def mirror(table, quarter):
        key = f"{table}/{quarter}.parquet"
        return download(session, f"{BASE}/{key}", raw / key)
    evidence = defaultdict(dict)
    for quarter in quarters:
        t = pq.read_table(mirror("insider_transactions/submission", quarter),
                          columns=["ISSUERCIK","ISSUERNAME","ISSUERTRADINGSYMBOL","FILING_DATE","ACCESSION_NUMBER"])
        for cik, name, ticker, day, acc in zip(*(t[k].to_pylist() for k in t.column_names)):
            s = norms(ticker)
            if s not in pool or not cik or not day:
                continue
            d = datetime.strptime(day,"%d-%b-%Y").date() if "-" in day and day[2:3]=="-" else date.fromisoformat(day)
            if any(a <= d <= b for a,b in pool[s]):
                evidence[s].setdefault(str(cik).lstrip("0"), (name,day,acc))
        print("mapping",quarter,len(evidence),flush=True)
    mapping = {s: v for s,v in evidence.items() if len(v)==1}
    ciks = {c for v in mapping.values() for c in v}
    meta = dict(start=str(start), end=str(end), source_revision=REV, pool=len(pool),
                mapped=len(mapping), matched=mapping, ambiguous={k:v for k,v in evidence.items() if len(v)>1},
                unmatched=sorted(pool.keys()-evidence.keys()))
    (out/"mapping.json").write_text(json.dumps(meta,indent=2))
    print("mapped",len(mapping),"of",len(pool),flush=True)
    issues = {}
    for q in quarters:
        def reader(table):
            return pq.ParquetFile(mirror("financial_statements/"+table,q))
        print(q,stage(reader,ciks,start.strftime("%Y%m%d"),end.strftime("%Y%m%d"),dest/q),flush=True)
    for m in ("2026_10","2026_11"):
        url = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/"+m+"_notes.zip"
        try:
            path = download(session,url,raw/(m+".zip"))
            with ZipFile(path) as z:
                print(m,stage(lambda t:read_tsv(z,t),ciks,start.strftime("%Y%m%d"),
                              end.strftime("%Y%m%d"),dest/m),flush=True)
        except requests.HTTPError as exc:
            issues[m] = f"HTTP {exc.response.status_code}"
    (out/"coverage.json").write_text(json.dumps(dict(periods=sorted(p.name for p in dest.iterdir()
        if (p/"counts.json").is_file()),missing_periods=issues,mapped=len(mapping),universe=len(pool)),indent=2))
    print("finished",issues,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    os.environ.update(data_proxy_env())
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"collect.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        collect(args.snapshot,args.output)
