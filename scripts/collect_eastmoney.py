"""Serial Eastmoney news collector. Writes staging data only, never a published library."""
import argparse
import csv
import fcntl
import json
import logging
import os
import re
import sqlite3
import time
import zlib
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from bs4 import BeautifulSoup

DAY = timedelta(days=1)
SECOND = timedelta(seconds=1)
SEARCH = "https://search-api-web.eastmoney.com/search/jsonp"
DETAIL = "https://newsinfo.eastmoney.com/kuaixun/v2/api/content/getnews"
KIND = "cmsArticleWeb"


def query_terms(snapshot, work):
    import pandas as pd

    coverage = json.loads((snapshot / "manifest.json").read_text())["coverage"]
    first, last = (date.fromisoformat(coverage[k]) for k in ("first_date", "last_date"))
    meta = pd.read_parquet(snapshot / "market/stock_meta_pit.parquet")
    pool = meta.groupby("symbol").agg({"list_date": "min", "delist_date": "max"})
    names = {}
    for r in pd.read_parquet(work / "namechange.parquet").itertuples():
        sym = r.ts_code[-2:].lower() + r.ts_code[:6]
        if sym not in pool.index or pd.isna(r.start_date) or pd.isna(r.name):
            continue
        start = date.fromisoformat(r.start_date)
        end = last if pd.isna(r.end_date) else date.fromisoformat(r.end_date)
        # SZSE switched both the ticker and name on 2025-02-17.
        if sym == "sz302132" and start < date(2025, 2, 17):
            sym = "sz300114"
        # April was the proposal. The exchange change took effect on August 17.
        if sym == "sh600388" and r.name == "紫金龙净" and start == date(2026, 4, 22):
            continue
        names.setdefault(sym, []).append((start, end, r.name.strip()))
    names.setdefault("sh689009", []).append((date(2020, 10, 29), date(2021, 4, 18), "九号公司-UWD"))
    for sym, r in pool.iterrows():
        lo = max(first, r.list_date) if pd.notna(r.list_date) else first
        hi = min(last, r.delist_date - DAY) if pd.notna(r.delist_date) else last
        if sym == "sz302132":
            lo = max(lo, date(2025, 2, 17))
        if hi < lo:
            continue
        yield sym, "code", sym[2:], lo, hi
        cursor = lo
        for begin, end, name in sorted(names.get(sym, [])):
            begin, end = max(begin, lo), min(end, hi)
            if begin > end:
                continue
            if begin != cursor:
                raise ValueError(f"Check alias dates for {sym}: expected {cursor}, got {begin} ({name})")
            yield sym, "name", name, begin, end
            cursor = end + DAY
        if cursor != hi + DAY:
            raise ValueError(f"Missing name for {sym} at {cursor}")


def windows(terms, priority):
    # Start with a small matched period in the benchmark, then rotate through stocks.
    jobs = []
    for sym, kind, term, start, end in terms:
        while start <= end:
            stop = min(end, date(start.year, 6 if start.month <= 6 else 12,
                                 30 if start.month <= 6 else 31))
            if start.year == 2024 and start.month == 7 and sym in priority:
                stop = min(stop, date(2024, 7, 31))
            rank = (sym not in priority, not (start.year == 2024 and start.month == 7),
                    start, sym, kind)
            jobs.append((rank, (sym, kind, term, f"{start} 00:00:00", f"{stop} 23:59:59")))
            start = stop + DAY
    return [job for _, job in sorted(jobs)]


def init(db, work, snapshot, priority):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS jobs (
        id INTEGER PRIMARY KEY, symbol TEXT, kind TEXT, term TEXT, lo TEXT, hi TEXT,
        status TEXT DEFAULT 'pending', hits INTEGER, error TEXT,
        UNIQUE(symbol,kind,term,lo,hi));
    CREATE INDEX IF NOT EXISTS jobs_wait ON jobs(status,id);
    CREATE TABLE IF NOT EXISTS articles (
        newsid TEXT PRIMARY KEY, published TEXT NOT NULL, title TEXT, url TEXT, source TEXT,
        snippet TEXT, status TEXT DEFAULT 'pending', error TEXT, body_zlib BLOB,
        raw_html_zlib BLOB, fetched TEXT);
    CREATE INDEX IF NOT EXISTS articles_wait ON articles(status);
    CREATE TABLE IF NOT EXISTS matches (
        symbol TEXT, newsid TEXT, kind TEXT, term TEXT,
        PRIMARY KEY(symbol,newsid,kind,term)) WITHOUT ROWID;
    """)
    if db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone():
        return
    terms = list(query_terms(snapshot, work))
    with (work / "terms.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "kind", "term", "first_date", "last_date"])
        w.writerows(terms)
    with db:
        db.executemany("INSERT INTO jobs(symbol,kind,term,lo,hi) VALUES(?,?,?,?,?)",
                       windows(terms, priority))
    logging.info("Planned %d symbols and %d search terms", len({t[0] for t in terms}), len(terms))


def clean(value):
    return re.sub(r"</?em>", "", str(value or ""), flags=re.I).strip()


class Eastmoney:
    def __init__(self, interval):
        self.interval = interval
        self.next_at = 0
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0 Safari/537.36",
            "Referer": "https://so.eastmoney.com/",
        })

    def get(self, url, params):
        for attempt in range(4):
            time.sleep(max(0, self.next_at - time.monotonic()))
            self.next_at = time.monotonic() + self.interval
            try:
                r = self.session.get(url, params=params, timeout=(8, 25))
                if r.status_code in (403, 429):
                    wait = r.headers.get("Retry-After", "")
                    self.next_at = time.monotonic() + max(120 * (2**attempt), int(wait) if wait.isdigit() else 0)
                r.raise_for_status()
                if url == SEARCH:
                    data = json.loads(r.text[r.text.index("{"):r.text.rindex("}") + 1])
                    if data.get("code") != 0 or KIND not in (data.get("result") or {}):
                        raise ValueError("unexpected search response")
                    return data
                return r.json()
            except (requests.RequestException, ValueError) as exc:
                if attempt == 3:
                    raise RuntimeError(f"request failed: {type(exc).__name__}, HTTP {getattr(getattr(exc, 'response', None), 'status_code', '')}") from None
                time.sleep(4 * (2**attempt))

    def page(self, term, lo, hi, page):
        opts = dict(searchScope="default", sort="time", pageIndex=page, pageSize=100,
                    preTag="<em>", postTag="</em>", startTime=lo, endTime=hi, sortOrder=2)
        args = dict(uid="", keyword=term, type=[KIND], client="web", clientType="web",
                    clientVersion="curr", param={KIND: opts})
        data = self.get(SEARCH, {"cb": "jQuery", "param": json.dumps(args, ensure_ascii=False)})
        return int(data["hitsTotal"]), data["result"][KIND] or []

    def search(self, term, lo, hi):
        total, rows = self.page(term, lo, hi, 1)
        if total >= 1000:
            return None
        for page in range(2, (total + 99) // 100 + 1):
            n, more = self.page(term, lo, hi, page)
            if n != total:
                return None
            rows.extend(more)
        unique = {str(a["code"]): a for a in rows if lo <= a["date"] <= hi}
        return unique if len(unique) == total else None

    def detail(self, newsid, published):
        data = self.get(DETAIL, {"newsid": newsid, "newstype": "1"})
        news = data.get("news") or {}
        if str(news.get("newsid")) != newsid or news.get("showtime") != published:
            raise ValueError("detail id or publication time mismatch")
        if "em" in (news.get("blockClients") or []):
            raise ValueError("restricted article")
        raw = news.get("body") or ""
        text = BeautifulSoup(raw, "lxml").get_text("\n", strip=True)
        if not text:
            raise ValueError("empty article")
        return (clean(news.get("title")), clean(news.get("source")),
                zlib.compress(text.encode()), zlib.compress(raw.encode()))


def collect_window(db, client, job):
    key, symbol, kind, term, lo, hi = job
    found = client.search(term, lo, hi)
    with db:
        if found is None:
            start, end = datetime.fromisoformat(lo), datetime.fromisoformat(hi)
            if end - start < timedelta(hours=1):
                raise ValueError("incomplete or inconsistent result at minimum interval")
            boundary = start + SECOND * (int((end - start).total_seconds()) // 2 + 1)
            if (end.date() - start.date()).days >= 1:
                boundary = datetime.combine(start.date() + DAY * (((end.date() - start.date()).days + 1) // 2), datetime.min.time())
            new_id = min(0, db.execute("SELECT min(id) FROM jobs").fetchone()[0]) - 2
            db.executemany("INSERT INTO jobs(id,symbol,kind,term,lo,hi) VALUES(?,?,?,?,?,?)", [
                (new_id, symbol, kind, term, lo, str(boundary - SECOND)),
                (new_id + 1, symbol, kind, term, str(boundary), hi)])
            db.execute("UPDATE jobs SET status='split' WHERE id=?", (key,))
            return None
        inserted = db.executemany("""
            INSERT INTO articles(newsid,published,title,url,source,snippet) VALUES(?,?,?,?,?,?)
            ON CONFLICT(newsid) DO NOTHING""",
            ((nid, row["date"], clean(row["title"]), row.get("url"), clean(row.get("mediaName")),
              clean(row.get("content"))) for nid, row in found.items())).rowcount
        db.executemany("INSERT OR IGNORE INTO matches VALUES(?,?,?,?)",
                       ((symbol, nid, kind, term) for nid in found))
        db.execute("UPDATE jobs SET status='done', hits=? WHERE id=?", (len(found), key))
        return len(found), inserted


def collect_body(db, client, nid, published):
    data = client.detail(nid, published)
    with db:
        db.execute("""UPDATE articles SET title=coalesce(nullif(?,''),title),
            source=coalesce(nullif(?,''),source),body_zlib=?,raw_html_zlib=?,
            fetched=datetime('now'),status='done',error=NULL WHERE newsid=?""", (*data, nid))


def run(db, client, work):
    from collections import Counter
    jobs = Counter(dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status")))
    articles = Counter(dict(db.execute("SELECT status,count(*) FROM articles GROUP BY status")))
    hits = db.execute("SELECT coalesce(sum(hits),0) FROM jobs").fetchone()[0]
    failures = 0

    def status():
        data = dict(updated=datetime.now().isoformat(timespec="seconds"), windows=dict(jobs),
                    hits=hits, unique_articles=sum(articles.values()),
                    duplicate_hits=hits-sum(articles.values()), full_text=dict(articles))
        tmp = work / "status.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(work / "status.json")
        logging.info("%s", data)

    status()
    while jobs["pending"] or articles["pending"]:
        # Interleave discovery with retrieval. Never enqueue a second download for one news ID.
        for _ in range(2):
            job = db.execute("""SELECT id,symbol,kind,term,lo,hi FROM jobs
                               WHERE status='pending' ORDER BY id LIMIT 1""").fetchone()
            if not job:
                break
            try:
                result = collect_window(db, client, job)
                if result is None:
                    jobs["split"] += 1
                    jobs["pending"] += 2
                else:
                    count, added = result
                    hits += count
                    articles["pending"] += added
                    jobs["done"] += 1
                failures = 0
            except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                logging.warning("window %s: %s", job, exc)
                with db:
                    db.execute("UPDATE jobs SET status='failed',error=? WHERE id=?", (str(exc), job[0]))
                jobs["failed"] += 1
                failures += 1
            jobs["pending"] -= 1
            if failures >= 4:
                status()
                time.sleep(600)
                failures = 0
        if job:
            status()
        queue = db.execute("""SELECT newsid,published FROM articles WHERE status='pending'
                            ORDER BY rowid LIMIT 20""").fetchall()
        for nid, published in queue:
            try:
                collect_body(db, client, nid, published)
                articles["done"] += 1
                failures = 0
            except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                logging.warning("article %s: %s", nid, exc)
                with db:
                    db.execute("UPDATE articles SET status='failed',error=? WHERE newsid=?", (str(exc), nid))
                articles["failed"] += 1
                failures += 1
            articles["pending"] -= 1
            if failures >= 4:
                status()
                time.sleep(600)
                failures = 0
        status()
    logging.info("Finished. Inspect failures before publication.")


def main():
    from quant_bench.data.akshare_skill import data_proxy_env
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--priority-task", type=Path)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    os.environ.update(data_proxy_env())
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    priority = set(yaml.safe_load(args.priority_task.read_text())["universe"]) if args.priority_task else set()
    with (work / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(work / "progress.sqlite", timeout=60)
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA cache_size=-8192")
        init(db, work, args.snapshot, priority)
        if args.retry_failed:
            with db:
                for table in ("jobs", "articles"):
                    db.execute(f"UPDATE {table} SET status='pending',error=NULL WHERE status='failed'")
        run(db, Eastmoney(max(1, args.interval)), work)
        db.close()


if __name__ == "__main__":
    main()

