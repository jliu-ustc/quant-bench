"""Offline news collectors (CCTV & Eastmoney)."""

# === CCTV ===
"""Serial CCTV backfill. Keep day-level checkpoints separate from frozen news releases."""
import argparse
import fcntl
import hashlib
import json
import logging
import os
import time
from datetime import date, datetime, time as clock, timedelta
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from quant_bench.data.online import data_proxy_env
from quant_bench.data.session import SHANGHAI
from quant_bench.data.snapshot.corpus import CorpusWriter, RESEARCH_SOURCES

LOG = logging.getLogger("cctv")


class Archive:
    def __init__(self):
        self.http = requests.Session()
        self.next_request = 0.0

    def page(self, url):
        for attempt in range(4):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 1.2
            try:
                response = self.http.get(url, timeout=(8, 20))
                response.raise_for_status()
                return BeautifulSoup(response.content, "lxml", from_encoding="utf-8")
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status in (403, 429):
                    hint = exc.response.headers.get("Retry-After", "")
                    delay = max(120, int(hint) if hint.isdigit() else 0)
                    self.next_request = time.monotonic() + delay
                if status in (404, 410) or attempt == 3:
                    raise
                time.sleep(3 * 2**attempt)


def links(page, day):
    result = {}
    for item in page.select("li"):
        # Newer pages link the same video twice, from its untitled cover and caption.
        link = item.select_one("a[href]")
        if not link:
            continue
        url = urljoin("https://tv.cctv.com/", link["href"]).replace("http://", "https://", 1)
        parts = urlsplit(url)
        if parts.hostname != "tv.cctv.com" or not parts.path.startswith(day.strftime("/%Y/%m/%d/VIDE")):
            continue
        if "《新闻联播》" in item.get_text(strip=True) and day.strftime("%Y%m%d") in item.get_text(strip=True):
            continue
        result[url] = item.get_text(strip=True)
    if not result:
        raise ValueError("no dated clips in daily index")
    return result


def clip(page):
    from akshare.alternative.alternative_news_cctv import _clean_content, _clean_title
    heading = page.find("h3") or page.select_one("div.tit")
    body = page.select_one("div.cnt_bd") or page.select_one("div.content_area")
    if not heading or not body:
        raise ValueError("missing article title or body")
    title, text = _clean_title(heading.text), _clean_content(body.text)
    if not title or not text:
        raise ValueError("empty title or body")
    return {"title": title, "text": text}


def collect(archive, day, path, retry):
    data = json.loads(path.read_text()) if path.exists() else {}
    if data and data["items"] and (not retry or all(
        miss["error"] in (404, 410) for miss in data["missing"].values()
    )):
        return data
    index = f"https://tv.cctv.com/lm/xwlb/day/{day:%Y%m%d}.shtml"
    items = data.get("items", {})
    missing = {}
    try:
        catalog = links(archive.page(index), day)
    except (requests.RequestException, ValueError) as exc:
        LOG.warning("%s index %s", day, type(exc).__name__)
        return None
    for url, label in catalog.items():
        if url in items:
            continue
        previous = data.get("missing", {}).get(url)
        if previous and previous["error"] in (404, 410):
            missing[url] = previous
            continue
        try:
            items[url] = clip(archive.page(url))
        except (requests.RequestException, ValueError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            missing[url] = {"label": label, "error": status or type(exc).__name__}
    data = dict(date=str(day), index=index, items=items, missing=missing)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
    return data


def export_cctv(base, output, days):
    if output.exists():
        raise FileExistsError(output)
    with CorpusWriter(output, fresh=True) as writer:
        if base:
            writer.copy_sources(base, RESEARCH_SOURCES["news"])
        for path in days:
            data = json.loads(path.read_text())
            day = date.fromisoformat(data["date"])
            stamp = datetime.combine(day, clock.max, SHANGHAI).isoformat()
            for url, item in data["items"].items():
                title, text = item["title"], item["text"]
                payload = json.dumps([day.strftime("%Y%m%d"), title, text], ensure_ascii=False)
                writer.upsert_document(
                    source="alternative_news_cctv", title=title, abstract=text, broadcast_date=str(day),
                    version="sha256:" + hashlib.sha256(payload.encode()).hexdigest(), available_at=stamp,
                    url=data["index"], evidence=url, mime="text/plain",
                )
        LOG.info("New release %s %s", output, writer.finalize())


def build(args):
    root = args.output.resolve().parent / ".work"
    (root / "days").mkdir(parents=True, exist_ok=True)
    archive = Archive()
    n = (args.end - args.start).days + 1
    if n <= 0 or (args.base is not None and not args.base.is_file()) or args.output.exists():
        raise ValueError("check date range, input database or existing output")
    paths, missing_days = [], []
    articles = gaps = 0
    for i in range(n):
        day = args.start + timedelta(days=i)
        path = root / "days" / f"{day}.json"
        result = collect(archive, day, path, args.retry)
        if result is None or not result["items"]:
            missing_days.append(str(day))
        else:
            paths.append(path)
            articles += len(result["items"])
        gaps += len(result["missing"]) if result else 0
        status = dict(through=str(day), days=len(paths), total_days=n, articles=articles,
                      missing_clips=gaps, missing_days=missing_days)
        temp = root / "status.tmp"
        temp.write_text(json.dumps(status, indent=2))
        temp.replace(root / "status.json")
        if i < 3 or (i + 1) % 20 == 0 or i == n-1:
            LOG.info("%s %d/%d days, %d articles, %d missing clips", day, len(paths), n, articles, gaps)
    if (missing_days or gaps) and not args.retry:
        args.retry = True
        return build(args)
    if missing_days:
        raise RuntimeError("days missing; inspect status.json and rerun with --retry")
    from quant_bench.collect import cleanup_work
    export_cctv(args.base, args.output, paths)
    cleanup_work(root, args.output)

# === Eastmoney ===
"""Serial Eastmoney news collector. Writes staging data only, never a published library."""
import argparse
import csv
import fcntl
import hashlib
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo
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


def query_terms(symbols, start, end, aliases=None):
    """Always search the stock code. Optionally search dated names supplied as CSV."""
    for symbol in sorted(set(symbols)):
        if not re.fullmatch(r"(?:sh|sz|bj)\d{6}", symbol):
            raise ValueError(f"invalid market-qualified stock code {symbol}")
        yield symbol, "code", symbol[2:], start, end
    if aliases:
        with aliases.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                lo = max(start, date.fromisoformat(row["start"]))
                hi = min(end, date.fromisoformat(row["end"])) if row["end"] else end
                if row["symbol"] in symbols and lo <= hi:
                    yield row["symbol"], "name", row["name"], lo, hi


def windows(terms):
    for symbol, kind, term, start, end in terms:
        while start <= end:
            boundary = date(start.year, 6, 30) if start.month <= 6 else date(start.year, 12, 31)
            stop = min(end, boundary)
            yield symbol, kind, term, f"{start} 00:00:00", f"{stop} 23:59:59"
            start = stop + DAY


def init(db, terms):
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
    with db:
        db.executemany("INSERT OR IGNORE INTO jobs(symbol,kind,term,lo,hi) VALUES(?,?,?,?,?)",
                       windows(terms))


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


def export_eastmoney(db, output, symbols, start, end):
    from quant_bench.data.snapshot.corpus import CorpusWriter
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = set(symbols)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "news.sqlite"
        with CorpusWriter(dest, fresh=True) as writer:
            rows = db.execute("""SELECT DISTINCT m.symbol,a.newsid,a.title,a.url,a.published,a.body_zlib
                                FROM articles a JOIN matches m USING(newsid)
                                WHERE a.status='done' AND substr(a.published,1,10) BETWEEN ? AND ?
                                ORDER BY a.published,a.newsid,m.symbol""",(str(start),str(end)))
            for symbol, nid, title, url, published, body in rows:
                if symbol not in selected:
                    continue
                raw = zlib.decompress(body)
                when = datetime.fromisoformat(published)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
                writer.upsert_document(source="akshare_news", symbol=symbol, title=title,
                                       abstract=raw.decode(), available_at=when.isoformat(), url=url,
                                       version="sha256:" + hashlib.sha256(raw).hexdigest(), evidence=nid)
            writer.finalize()
        os.link(dest, output)


def collect_eastmoney(args):
    from quant_bench.data.online import data_proxy_env
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    os.environ.update(data_proxy_env())
    work = args.output.resolve().parent / ".work"
    work.mkdir(exist_ok=True, parents=True)
    if args.end < args.start:
        raise ValueError("--end precedes --start")
    with (work / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(work / "progress.sqlite", timeout=60)
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA cache_size=-8192")
        init(db, query_terms(args.symbols, args.start, args.end, args.aliases))
        if args.retry_failed:
            with db:
                for table in ("jobs", "articles"):
                    db.execute(f"UPDATE {table} SET status='pending',error=NULL WHERE status='failed'")
        run(db, Eastmoney(max(1, args.interval)), work)
        if any(db.execute(f"SELECT 1 FROM {table} WHERE status='failed' LIMIT 1").fetchone() for table in ("jobs","articles")):
            raise RuntimeError("collection has failed requests; rerun with --retry-failed")
        export_eastmoney(db, args.output, args.symbols, args.start, args.end)
        db.close()
    from quant_bench.collect import cleanup_work
    cleanup_work(work, args.output)
