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
from akshare.alternative.alternative_news_cctv import _clean_content, _clean_title
from bs4 import BeautifulSoup

from quant_bench.data.market.akshare import data_proxy_env
from quant_bench.data.policy import SHANGHAI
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


def export(base, output, days):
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
    root = args.work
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
    export(args.base, args.output, paths)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, help="Optional existing news corpus")
    for key in ("output", "work"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("start", "end"):
        p.add_argument("--" + key, type=date.fromisoformat, required=True)
    p.add_argument("--retry", action="store_true", help="retry only previously missing articles and days")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ.update(data_proxy_env())
    with (args.work / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)
