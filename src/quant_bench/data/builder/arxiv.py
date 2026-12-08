"""Fetch specific arXiv first versions. No live requests from the evaluator."""

import csv
import gzip
import logging
import os
import re
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from threading import Lock, local
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

ID = re.compile(r"(?:[a-zA-Z][a-zA-Z.-]*/\d{7}|\d{4}\.\d{4,5})")
HOST = "https://export.arxiv.org"
PDF_HOST = "https://arxiv.org"
PDF_INTERVAL = 15  # arxiv.org/robots.txt, User-agent: *
LOG = logging.getLogger("papers")
PILOT_SIZE = 100
RETRIES = 3


def inventory(path):
    """Sample a fixed cross section of years, using each category when present."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    papers = {}
    for r in rows:
        key = r["arXiv编号"]
        if not ID.fullmatch(key) or key in papers:
            raise ValueError(f"invalid or duplicate arXiv id: {key}")
        papers[key] = (int(r["初版提交日UTC"][:4]), r["首个命中核心分类"])
    if not papers:
        raise ValueError("empty arXiv inventory")
    ids = sorted(papers, key=lambda k: (papers[k][0], k))
    sample = {}
    for col in (0, 1):
        for label in sorted({v[col] for v in papers.values()}):
            group = [k for k in ids if papers[k][col] == label]
            sample[group[len(group) // 2]] = None
    for i in range(PILOT_SIZE):
        sample[ids[(i * len(ids)) // PILOT_SIZE]] = None
    pilot = sorted(list(sample)[:PILOT_SIZE], key=lambda k: (papers[k][0], k))
    # Interleave old and recent papers so both routes start immediately.
    order = []
    while pilot:
        order.append(pilot.pop())
        if pilot:
            order.append(pilot.pop(0))
    used = set(order)
    return [(k, *papers[k], k in used) for k in order + [k for k in ids if k not in used]]


def visible_from(key):
    # arXiv assigns an identifier in the month of first announcement, not submission.
    digits = key.split("/")[-1]
    yy, month = int(digits[:2]), int(digits[2:4])
    year = (1900 if yy >= 91 else 2000) + yy
    if not 1 <= month <= 12:
        raise ValueError("invalid announcement month")
    return datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=ZoneInfo("America/New_York")).isoformat()


def write_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_bytes(data)
    os.replace(temp, path)


def file_path(root, key, year, suffix):
    group = "markdown" if suffix == ".md" else "raw"
    return root / group / str(year) / (key.replace("/", "_") + "v1" + suffix)


def metadata(raw, key):
    soup = BeautifulSoup(raw, "lxml", from_encoding="utf-8")
    label = soup.select_one(".submission-history strong")
    version = key + "v1"
    if (
        not soup.title
        or not soup.title.get_text(strip=True).startswith("[" + version + "]")
        or not label
        or label.find("a")
        or label.get_text(strip=True) != "[v1]"
    ):
        raise ValueError("unverified arXiv first version")
    for node in soup.select("h1.title .descriptor, blockquote.abstract .descriptor"):
        node.decompose()
    title, abstract = soup.select_one("h1.title"), soup.select_one("blockquote.abstract")
    if not title or not abstract:
        raise ValueError("missing title or abstract")
    return dict(
        title=title.get_text(" ", strip=True),
        abstract=abstract.get_text(" ", strip=True),
        authors=[a.get_text(" ", strip=True) for a in soup.select(".authors a")],
        source="arxiv",
        version=version,
        url="https://arxiv.org/abs/" + version,
        available_at=visible_from(key),
    )


def retry_delay(response, attempt):
    value = response.headers.get("Retry-After") if response is not None else None
    if value:
        try:
            return max(
                3, int(value) if value.isdigit() else parsedate_to_datetime(value).timestamp() - time.time()
            )
        except (ValueError, TypeError, OverflowError):
            pass
    return (30 if response is not None and response.status_code == 429 else 3) * (2**attempt)


class Archive:
    """Per-worker connections with a shared start-rate limit, including retries."""

    def __init__(self, root, interval=3):
        self.root = root
        self.interval = max(3, interval)
        self._worker = local()
        self.lock = Lock()
        self.next_request = 0
        self.next_pdf = 0

    @property
    def session(self):
        if not hasattr(self._worker, "session"):
            session = requests.Session()
            session.headers["User-Agent"] = "QuantBench/1.0 (academic paper archive)"
            self._worker.session = session
        return self._worker.session

    def _start(self, pdf):
        while True:
            with self.lock:
                now = time.monotonic()
                wait = max(self.next_request, self.next_pdf if pdf else 0) - now
                if wait <= 0:
                    self.next_request = now + self.interval
                    if pdf:
                        self.next_pdf = now + PDF_INTERVAL
                    return now
            # A waiting PDF must not prevent metadata or HTML requests.
            time.sleep(wait)

    def request(self, kind, key):
        pdf = kind == "pdf"
        host = PDF_HOST if pdf else HOST
        url = f"{host}/{kind}/{key}v1"
        for attempt in range(RETRIES + 1):
            response = None
            started = self._start(pdf)
            try:
                response = self.session.get(url, timeout=(10, 60 if pdf else 25), allow_redirects=False)
                status = response.status_code
                LOG.info(
                    "download %s %s %s status=%s bytes=%d seconds=%.3f",
                    key,
                    kind,
                    host,
                    status,
                    len(response.content),
                    time.monotonic() - started,
                )
                if status == 404 and kind == "html":
                    return None
                if status == 200:
                    return response.content
                if status == 403:
                    raise RuntimeError(f"{host} denied access; collection paused")
                error = f"HTTP {status}"
                if status not in (408, 429) and status < 500:
                    raise ValueError(f"{kind} {error}")
            except requests.RequestException as exc:
                error = type(exc).__name__
            delay = retry_delay(response, attempt)
            if response is not None and response.status_code == 429:
                with self.lock:
                    self.next_request = max(self.next_request, time.monotonic() + delay)
            if attempt == RETRIES:
                raise ValueError(f"{kind} {error}")
            LOG.warning("%s %s retry %s: %s, delay %.1fs", key, kind, attempt + 1, error, delay)
            if response is None or response.status_code != 429:
                time.sleep(delay)

    def fetch(self, key, year):
        def local(ext):
            return file_path(self.root, key, year, ext)

        abs_path = local(".abs.html.gz")
        if not abs_path.exists():
            raw = self.request("abs", key)
            metadata(raw, key)
            write_file(abs_path, gzip.compress(raw, mtime=0))
        else:
            metadata(gzip.decompress(abs_path.read_bytes()), key)
        html, pdf = local(".html.gz"), local(".pdf")
        if not html.exists() and not pdf.exists() and not local(".nohtml").exists():
            try:
                raw = self.request("html", key)
            except ValueError as exc:
                if "429" in str(exc) or "403" in str(exc):
                    raise
                # Conversion is best-effort; fetch the exact PDF if HTML remains unavailable.
                raw = None
                write_file(local(".nohtml"), str(exc).encode())
            if raw is None and not local(".nohtml").exists():
                write_file(local(".nohtml"), b"404\n")
            elif raw is not None:
                write_file(html, gzip.compress(raw, mtime=0))
        reason = "HTML unavailable"
        if html.exists():
            try:
                text = html_markdown(gzip.decompress(html.read_bytes()), key)
            except ValueError as exc:
                reason = str(exc)
            else:
                write_file(local(".md"), text.encode())
                return "html", ""
        if not pdf.exists():
            raw = self.request("pdf", key)
            if not raw.startswith(b"%PDF-") or b"%%EOF" not in raw[-4096:]:
                raise ValueError("invalid PDF")
            write_file(pdf, raw)
        return "pdf", reason


def html_markdown(raw, key):
    from bs4 import NavigableString

    soup = BeautifulSoup(raw, "lxml", from_encoding="utf-8")
    article = soup.select_one("article.ltx_document") or soup.select_one("article")
    if (
        not article
        or not article.select_one("h1, .ltx_title")
        or not article.select_one("section, .ltx_section")
    ):
        raise ValueError("HTML incomplete structure")
    canonical = soup.select_one('link[rel="canonical"]')
    if (
        canonical
        and "/html/" in canonical.get("href", "")
        and not canonical["href"].endswith("/" + key + "v1")
    ):
        raise ValueError("HTML version mismatch")
    for item in article.select(
        "script, style, nav, noscript, .ltx_page_header, .ltx_page_footer, .ltx_role_footnotemark"
    ):
        item.decompose()
    for math in article.find_all("math"):
        alt = math.get("alttext") or math.find("annotation", encoding="application/x-tex")
        tex = (alt if isinstance(alt, str) else alt.get_text() if alt else "").strip()
        if not tex:
            raise ValueError("HTML formula lacks LaTeX")
        delim = "$$" if math.get("display") == "block" else "$"
        math.replace_with(NavigableString(delim + tex + delim))
    if article.select_one(".ltx_ERROR, .ltx_error, .ltx_missing, merror"):
        raise ValueError("HTML conversion error")
    for table in article.find_all("table"):
        if "ltx_tabular" not in table.get("class", []):
            continue
        rows = [
            [
                c.get_text(" ", strip=True).replace("|", r"\|")
                for c in tr.find_all(["th", "td"], recursive=False)
            ]
            for tr in table.find_all("tr")
        ]
        rows = [r for r in rows if r]
        if rows:
            width = max(map(len, rows))
            rows.insert(1, ["---"] * width)
            table.replace_with(
                "\n\n"
                + "\n".join("| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows)
                + "\n\n"
            )
    for elem in article.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        elem.insert_before("\n\n" + "#" * int(elem.name[1:]) + " ")
        elem.insert_after("\n\n")
    for elem in article.select(
        "p, li, figcaption, blockquote, .ltx_equation, .ltx_equationgroup, .ltx_bibitem"
    ):
        elem.insert_before("\n\n")
        elem.insert_after("\n\n")
    text = article.get_text()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    if len(text) < 1000 or text.count("\ufffd") > 5:
        raise ValueError("HTML empty or garbled")
    return text
