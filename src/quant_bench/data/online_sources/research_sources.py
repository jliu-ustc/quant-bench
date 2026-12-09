"""Online evidence for the version visible at a benchmark cutoff."""
import io
import resource
import json
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

from .search_papers_by_arxiv import search_papers_by_arxiv
from .search_papers_by_openreview import OpenReviewAuthError, search_papers_by_openreview
from .search_papers_by_semantic_scholar import search_papers_by_semantic_scholar

PAPERS = {"arxiv": search_papers_by_arxiv, "openreview": search_papers_by_openreview,
          "semantic_scholar": search_papers_by_semantic_scholar}
ARXIV_ID = re.compile(r"(\d{2})(0[1-9]|1[0-2])\.\d{4,5}")
GITHUB_QUERY = re.compile(r"([\w.-]+/[\w.-]+) ([\w./+-]+)", re.ASCII)
SHA = re.compile(r"[0-9a-f]{40}")


def fetch(url, **params):
    response = requests.get(url, params=params, timeout=(5, 12))
    response.raise_for_status()
    return response


@lru_cache(maxsize=16)
def announced(category, month):
    # The monthly announcement list is historical evidence for v1. Submission
    # timestamps alone do not establish when moderation and announcement ended.
    page = fetch(f"https://arxiv.org/list/{category}/{month}", show=2000)
    soup = BeautifulSoup(page.content, "html.parser")
    return {a.get("href") for a in soup.select("dt a[href]")}


def arxiv_record(identifier, cutoff):
    match = ARXIV_ID.fullmatch(identifier or "")
    if not match:
        return None
    year, month = 2000 + int(match[1]), int(match[2])
    visible = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=ZoneInfo("America/New_York"))
    if visible > cutoff:
        return None
    version = identifier + "v1"
    page = fetch("https://arxiv.org/abs/" + version)
    soup = BeautifulSoup(page.content, "html.parser")
    subject = soup.select_one(".primary-subject")
    title = soup.select_one("h1.title")
    abstract = soup.select_one("blockquote.abstract")
    version_label = soup.select_one(".submission-history strong")
    if not all((subject, title, abstract, version_label)):
        return None
    # Version-specific arXiv pages mark which version's metadata is displayed.
    if (page.url != "https://arxiv.org/abs/" + version or version_label.find("a")
            or version_label.get_text(strip=True) != "[v1]"):
        return None
    category = re.search(r"\(([a-zA-Z.-]+)\)$", subject.get_text(strip=True))
    if not category or "/abs/" + identifier not in announced(category[1], f"{year}-{month:02}"):
        return None
    for field in (title, abstract):
        descriptor = field.select_one(".descriptor")
        if descriptor:
            descriptor.decompose()
    return dict(title=title.get_text(" ", strip=True), abstract=abstract.get_text(" ", strip=True),
                version=version, available_at=visible.isoformat(), arxiv_id=identifier,
                evidence=f"https://arxiv.org/list/{category[1]}/{year}-{month:02}",
                authors=[a.get_text(strip=True) for a in soup.select(".authors a")])


def openreview_record(row, cutoff):
    timestamps = (row.get("online_ms"), row.get("modified_ms"))
    if not row.get("public") or not all(type(t) is int and t > 0 for t in timestamps):
        return None
    if not row.get("url", "").startswith("https://openreview.net/forum?id="):
        return None
    visible = datetime.fromtimestamp(max(timestamps) / 1000, timezone.utc)
    if visible <= cutoff and row.get("title") and row.get("abstract"):
        return dict(title=row["title"], abstract=row["abstract"], authors=row["authors"],
                    version=f"{row['url']}@{timestamps[1]}", available_at=visible.isoformat())


def github_record(query, cutoff):
    # Resolve the public origin as seen by Software Heritage, then read GitHub
    # at the witnessed commit. Git author dates and movable tags cannot do this.
    match = GITHUB_QUERY.fullmatch(query)
    if not match:
        return []
    repo, path = match.groups()
    if any(part in {"", ".", ".."} for part in (repo + "/" + path).split("/")):
        return []
    api = "https://archive.softwareheritage.org/api/1"
    origin = f"https://github.com/{repo}"
    before = None
    for _ in range(10):
        params = {"per_page": 100}
        if before is not None:
            params["last_visit"] = before
        visits = fetch(f"{api}/origin/{origin}/visits/", **params).json()
        eligible = [v for v in visits if v["origin"] == origin and v["status"] == "full"
                    and SHA.fullmatch(v.get("snapshot") or "") and datetime.fromisoformat(v["date"]) <= cutoff]
        if eligible:
            visit = max(eligible, key=lambda v: v["date"])
            break
        if len(visits) < 100 or before == visits[-1]["visit"]:
            return []
        before = visits[-1]["visit"]
    else:
        raise ValueError("archive pagination budget exceeded")
    url = f"{api}/snapshot/{visit['snapshot']}/"
    branch = "HEAD"
    for _ in range(3):
        branches = fetch(url, branches_from=branch, branches_count=1).json()["branches"]
        entry = branches.get(branch)
        if not entry:
            return []
        branch = entry["target"]
        if entry["target_type"] == "revision" and SHA.fullmatch(branch):
            break
        if entry["target_type"] != "alias":
            return []
    else:
        return []
    r = requests.get(f"https://raw.githubusercontent.com/{repo}/{branch}/{quote(path)}",
                     stream=True, timeout=(5, 12), allow_redirects=False)
    with r:
        if r.status_code == 404:
            return []
        r.raise_for_status()
        if r.status_code != 200:
            raise ValueError("unexpected code response")
        content = bytearray()
        for block in r.iter_content(16384):
            content.extend(block)
            if len(content) > 256 * 1024:
                raise ValueError("code file too large")
    return [dict(title=f"{repo}/{path}", version=branch, url=f"https://raw.githubusercontent.com/{repo}/{branch}/{quote(path)}", available_at=visit["date"],
                 evidence=visit["snapshot"], abstract=content.decode("utf-8"), source="github")]


def collect(source, query, cutoff, *, start_year=1991, limit=8):
    if source == "cninfo_announcements":
        from .web_research import announcements
        return announcements(query, cutoff)
    if source == "cninfo_pdf":
        from .web_research import download_pdf
        return download_pdf(query), "ok"
    if source in {"duckduckgo", "akshare_news", "akshare_reports", "alternative_news_cctv"}:
        from .web_research import web_records
        return web_records(source, query, cutoff)
    if source == "github":
        return github_record(query, cutoff), "ok"
    direct = source == "arxiv" and ARXIV_ID.fullmatch(query)
    status = "ok"
    if source == "openreview":
        try:
            rows, status = PAPERS[source](query, start_year, cutoff.year, limit, cutoff=cutoff)
        except OpenReviewAuthError:
            return [], "auth_unavailable"
    else:
        rows = [{"arxiv_id": query}] if direct else PAPERS[source](query, start_year, cutoff.year, limit)
    documents = []
    failed = False
    for row in rows:
        try:
            record = (openreview_record(row, cutoff) if source == "openreview"
                      else arxiv_record(row.get("arxiv_id"), cutoff))
        except (requests.RequestException, ValueError):
            failed = True
            continue
        if record:
            historical_text = (record["title"] + " " + record["abstract"]).casefold()
            if direct or all(word in historical_text for word in query.casefold().split()):
                documents.append(dict(record, source=source))
    if failed:
        status = "partial" if documents else "unavailable"
    return documents, status


def paper_text(version):
    if not version.endswith("v1") or not ARXIV_ID.fullmatch(version[:-2]):
        raise ValueError("invalid paper version")
    url = "https://arxiv.org/pdf/" + version
    with requests.get(url, stream=True, timeout=(5, 12)) as response:
        response.raise_for_status()
        if response.url not in (url, url + ".pdf"):
            raise ValueError("unversioned redirect")
        data = io.BytesIO()
        for chunk in response.iter_content(65536):
            data.write(chunk)
            if data.tell() > 16 * 1024 * 1024:
                raise ValueError("PDF too large")
    return pdf_text(data)


def pdf_text(data):
    from pypdf import PdfReader
    reader = PdfReader(data)
    if len(reader.pages) > 300:
        raise ValueError("PDF too large")
    text = []
    length = 0
    for page in reader.pages:
        content = page.extract_text() or ""
        length += len(content)
        if length > 1_000_000:
            raise ValueError("PDF text too large")
        text.append(content)
    if not any(page.strip() for page in text):
        raise ValueError("PDF has no extractable text")
    return "\n".join(text)


if __name__ == "__main__":
    source, query, cutoff = json.load(sys.stdin)
    if source == "arxiv_pdf":
        resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
        print(json.dumps([paper_text(query), "ok"]))
    else:
        print(json.dumps(collect(source, query, datetime.fromisoformat(cutoff))))
