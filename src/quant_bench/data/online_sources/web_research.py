"""Dated news, original broker reports and publisher-dated search results."""
import hashlib
import io
import ipaddress
import json
import os
import re
import socket
import ssl
from datetime import date, datetime, time, timedelta, timezone
from urllib.parse import parse_qs, urldefrag, urljoin, urlsplit, urlunsplit

import requests
import urllib3
from bs4 import BeautifulSoup
from pypdf.errors import PyPdfError

from quant_bench.contracts import DataUnavailable
from quant_bench.data.online import OnlineSkill
from ..session import SHANGHAI
from .research_sources import arxiv_record, paper_text, pdf_text, ARXIV_ID

DDG = "https://html.duckduckgo.com/html/"
TIMEOUT = (8, 10)
MAX_BYTES = 16 * 1024 * 1024
MAX_TEXT = 250_000
AK_SOURCES = {"akshare_news": ("stock_news_em", "发布时间", "新闻链接"),
              "akshare_reports": ("stock_research_report_em", "日期", "报告PDF链接")}


def duckduckgo_urls(query, cutoff):
    response = requests.get(DDG, params={"q": query, "kl": "cn-zh",
                            "df": "1990-01-01.." + cutoff.date().isoformat()}, timeout=TIMEOUT)
    if response.status_code in (202, 403, 429):
        return [], "blocked"
    response.raise_for_status()
    page = BeautifulSoup(response.content, "html.parser")
    if page.select_one('form[action*="anomaly"], #challenge-form'):
        return [], "blocked"
    urls = []
    for link in page.select("a.result__a[href]"):
        target = urljoin(DDG, link["href"])
        parsed = urlsplit(target)
        if parsed.hostname in {"duckduckgo.com", "html.duckduckgo.com"}:
            target = parse_qs(parsed.query).get("uddg", [""])[0]
        parsed = urlsplit(target)
        if parsed.scheme in {"http", "https"} and parsed.hostname:
            urls.append(urldefrag(target).url)
    if not urls and not page.select_one(".no-results, .no-results__message, .result--no-result"):
        return [], "unavailable"
    return list(dict.fromkeys(urls))[:5], "ok"


def matches(doc, query):
    text = (doc["title"] + " " + doc["abstract"]).casefold()
    host = urlsplit(doc["url"]).hostname.casefold()
    for word in query.casefold().split():
        if word.startswith("site:"):
            domain = word[5:]
            if host != domain and not host.endswith("." + domain):
                return False
        elif word == "filetype:pdf":
            if doc["mime"] != "application/pdf":
                return False
        elif word.strip('"') not in text:
            return False
    return True


def publication_time(value, *, local=False):
    """Use the latest possible instant for a date without a publisher timezone."""
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    try:
        if len(value) == 10:
            zone = SHANGHAI if local else timezone(-timedelta(hours=12))
            return datetime.combine(date.fromisoformat(value), time.max, zone)
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is None:
            return stamp.replace(tzinfo=SHANGHAI) if local else None
        return stamp
    except ValueError:
        return None


def document(title, text, url, stamp, mime, digest):
    return dict(title=title[:400], abstract=text[:MAX_TEXT], truncated=len(text) > MAX_TEXT,
                available_at=stamp.isoformat(), version="sha256:" + digest, url=url, evidence=url, mime=mime)


def cctv_records(query, cutoff):
    day, terms = query
    stamp = publication_time(day, local=True)
    if not stamp or stamp > cutoff:
        return [], "no_coverage"
    key = stamp.strftime("%Y%m%d")
    archive = (f"https://tv.cctv.com/lm/xwlb/day/{key}.shtml" if key > "20160203"
               else f"https://cctv.cntv.cn/lm/xinwenlianbo/{key}.shtml")
    documents = {}
    for row in OnlineSkill().fetch("alternative_news_cctv", {"date": key}):
        title, text = row.get("title"), row.get("content")
        if row.get("date") != key or not all(isinstance(s, str) and s.strip() for s in (title, text)):
            continue
        digest = hashlib.sha256(json.dumps([key, title, text], ensure_ascii=False).encode()).hexdigest()
        documents[digest] = dict(document(title, text, archive, stamp, "text/plain", digest),
                                 source="alternative_news_cctv")
    if not documents:
        return [], "no_coverage"
    return [doc for doc in documents.values() if matches(doc, terms)], "ok"


def akshare_candidates(source, symbol, cutoff):
    interface, date_field, link_field = AK_SOURCES[source]
    selected = {}
    for row in OnlineSkill().fetch(interface, {"symbol": symbol[2:]}):
        stamp = publication_time(row.get(date_field), local=True)
        url = row.get(link_field)
        if not stamp or stamp > cutoff or not isinstance(url, str):
            continue
        url = urldefrag(url).url
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            continue
        if source == "akshare_reports" and (parsed.scheme != "https" or parsed.netloc != "pdf.dfcfw.com"):
            continue
        if url not in selected or stamp > selected[url][0]:
            selected[url] = stamp, row
    urls = sorted(selected, key=lambda url: selected[url][0], reverse=True)
    return {url: selected[url] for url in urls[:5]}


def akshare_document(source, url, stamp, row):
    if source == "akshare_news":
        title, text = row.get("新闻标题"), row.get("新闻内容")
        if not isinstance(title, str) or not isinstance(text, str) or not title.strip() or not text.strip():
            return None
        digest = hashlib.sha256(json.dumps([title, text], ensure_ascii=False).encode()).hexdigest()
        return document(title, text, url, stamp, "text/plain", digest)
    text, digest = download_pdf(url)
    title = row.get("报告名称") or next(line.strip() for line in text.splitlines() if line.strip())
    return document(title, text, url, stamp, "application/pdf", digest)


def download_pdf(url):
    if urlsplit(url).scheme != "https" or urlsplit(url).netloc not in {"pdf.dfcfw.com", "static.cninfo.com.cn"}:
        raise ValueError("invalid PDF source")
    with requests.get(url, stream=True, timeout=TIMEOUT, allow_redirects=False) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("unexpected report response")
        content = bytearray()
        for block in response.iter_content(65536):
            content.extend(block)
            if len(content) > MAX_BYTES:
                raise ValueError("report too large")
    if not content.startswith(b"%PDF-"):
        raise ValueError("expected a report PDF")
    return pdf_text(io.BytesIO(content)), hashlib.sha256(content).hexdigest()


def announcements(request, cutoff):
    query, start = request
    symbol, *terms = query.split()
    rows = OnlineSkill().fetch("stock_zh_a_disclosure_report_cninfo", {
        "symbol": symbol[2:], "market": "沪深京", "start_date": start.replace("-", ""),
        "end_date": cutoff.strftime("%Y%m%d")})
    docs = {}
    for row in rows:
        stamp = publication_time(row.get("公告时间"), local=True)
        if not stamp or stamp > cutoff or stamp.date().isoformat() < start or str(row.get("代码")).zfill(6) != symbol[2:]:
            continue
        link = row.get("公告链接") or ""
        parts = urlsplit(link)
        if parts.scheme not in {"http", "https"} or parts.hostname not in {"www.cninfo.com.cn", "cninfo.com.cn"}:
            continue
        ident = parse_qs(parts.query).get("announcementId", [""])[0]
        title = BeautifulSoup(row.get("公告标题") or "", "html.parser").get_text(strip=True)
        if not re.fullmatch(r"[0-9]+", ident) or not title or not all(term.casefold() in title.casefold() for term in terms):
            continue
        pdf = f"https://static.cninfo.com.cn/finalpage/{stamp.date()}/{ident}.PDF"
        docs[ident] = dict(source="cninfo_announcements", version=ident, title=title, abstract=title,
                           available_at=stamp.isoformat(), url=pdf, evidence=link)
    return list(docs.values()), "ok"


def public_html(url):
    # Search hits are untrusted. Pin a public address for the connection while
    # retaining the publisher hostname for HTTP Host, SNI and certificate checks.
    parsed = urlsplit(url)
    host = parsed.hostname
    if parsed.scheme != "https" or not host or parsed.username is not None or parsed.port not in (None, 443):
        return None
    addresses = [ipaddress.ip_address(entry[4][0]) for entry in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
    if not addresses or any(not ip.is_global or ip.is_multicast for ip in addresses):
        return None
    peer = str(addresses[0])
    authority = f"[{peer}]" if addresses[0].version == 6 else peer
    target = urlunsplit(("https", authority, parsed.path or "/", parsed.query, ""))
    proxy = requests.utils.select_proxy(url, requests.utils.get_environ_proxies(url))
    ctx = ssl.create_default_context(cafile=os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("CURL_CA_BUNDLE") or requests.certs.where())
    options = dict(ssl_context=ctx, server_hostname=host, assert_hostname=host)
    pool = urllib3.ProxyManager(proxy, **options) if proxy else urllib3.PoolManager(**options)
    with pool:
        with pool.request("GET", target, headers={"Host": host}, redirect=False, retries=False, preload_content=False,
                          timeout=urllib3.Timeout(connect=TIMEOUT[0], read=TIMEOUT[1])) as response:
            if response.status == 404 or 300 <= response.status < 400:
                return None
            if response.status != 200:
                raise ValueError("publisher unavailable")
            if response.headers.get("Content-Type", "").split(";")[0].strip().lower() not in {"text/html", "application/xhtml+xml"}:
                return None
            body = response.read(2 * 1024 * 1024 + 1)
            return body if len(body) <= 2 * 1024 * 1024 else None


def dated_article(body, url, cutoff):
    page = BeautifulSoup(body, "html.parser")
    meta = {tag.get("property", "").lower(): tag["content"] for tag in page.select("meta[property][content]")}
    articles = []
    for tag in page.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(tag.string or "")
        except ValueError:
            continue
        items = data.get("@graph", [data]) if isinstance(data, dict) else data
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            kinds = item.get("@type", [])
            kinds = [kinds] if isinstance(kinds, str) else kinds
            if isinstance(kinds, list) and any(k in ("Article", "NewsArticle", "BlogPosting", "ScholarlyArticle", "Report") for k in kinds):
                articles.append(item)
    if len(articles) > 1 or (not articles and meta.get("og:type") != "article"):
        return None
    item = articles[0] if articles else {}
    dates = [stamp for stamp in (item.get("datePublished"), meta.get("article:published_time")) if stamp is not None]
    if not dates:
        return None
    dates.extend(stamp for stamp in (item.get("dateModified"), meta.get("article:modified_time"), meta.get("og:updated_time"))
                 if stamp is not None)
    stamps = [publication_time(value) for value in dates]
    if any(stamp is None or stamp > cutoff for stamp in stamps):
        return None
    title = item.get("headline") or meta.get("og:title")
    text = item.get("articleBody")
    if not text:
        article = page.select_one('[itemprop="articleBody"]') or page.article
        if article:
            for tag in article.select("script,style,aside,nav,footer,form,iframe,[role=complementary]"):
                tag.decompose()
            text = article.get_text(" ", strip=True)
    if not isinstance(title, str) or not isinstance(text, str) or not title.strip() or not text.strip():
        return None
    return document(title, text, url, max(stamps), "text/html", hashlib.sha256(body).hexdigest())


def web_document(url, cutoff):
    parsed = urlsplit(url)
    if parsed.hostname == "arxiv.org" and parsed.path.startswith("/pdf/"):
        version = parsed.path.removeprefix("/pdf/").removesuffix(".pdf")
        identifier = version.removesuffix("v1")
        if not ARXIV_ID.fullmatch(identifier):
            return None
        paper = arxiv_record(identifier, cutoff)
        if not paper:
            return None
        text = paper_text(paper["version"])
        return dict(paper, abstract=text[:MAX_TEXT], truncated=len(text) > MAX_TEXT,
                    url="https://arxiv.org/pdf/" + paper["version"], mime="application/pdf")
    body = public_html(url)
    return dated_article(body, url, cutoff) if body else None


def web_records(source, query, cutoff):
    documents = []
    status = "ok"
    try:
        if source == "alternative_news_cctv":
            return cctv_records(query, cutoff)
        if source in AK_SOURCES:
            symbol, *keywords = query.split(maxsplit=1)
            terms = keywords[0] if keywords else ""
            entries = akshare_candidates(source, symbol, cutoff)
            if not entries:
                return [], "no_coverage"
            urls = list(entries)
        else:
            terms = query
            urls, status = duckduckgo_urls(query, cutoff)
            if not urls:
                return [], status
        for url in urls:
            try:
                doc = (akshare_document(source, url, *entries[url]) if source in AK_SOURCES
                       else web_document(url, cutoff))
                if doc and matches(doc, terms):
                    documents.append(dict(doc, source=source))
            except (ValueError, OSError, PyPdfError, urllib3.exceptions.HTTPError) as exc:
                if isinstance(exc, (requests.Timeout, urllib3.exceptions.TimeoutError, TimeoutError)):
                    return documents, "partial" if documents else "timeout"
                status = "unavailable"
    except (requests.Timeout, TimeoutError):
        return [], "timeout"
    except DataUnavailable as exc:
        return [], "timeout" if isinstance(exc.__cause__, (TimeoutError, requests.Timeout)) else "unavailable"
    except requests.RequestException:
        return [], "unavailable"
    return documents, "partial" if documents and status == "unavailable" else status
