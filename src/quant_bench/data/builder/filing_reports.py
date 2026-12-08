"""Dated issuer filings and the published versions of consolidated accounting facts."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from html import unescape
from urllib.parse import urlparse
import math
import re
import unicodedata


from . import financial_sources as sources
from .financial_sources import _data_get


_LIST = "https://money.finance.sina.com.cn/corp/go.php/vCB_Bulletin/stockid/{code}/page_type/{kind}.phtml"
_DETAIL = "https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php"
_SEASONS = {"yjdbg": "03-31", "zqbg": "06-30", "sjdbg": "09-30", "ndbg": "12-31"}
_LINK = re.compile(r"(\d{4}-\d\d-\d\d)(?:&nbsp;|\s)*<a\b[^>]*href=['\"][^'\"]*AllBulletinDetail\.php\?([^'\"]+)['\"][^>]*>(.*?)</a>", re.I | re.S)


def filing_index(symbol, kind, start, end):
    """Listing rows supply the stock, filing ID, period and publication date."""
    code = symbol[2:]
    result = []
    page = 1
    seen = set()
    while True:
        url = _LIST.format(code=code, kind=kind)
        if page > 1:
            url = url.replace(".phtml", f"/Page/{page}.phtml")
        with _data_get(url, {}) as response:
            response.raise_for_status()
            page_text = response.content.decode("gb18030", errors="replace")
        matches = _LINK.findall(page_text)
        if not matches:
            if "AllBulletinDetail.php?" in page_text or "年度报告" not in page_text and "季度报告" not in page_text and "中期报告" not in page_text:
                raise ValueError(f"Unrecognized filing index for {symbol} {kind}")
            break
        before = len(seen)
        for pub, query, title in matches:
            args = dict(part.split("=", 1) for part in unescape(query).split("&") if "=" in part)
            filing_id = args.get("id", "")
            if args.get("stockid") != code or not filing_id.isdecimal() or filing_id in seen:
                continue
            seen.add(filing_id)
            if not start <= pub <= end:
                continue
            title = re.sub("<[^>]*>", "", unescape(title))
            year = re.search(r"(20\d{2})\s*年?", title)
            if not year or "英文" in title or "取消" in title or "关于" in title or "公告" in title.split("：")[-1]:
                continue
            period = f"{year[1]}-{_SEASONS[kind]}"
            if period <= pub:
                result.append({"id": filing_id, "period": period, "published": pub})
        if min(r[0] for r in matches) <= start or len(seen) == before or not re.search(r"下一页|下页", page_text):
            break
        page += 1
    return result


def filing_excerpt(symbol, filing):
    """Read the start of the original filing containing the main accounting tables."""
    with _data_get(_DETAIL, {"stockid": symbol[2:], "id": filing["id"]}, stream=True) as response:
        response.raise_for_status()
        raw = bytearray()
        for chunk in response.iter_content(65536):
            raw.extend(chunk)
            if len(raw) >= 393216:
                break
    text = raw.decode("gb18030", errors="replace")
    stamp = re.search(r"公告日期\s*[:：]\s*(\d{4}-\d\d-\d\d)", text)
    if not stamp:
        if "公告内容" in text or "公告全文" in text or "下载公告" in text:
            return ""
        raise ValueError(f"Unrecognized filing {filing['id']}")
    if stamp[1] != filing["published"]:
        return ""
    start = re.search(r'<div\s+id=["\']content["\']', text, re.I)
    return text[start.start():] if start else ""


# Match the row itself; deducted earnings, minority interests and per-share data have different labels.
_OWNER = r"(?:上市公司股东|母公司(?:股东|所有者)|本行股东|本公司股东|本集团母公司股东)"
_PROFIT = re.compile(rf"^(?:[0-9一二三四五六七八九]+[、.])?归属(?:于)?{_OWNER}(?:的)?净利润(?:$|\()")
_EQUITY = re.compile(rf"^(?:[0-9一二三四五六七八九]+[、.])?归属(?:于)?{_OWNER}(?:的)?(?:净资产|所有者权益|权益|股东权益)(?:合计)?(?:$|\()")
_UNIT = re.compile(r"(?:单位[:：]?\s*(?:[（(]?人民币[)）]?)?|人民币)\s*(百万元|千万元|万元|千元|亿元|元)")
_SCALES = {"元": 1, "千元": 1000, "万元": 10000, "百万元": 1000000, "千万元": 10000000, "亿元": 100000000}


def _plain(value):
    return "".join(unicodedata.normalize("NFKC", unescape(re.sub("<[^>]+>", "", value))).split())


def _column(text, period, field):
    year, month, day = map(int, period.split("-"))
    text = text.replace("—", "-").replace("–", "-")
    if any(marker in text for marker in ("增减", "同比", "增长", "变动", "上年", "去年", "上期")):
        return False
    text = re.sub(r"^本报告期末(?=20)", "", text)
    if field == "profit" and month in (3, 6, 12) and re.fullmatch(rf"本报告期\(1[-至]{month}月\)", text):
        return True
    if field == "equity":
        return text in {"本报告期末", "报告期末", "本期末", "期末余额", "期末数", "期末", f"{year}年末",
                        period, f"{year}年{month}月{day}日", f"{year}年{month:02d}月{day:02d}日"}
    if text in {"年初至报告期末", "年初至本报告期末", "年初到报告期末", "年初至报告期末累计数",
                f"{year}年1-{month}月", f"{year}年1至{month}月", f"{year}年1—{month}月"}:
        return True
    if month == 9:
        return text in {f"{year}年前三季度", "年初至本报告期期末", "年初至报告期期末", "年初至报告期末(1-9月)"}
    return text in {"本报告期", "报告期", "本期", "本期发生额", "本期金额", f"{year}年",
                    f"{year}年度", f"{year}年半年度", f"{year}年第一季度", f"{year}年半年度数"}



def _rows(body):
    # In a restated report the prior-year column often spans "before" and "after".
    # Preserve its display width so the YTD value cannot move into the growth column.
    carried = {}
    for tr in re.finditer(r"<tr\b[^>]*>(.*?)</tr>", body, re.I | re.S):
        row = {i: text for i, (text, _) in carried.items()}
        carried = {i: (s, n-1) for i, (s, n) in carried.items() if n > 1}
        i = 0
        for attrs, value in re.findall(r"<t[dh]\b([^>]*)>(.*?)</t[dh]>", tr[1], re.I | re.S):
            while i in row:
                i += 1
            spans = dict(re.findall(r"""(rowspan|colspan)\s*=\s*["']?(\d+)""", attrs, re.I))
            width = max(1, min(128, int(spans.get("colspan", 1))))
            height = int(spans.get("rowspan", 1))
            value = _plain(value)
            for j in range(i, i+width):
                row[j] = value
                if height > 1:
                    carried[j] = value, height-1
            i += width
        if row:
            yield [row.get(i, "") for i in range(max(row)+1)]


def _previous_columns(cells, period, field, current):
    year = int(period[:4]) - 1
    if field == "profit":
        last = f"{year}{period[4:]}"
        labels = {"上年同期", f"{year}年", f"{year}年度", f"{year}年1-{int(period[5:7])}月"}
        if not period.endswith("-12-31"):
            labels.discard(f"{year}年")
            labels.discard(f"{year}年度")
    else:
        last = f"{year}-12-31"
        labels = {"上年度末", "上年末", "上年年末", "年初余额", f"{year}年末", f"{year}年12月31日", last}
    return last, [i for i, cell in enumerate(cells) if i > current and cell in labels]


def _amount(cell, scale):
    if scale is None:
        return None
    token = cell.replace("−", "-")
    if token.startswith("(") and token.endswith(")"):
        token = "-" + token[1:-1]
    if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", token):
        return float(token.replace(",", "")) * scale
    return None


def filing_amounts(excerpt, period):
    """Amounts keyed by fiscal period and item, including explicitly labelled comparatives."""
    facts = {}
    previous_end = 0
    for table in re.finditer(r"<table\b[^>]*>(.*?)</table>", excerpt, re.I | re.S):
        body = table[1]
        # Units in a prior table or business narrative cannot be applied to this table.
        caption = _plain(excerpt[max(previous_end, table.start()-1500):table.start()])[-160:]
        previous_end = table.end()
        if "归属" not in body:
            continue
        units = list(_UNIT.finditer(caption))
        scale = None
        if units:
            unit = units[-1]
            tail = caption[unit.end():]
            prefix = caption[:unit.start()]
            table_unit = (unit[0].startswith("单位") or re.search(r"(?:单位[:为]?|以)$", prefix)
                          or caption.strip("()") == unit[0])
            if table_unit and re.fullmatch(r"(?:[),。;:，；、]|币种[:为]?人民币|列示|为单位|计量)*", tail):
                scale = _SCALES[unit[1]]
        if re.search("港元|港币|美元|欧元", caption[-50:]):
            scale = None
        columns = {}
        pending = {}
        for cells in _rows(body):
            if len(cells) < 2:
                continue
            if (("指标" in cells[0] or "单位" in cells[0] or "列示" in cells[0])
                    and not re.search("港元|港币|美元|欧元", cells[0])
                    and (unit := _UNIT.search(cells[0]))):
                scale = _SCALES[unit[1]]
            if "归属" not in cells[0]:
                if not any(s in "".join(cells[:8]) for s in ("本期", "报告期", "期末", period[:4], "年初", "调整后")):
                    continue
                if "调整后" in cells and pending:
                    for field, (last, candidates) in pending.items():
                        adjusted = [i for i in candidates if i < len(cells) and cells[i] == "调整后"]
                        if len(adjusted) == 1:
                            columns[field][last] = adjusted[0]
                    continue
                for field in ("profit", "equity"):
                    positions = [i for i, c in enumerate(cells) if i and _column(c, period, field)]
                    if len(positions) == 1:
                        current = positions[0]
                        last, candidates = _previous_columns(cells, period, field, current)
                        columns[field] = {period: current}
                        pending[field] = (last, candidates)
                        if len(candidates) == 1:
                            columns[field][last] = candidates[0]
                    elif positions:
                        columns.pop(field, None)
                        pending.pop(field, None)
                continue
            for field, label in (("profit", _PROFIT), ("equity", _EQUITY)):
                if not label.match(cells[0]):
                    continue
                row_unit = re.search(r"\((?:人民币)?(百万元|千万元|万元|千元|亿元|元)\)", cells[0])
                multiplier = _SCALES[row_unit[1]] if row_unit else scale
                for fiscal, i in columns.get(field, {}).items():
                    if i < len(cells) and (v := _amount(cells[i], multiplier)) is not None:
                        facts.setdefault((fiscal, field), v)
        if (period, "equity") in facts and (period, "profit") in facts:
            break
    return facts


def extract_filing(filing, excerpt, *, include_attachment=False, historical=None):
    from .filing_tables import comparative_amounts, additional_amounts, pdf_amounts
    amounts = filing_amounts(excerpt, filing["period"])
    for key, value in comparative_amounts(excerpt, filing["period"]).items():
        amounts.setdefault(key, value)
    for key, value in additional_amounts(excerpt, filing["period"], historical).items():
        amounts.setdefault(key, value)
    period = filing["period"]
    required = {(period, "equity"), (period, "profit")}
    if period.endswith("-12-31"):
        required.add((f"{int(period[:4])-1}-12-31", "equity"))
    if include_attachment and required.difference(amounts) and ".pdf" in excerpt.lower():
        from bs4 import BeautifulSoup
        from pypdf.errors import PyPdfError
        for link in BeautifulSoup(excerpt, "html.parser").select("a[href]"):
            url = link["href"].replace("http://", "https://", 1)
            parsed = urlparse(url)
            if (parsed.scheme == "https" and parsed.hostname == "file.finance.sina.com.cn"
                    and parsed.path.rsplit("/", 1)[-1].lower() == filing["id"] + ".pdf"):
                with _data_get(url, {}) as response:
                    response.raise_for_status()
                    try:
                        supplement = pdf_amounts(response.content, period)
                    except PyPdfError:
                        # Some issuer files exceed the PDF reader’s decoding limit.
                        # Independently readable HTML fields still belong to this filing.
                        supplement = {}
                    for key, value in supplement.items():
                        amounts.setdefault(key, value)
                break
    return [{**filing, "period": fiscal, "field": field, "value": value, "currency": "CNY"}
            for (fiscal, field), value in amounts.items()]



def earlier_cny_amount(histories, cutoff):
    def lookup(period, field):
        days, values = histories.get((period, field), ((), ()))
        i = bisect_left(days, cutoff) - 1
        if i >= 0 and values[i] and values[i][0] == "CNY":
            return values[i][1]
        return None
    return lookup


def issued_facts(symbol, start, end, cache, notices, income, equity):
    """Record the publication date and filing ID of each extracted issuer value."""
    begin = f"{start.year-2}-01-01"
    def collect():
        rows = []
        by_id = {}
        for kind in _SEASONS:
            records = cache.get_or_fetch(f"issuer_index_{kind}_{symbol}_{begin}_{end}",
                                         lambda: filing_index(symbol, kind, begin, str(end)))
            by_id.update((r["id"], r) for r in records)
        for filing in sorted(by_id.values(), key=lambda r: (r["published"], r["id"])):
            def facts():
                history = published_versions(notices, income, equity, rows)
                excerpt = filing_excerpt(symbol, filing)
                return extract_filing(filing, excerpt, include_attachment=True,
                                      historical=earlier_cny_amount(history, filing["published"]))
            rows.extend(cache.get_or_fetch(f"filing_amounts_v5_{symbol}_{begin}_{filing['id']}", facts))
        return rows
    return cache.get_or_fetch(f"issuer_facts_v5_{symbol}_{begin}_{end}", collect)


def published_versions(notices, income, balance, issuer_rows, *, evidence=None):
    """Per-period history for each amount. A later comparative is dated to its own filing."""
    first = {}
    for r in notices:
        first[r["period"]] = min(first.get(r["period"], r["published"]), r["published"])
    events = defaultdict(lambda: defaultdict(list))
    def add(r, field, known, priority):
        period, currency, value = r["period"], r.get("currency"), r.get("value")
        if not currency or value is None or not math.isfinite(value) or known < period:
            return
        events[(period, field)][known].append((priority, currency, value))
        if evidence is not None:
            evidence.append({"period": period, "field": field, "known": known, "value": value,
                             "currency": currency, "source": "issuer" if priority else "statement",
                             "filing_id": r.get("id")})
    for field, rows in (("profit", income), ("equity", balance)):
        for r in rows:
            if r.get("filed") and r.get("observed"):
                add(r, field, max(r["filed"], r["observed"], first.get(r["period"], r["period"])), 0)
    for r in issuer_rows:
        add(r, r["field"], r["published"], 1)
    histories = {}
    for key, by_day in events.items():
        dates, amounts = [], []
        for day, entries in sorted(by_day.items()):
            priority = max(r[0] for r in entries)
            values = {(ccy, n) for p, ccy, n in entries if p == priority}
            dates.append(day)
            amounts.append(values.pop() if len(values) == 1 else None)
        histories[key] = dates, amounts
    return histories


def trailing_roe(histories, period, trade_day):
    """Profit and mean parent equity over the twelve months ending at this fiscal period."""
    if period is None:
        return None
    period = str(period)
    year = int(period[:4])
    last = f"{year-1}{period[4:]}"
    keys = [(period, "profit"), (period, "equity"), (last, "equity")]
    if not period.endswith("-12-31"):
        keys.extend([(f"{year-1}-12-31", "profit"), (last, "profit")])
    parts = []
    for key in keys:
        dates, values = histories.get(key, ((), ()))
        # A filing known only by date is usable after that date's close.
        i = bisect_left(dates, trade_day) - 1
        if i < 0 or values[i] is None:
            return None
        parts.append(values[i])
    if len({currency for currency, _ in parts}) != 1:
        return None
    profit, closing, opening, *prior = [amount for _, amount in parts]
    if prior:
        profit += prior[0] - prior[1]
    if opening <= 0 or closing <= 0:
        return None
    return profit / ((opening + closing) / 2)


def load_disclosures(symbol, start, end, cache):
    """Report dates only. Daily valuation ratios do not require financial statement parsing."""
    begin = f"{start.year-2}-01-01"
    disclosures = []
    for kind in _SEASONS:
        disclosures.extend(cache.get_or_fetch(f"issuer_index_{kind}_{symbol}_{begin}_{end}",
                           lambda: filing_index(symbol, kind, begin, str(end))))
    return disclosures
