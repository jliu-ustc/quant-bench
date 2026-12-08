"""Read dated columns of the issuer's own comparative financial tables."""
from collections import defaultdict
from html import unescape
import re
import unicodedata

from . import filing_reports as reports


def _period(cell, end, field):
    cell = cell.replace("—", "-").replace("至", "-").replace("–", "-").strip("。")
    if any(s in cell for s in ("同比", "增减", "变动", "增长", "%")):
        return None
    year, month, _ = map(int, end.split("-"))
    if field == "equity":
        if cell in ("上年度末", "上年年末", "上年末", "年初余额", "年初数"):
            return f"{year - 1}-12-31"
        if m := re.fullmatch(r"(20\d\d)年(?:末|度末|年末)", cell):
            return m[1] + "-12-31"
        if cell in ("期末金额", "报告期末数") or reports._column(cell, end, field):
            return end
        if m := re.fullmatch(r"(20\d\d)[年-](\d{1,2})[月-](\d{1,2})日?", cell):
            return f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}"
        return None
    if m := re.fullmatch(r"(20\d\d)年(?:度)?", cell):
        if month != 12:
            return None
        return m[1] + "-12-31"
    cell = re.sub(r"^(?:本报告期|年初-报告期末)\(?(?=20)", "", cell).rstrip(")") if re.search(r"20\d\d年", cell) else cell
    if m := re.fullmatch(r"(20\d\d)年0?1-0?(\d{1,2})月(?:份)?", cell):
        return m[1] + end[4:] if int(m[2]) == month else None
    if cell in ("上年同期", "去年同期", "上年初-上年报告期末", "上期发生额", "上期金额"):
        return f"{year-1}{end[4:]}"
    if re.fullmatch(r"上年(?:初-上年报告期末|同期)\(1-" + str(month) + r"月\)", cell):
        return f"{year-1}{end[4:]}"
    if cell in ("本年累计金额", "本年累计数", "年初-报告期末累计"):
        return end
    if re.fullmatch(r"(?:本报告期|年初-报告期末)\(1-" + str(month) + r"月\)", cell):
        return end
    return end if reports._column(cell.replace("年初-", "年初至"), end, field) else None


def _layout_rows(text):
    # Keep cell boundaries in fixed-width originals. A dash or an empty column
    # must never move a comparative amount into the current-period column.
    for line in unicodedata.normalize("NFKC", text).splitlines():
        tokens = re.split(r"\s{2,}|\t", line.strip())
        cells = []
        for token in tokens:
            parts = token.split()
            if len(parts) > 1 and all(re.fullmatch(r"[-+−()\d.,%]+", part) for part in parts):
                cells.extend(parts)
            elif parts:
                cells.append("".join(parts))
        if cells:
            yield cells


def _unit(text):
    if re.search("港元|港币|美元|欧元", text):
        return None
    found = list(reports._UNIT.finditer(text))
    if found:
        return reports._SCALES[found[-1][1]]
    return None


def _read(rows, caption, end, collect, *, layout=False):
    scale = _unit(caption)
    mapping = {}
    for cells in rows:
        label = cells[0]
        line = "".join(cells)
        if "母公司资产负债表" in line or "母公司利润表" in line or "合并资产负债表" in line or "合并利润表" in line:
            mapping.clear()
            scale = None
        if re.search("调整前|调整后|重述前|重述后", line):
            mapping.clear()
            continue
        if len(cells) == 1 or "单位" in label or "币种" in label:
            if "单位" in label or "币种" in label:
                scale = _unit(label)
        field = "profit" if reports._PROFIT.match(label) else "equity" if reports._EQUITY.match(label) else None
        if field:
            # Subtotal, EPS and return-on-equity labels sometimes continue in parentheses.
            bare = _ROW_UNIT.sub("", label)
            if not (reports._PROFIT if field == "profit" else reports._EQUITY).fullmatch(bare):
                continue
            # A row may span several physical columns. Accept it only when all
            # columns under that period contain the same amount.
            unit = re.search(r"\((?:人民币)?(百万元|千万元|万元|千元|亿元|元)\)", label)
            size = reports._SCALES[unit[1]] if unit else scale
            if not size or field not in mapping:
                continue
            columns, width = mapping[field]
            if len(cells) != width:
                continue
            for period, indexes in columns.items():
                vals = {reports._amount(cells[i], size) for i in indexes}
                if len(vals) == 1 and None not in vals:
                    collect[(period, field)].add(vals.pop())
            continue
        # A header without a row label is common in typeset and PDF tables.
        headers = cells
        if layout and any(_period(cells[0], end, f) for f in ("profit", "equity")):
            headers = ["", *cells]
        if any(reports._amount(c, 1) is not None for c in headers[1:]):
            continue
        result = {}
        for f in ("profit", "equity"):
            groups = defaultdict(list)
            for i, c in enumerate(headers[1:], 1):
                p = _period(c, end, f)
                if p and int(end[:4])-1 <= int(p[:4]) and p <= end:
                    groups[p].append(i)
            if end not in groups:
                continue
            # In Q3, a table may contain both quarterly and YTD pairs. Read
            # comparatives only to the right of the explicitly labelled YTD.
            current = groups[end]
            for key in list(groups):
                if key != end:
                    groups[key] = [i for i in groups[key] if i > max(current)]
                    if not groups[key]:
                        del groups[key]
            if layout:
                # Multi-line headings can put "year to date" directly above
                # "change (%)". Only the adjacent current and prior amount
                # pair is identifiable without cell bounding boxes.
                previous = f"{int(end[:4])-1}" + (end[4:] if f == "profit" else "-12-31")
                if groups[end] != [1] or groups.get(previous) != [2]:
                    continue
                groups = {end: [1], previous: [2]}
            result[f] = groups, len(headers)
        if result:
            mapping = result
        elif any(re.search(r"报告期|20\d\d年|上年|本期|期末余额|期末数", c) for c in headers):
            mapping.clear()


_WARRANTY = re.compile(r"本公司董事会及全体董事保证本公告内容不存在任何虚假记载[、,]误导性陈述或者重大遗漏[,，]并对其内容的真实性[、,]准确性和完整性承担法律责任[。.]?")
_CAPTION = re.compile(r"(?:单位[:为]?(?:\(?人民币\)?)?)(?:百万元|千万元|万元|千元|亿元|元)(?:[),。;:，；、]|币种[:为]?人民币|列示|为单位|计量)*(?:项目|主要会计数据)?$")


def _investee(text):
    return bool(re.search("按持股比例计算|合营企业|联营企业|主要子公司及参股公司", text))


def comparative_amounts(excerpt, period):
    amounts = defaultdict(set)
    previous = 0
    for tb in re.finditer(r"<table\b[^>]*>(.*?)</table>", excerpt, re.S | re.I):
        caption = reports._plain(excerpt[max(previous, tb.start()-1500):tb.start()])[-450:]
        previous = tb.end()
        if "归属" not in tb[1] or _investee(tb[1]):
            continue
        # No unit inherited from prose or per-share labels.
        caption = _WARRANTY.sub("", caption)
        hit = _CAPTION.search(caption)
        _read(reports._rows(tb[1]), hit[0] if hit and not re.search("美元|港元|港币|欧元", caption[-50:]) else "", period, amounts)
    for pre in re.finditer(r"<pre\b[^>]*>(.*?)(?:</pre>|\Z)", excerpt, re.I | re.S):
        text = unescape(re.sub(r"<[^>]+>", "", pre[1]))
        for page in text.split("\f"):
            if "归属" in page and not _investee(page):
                _read(_layout_rows(page), "", period, amounts, layout=True)
    return {key: next(iter(group)) for key, group in amounts.items() if len(group) == 1}


def _annual_summary(text, period, amounts):
    year = int(period[:4])
    year_pair = re.compile(rf"(?<!\d){year}\s*年?(?:末|度)?\s+{year-1}\s*年?(?:末|度)?(?!\d)")
    first_two = re.compile(r"^([−-]?[\d,]+(?:\.\d+)?)\s+([−-]?[\d,]+(?:\.\d+)?)(?=\s|$)")
    for j, line in enumerate(lines := unicodedata.normalize("NFKC", text).splitlines()):
        parts = re.split(r"\s{2,}", line.strip(), maxsplit=1)
        if len(parts) != 2:
            continue
        label, digits = parts
        label = "".join(label.split())
        field = "profit" if reports._PROFIT.match(label) else "equity" if reports._EQUITY.match(label) else None
        if not field or (not label.endswith(("净利润", "净资产", "权益")) and not _ROW_UNIT.search(label)):
            continue
        ctx = lines[max(0, j-22):j]
        if not any(year_pair.search(h) for h in ctx):
            continue
        context = "".join("".join(ctx).split())
        if re.search("调整前|调整后|重述前|重述后|港元|港币|美元|欧元", context):
            continue
        unit = _ROW_UNIT.search(label)
        scale = reports._SCALES[unit[1]] if unit else _unit(context)
        if not scale:
            continue
        # Adjacent cells in the PDF text can lose their separating space.
        # Accept a split only for two complete comma-grouped, two-decimal cells.
        joined = re.match(r"^(" + _PRINTED.pattern + ")(" + _PRINTED.pattern + r")(?=\s|$)", digits)
        pair = joined or first_two.match(digits)
        if pair:
            for i in (0, 1):
                value = reports._amount(pair[i+1], scale)
                if value is not None:
                    amounts[(f"{year-i}-12-31", field)].add(value)


def pdf_amounts(content, period):
    from io import BytesIO
    from pypdf import PdfReader
    amounts, summary = defaultdict(set), defaultdict(set)
    for page in PdfReader(BytesIO(content)).pages[:26]:
        text = page.extract_text(extraction_mode="layout", layout_mode_space_vertically=False) or ""
        if "归属" in text and not _investee(text):
            _read(_layout_rows(text), "", period, amounts, layout=True)
            if period.endswith("-12-31"):
                _annual_summary(text, period, summary)
    result = {k: next(iter(v)) for k, v in amounts.items() if len(v) == 1}
    for key, values in summary.items():
        if len(values) == 1:
            result[key] = next(iter(values))
    return result


_MONEY_ITEMS = re.compile(r"^(?:营业(?:总)?收入|营业成本|净利润|利润总额|总资产|资产总计|经营活动产生的现金流量净额|归属(?:于)?(?:上市公司股东|母公司(?:股东|所有者))(?:的)?(?:净利润|净资产|股东权益|所有者权益)(?:合计)?)(?=$|\()")
_ROW_UNIT = re.compile(r"\((?:人民币)?(百万元|千万元|万元|千元|亿元|元)\)")
_PRINTED = re.compile(r"-?(?:[1-9]\d{0,2}(?:,\d{3})+)\.\d{2}")
_MERGED_ROW = re.compile(r"(归属于(?:上市公司股东|母公司股东|母公司所有者)的(?:净利润|净资产|股东权益))\((元|千元|万元|百万元|亿元)\)(" + _PRINTED.pattern + ")(" + _PRINTED.pattern + ")")


def _wrapped_lines(text):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        # Some PDF exporters place the full label above the numbers and its
        # explicit currency unit on the next line, e.g. net profit / 123 / (元).
        if i and re.match(r"^\s*[-(]?\d", line) and (reports._PROFIT.match(reports._plain(lines[i-1])) or reports._EQUITY.match(reports._plain(lines[i-1]))):
            unit = reports._plain(lines[i+1]) if i+1 < len(lines) else ""
            if not _ROW_UNIT.fullmatch(unit):
                unit = ""
            line = lines[i-1].strip() + unit + "    " + line.strip()
        yield line


def _printed_key(cell):
    value = reports._amount(cell, 1)
    if value is None or abs(value) < 1000 or len(cell.replace(",", "").strip("-().0")) < 5:
        return None
    return value


def additional_amounts(excerpt, end, historical=None):
    """Resolve detached tables using only labelled evidence in the same filing."""
    found = defaultdict(set)
    units = defaultdict(set)
    unscaled = []
    last_end = 0
    for tab in re.finditer(r"<table\b[^>]*>(.*?)</table>", excerpt, re.I | re.S):
        cap = reports._plain(excerpt[max(last_end,tab.start()-1500):tab.start()])[-450:]
        last_end = tab.end()
        body = tab[1]
        if _investee(body) or not any(n in body for n in ("营业", "归属", "总资产", "现金流量", "资产总计", "利润总额")):
            continue
        currency_ok = not re.search("港元|港币|美元|欧元", cap[-100:])
        cap = _WARRANTY.sub("", cap)
        cap = re.sub(r"(单位[:为]?(?:人民币)?(?:百万元|千元|万元|亿元|元))[,、]股[,、]元/股$", r"\1", cap)
        hit = _CAPTION.search(cap)
        size = _unit(hit[0]) if hit and currency_ok else None
        if not currency_ok:
            continue
        rows = list(reports._rows(body))
        signatures = set()
        for row in rows:
            label = row[0]
            match = _MONEY_ITEMS.match(label)
            if not match:
                continue
            key = match[0]
            row_unit = _ROW_UNIT.search(label); row_size = reports._SCALES[row_unit[1]] if row_unit else size
            for cell in row[1:]:
                value = _printed_key(cell)
                if value is None:
                    continue
                signature = (key, value)
                if row_size:
                    units[signature].add(row_size)
                else:
                    signatures.add(signature)
        if any("归属" in r[0] for r in rows):
            if size:
                _read(rows, hit[0], end, found)
            elif signatures:
                unscaled.append((rows, signatures))
    for rows, signatures in unscaled:
        matches = [(key, units[key]) for key in signatures if key in units]
        scales = set().union(*(sizes for _, sizes in matches))
        anchored = len({key[1] for key, _ in matches}) >= 2
        if not anchored and not scales and historical:
            # Check labelled comparative amounts against earlier disclosures,
            # never against a subsequent restatement. Only a unique scale for
            # an exact, non-round amount with cents may identify the unit.
            nominal = defaultdict(set)
            _read(rows, "单位:元", end, nominal)
            for key, amounts in nominal.items():
                if key[0] >= end or len(amounts) != 1:
                    continue
                value = next(iter(amounts))
                if abs(value) < 10000 or abs(value - round(value)) < .009:
                    continue
                known = historical(*key)
                if known is None:
                    continue
                matching = {scale for scale in reports._SCALES.values()
                            if abs(known - value * scale) <= .005}
                if len(matching) == 1:
                    anchored = True
                    scales.update(matching)
        if anchored and len(scales) == 1:
            scale = scales.pop()
            unit = next(label for label, factor in reports._SCALES.items() if factor == scale)
            _read(rows, "单位:" + unit, end, found)
    for pre in re.finditer(r"<pre\b[^>]*>(.*?)(?:</pre>|\Z)", excerpt, re.I | re.S):
        text = unescape(re.sub(r"<[^>]+>", "", pre[1]))
        for page in text.split("\f"):
            if "归属" in page and not _investee(page):
                _read(_layout_rows("\n".join(_wrapped_lines(page))), "", end, found, layout=True)
    if end.endswith("-12-31"):
        year = int(end[:4])
        # Both adjacent fiscal years, the row's own unit and two complete
        # decimal amounts must be present in the issuer's paragraph export.
        groups = re.finditer(r"(?:<p\b[^>]*>.*?</p>\s*)+", excerpt, re.I | re.S)
        for group in groups:
            block = reports._plain(group[0])
            if "归属" not in block:
                continue
            headings = re.compile(rf"{year}年(末?){year-1}年\1(?:本年|本期)(?:末)?比上年(?:同期|末)?增减(?:幅度)?(?:\(%\))?{year-2}年\1")
            for header in headings.finditer(block):
                segment = block[header.end():header.end()+800]
                stop = re.search(r"调整前|重述前|分季度|第一季度|主要财务指标|20\d\d年末20\d\d年末", segment)
                if stop:
                    segment = segment[:stop.start()]
                for row in _MERGED_ROW.finditer(segment):
                    field = "profit" if row[1].endswith("净利润") else "equity"
                    if (field == "equity") != bool(header[1]):
                        continue
                    for delta, cell in enumerate((row[3], row[4])):
                        found[(f"{year-delta}-12-31", field)].add(reports._amount(cell, reports._SCALES[row[2]]))
    for key, value in annual_from_quarters(excerpt, end, historical).items():
        if key not in found:
            found[key].add(value)
    for key, value in growth_checked_amounts(excerpt, end).items():
        if key not in found:
            found[key].add(value)
    return {key: next(iter(values)) for key, values in found.items() if len(values) == 1}


def annual_from_quarters(excerpt, end, historical):
    """Cent-precision quarterly earnings disclosed together in the annual report."""
    if not end.endswith("-12-31"):
        return {}
    import decimal
    year = end[:4]
    totals = set()
    for table in re.finditer(r"<table\b[^>]*>(.*?)</table>", excerpt, re.I | re.S):
        body = table[1]
        if "第四季度" not in body or "归属" not in body:
            continue
        rows = iter(reports._rows(body))
        for row in rows:
            if len(row) == 5 and all(cell.startswith(f"第{q}季度") for q,cell in zip("一二三四",row[1:])):
                break
        else:
            continue
        for row in rows:
            if len(row) != 5 or not reports._PROFIT.match(row[0]):
                continue
            cells = [v.replace(",", "").replace("−", "-") for v in row[1:]]
            if not all(re.fullmatch(r"-?\d+\.\d{2}", v) for v in cells):
                continue
            quarters = [decimal.Decimal(v) for v in cells]
            cap = reports._plain(excerpt[max(0,table.start()-500):table.start()])[-120:]
            row_unit = _ROW_UNIT.search(row[0])
            explicit = _CAPTION.search(cap)
            if re.search("美元|港元|欧元|港币", cap) or (row_unit and row_unit[1] != "元") or (explicit and _unit(explicit[0]) != 1):
                continue
            yuan = bool(row_unit or explicit)
            if not yuan and historical:
                for j, md in enumerate(("03-31", "06-30", "09-30"), 1):
                    amount = sum(quarters[:j])
                    known = historical(f"{year}-{md}", "profit")
                    if (known is not None and abs(amount) >= 10000 and amount % 1 != 0
                            and abs(float(amount) - known) <= .005):
                        yuan = True
                        break
            if yuan:
                totals.add(float(sum(quarters)))
    return {(end, "profit"): totals.pop()} if len(totals) == 1 else {}



def growth_checked_amounts(excerpt, end):
    found = defaultdict(set)
    for pre in re.finditer(r"<pre\b[^>]*>(.*?)(?:</pre>|\Z)", excerpt, re.I | re.S):
        body = unicodedata.normalize("NFKC", unescape(re.sub(r"<[^>]+>", "", pre[1])))
        for page in body.split("\f"):
            compact = "".join(page.split())
            if _investee(compact) or not re.search("主要会计数据|主要财务数据|主要财务指标|扣除非经常性损益", compact):
                continue
            lines = page.splitlines()
            mapping = {}
            size = None
            for j,line in enumerate(lines):
                row = next(iter(_layout_rows(line)), [])
                if not row:
                    continue
                if "单位:" in "".join(row):
                    size = _unit("".join(row))
                    mapping = {}
                heads = row[1:] if row[0] in ("项目", "主要会计数据", "指标") else row
                if len(heads) >= 2:
                    for f in ("profit", "equity"):
                        previous = f"{int(end[:4])-1}" + (end[4:] if f == "profit" else "-12-31")
                        if _period(heads[0],end,f)==end and _period(heads[1],end,f)==previous:
                            mapping = {f: (previous, j)}
                match = re.match(r"^\s*(.+?)\s+([−(+-]?\d[\d,.()%-]*(?:\s+\S+){2,})\s*$",line)
                if not match:
                    continue
                label = "".join(match[1].split()); unit=_ROW_UNIT.search(label)
                label=_ROW_UNIT.sub("",label)
                f="profit" if reports._PROFIT.fullmatch(label) else "equity" if reports._EQUITY.fullmatch(label) else None
                if f not in mapping:
                    continue
                previous,h=mapping[f];unit_size=reports._SCALES[unit[1]] if unit else size
                if not unit_size or j-h>22 or not re.search("增减|同比|变动", "".join(lines[max(0,h-2):h+3])):
                    continue
                tokens=match[2].split()
                a,b=reports._amount(tokens[0],1),reports._amount(tokens[1],1)
                percent=reports._amount(tokens[2].removesuffix("%"),1)
                if a is None or b is None or not b or percent is None:
                    continue
                precision=len(tokens[2].removesuffix("%").partition(".")[2])
                if abs((a-b)*100/abs(b)-percent) <= .5*10**-precision+1e-7:
                    found[end,f].add(a*unit_size)
                    found[previous,f].add(b*unit_size)
    return {k:next(iter(v)) for k,v in found.items() if len(v)==1}

