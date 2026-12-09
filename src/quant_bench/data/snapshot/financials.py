"""Build and query point-in-time financial statement databases."""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import date
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import zlib

import pyarrow.parquet as pq


class FinancialStatements:
    def __init__(self, path):
        if not path or not Path(path).is_file():
            raise ValueError("financial_statements requires a frozen SQLite file in research.financials")
        self.uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            if db.execute("PRAGMA user_version").fetchone() != (1,):
                raise ValueError("Unsupported research.financials database version")
            db.execute("SELECT r.period FROM reports r JOIN symbols s USING(market,issuer) LIMIT 0")

    def read(self, market, symbol, decision, cutoff, period, statement, offset, limit):
        where = ["s.market=?", "s.symbol=?", "? BETWEEN s.start AND s.end", "r.disclosed<=?"]
        args = [market, symbol, decision, cutoff]
        if statement:
            where.append("r.statement=?")
            args.append(statement)
        visible = " FROM symbols s JOIN reports r USING(market,issuer) WHERE " + " AND ".join(where)
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            if period is None:
                period, = db.execute("SELECT MAX(r.period)" + visible, args).fetchone()
            result = {"market": market, "symbol": symbol, "as_of": decision, "visible_through": cutoff,
                      "report_period": period, "reports": [], "items": [], "next_offset": None}
            rows = db.execute("SELECT r.statement,r.disclosed,r.metadata,r.facts" + visible +
                              " AND r.period=? ORDER BY r.disclosed DESC,r.statement,r.metadata,r.rowid", [*args, period])
            count = 0
            for index, (kind, published, meta, blob) in enumerate(rows):
                facts = json.loads(zlib.decompress(blob))
                disclosure = json.loads(meta)
                # The vendor’s present-day latest-version flag can reveal a later amendment.
                disclosure.pop("update_flag", None)
                result["reports"].append({**disclosure, "statement_type": kind, "disclosed": published,
                                          "item_count": len(facts)})
                start = max(0, offset - count)
                end = max(0, offset + limit - count)
                result["items"].extend({**fact, "report_index": index} for fact in facts[start:end])
                count += len(facts)
        if offset + limit < count:
            result["next_offset"] = offset + limit
        return result


TYPES = {"IS": "income", "BS": "balancesheet", "CF": "cashflow", "OCI": "comprehensive_income"}
CN_META = {"ts_code", "ann_date", "f_ann_date", "end_date", "report_type",
           "comp_type", "end_type", "update_flag"}
SCHEMA = """
CREATE TABLE symbols(market TEXT, symbol TEXT, issuer TEXT, start TEXT, end TEXT,
                     PRIMARY KEY(market,symbol,issuer,start));
CREATE TABLE reports(market TEXT, issuer TEXT, period TEXT, disclosed TEXT, statement TEXT,
                     metadata TEXT, facts BLOB);
"""


def iso(value):
    return date.fromisoformat(str(value)).isoformat()


def report(db, market, issuer, period, disclosed, statement, meta, facts):
    data = json.dumps(facts, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    db.execute("INSERT INTO reports VALUES (?,?,?,?,?,?,?)",
               (market, issuer, iso(period), iso(disclosed), statement,
                json.dumps(meta, ensure_ascii=False, sort_keys=True), zlib.compress(data, 1)))


def _is_pit_sqlite(path):
    if not path.is_file():
        return False
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src:
            return bool(src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reports'").fetchone())
    except sqlite3.DatabaseError:
        return False


def load_pit_sqlite(db, path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src:
        db.executemany("INSERT INTO symbols VALUES (?,?,?,?,?)", src.execute("SELECT * FROM symbols"))
        db.executemany("INSERT INTO reports VALUES (?,?,?,?,?,?,?)", src.execute("SELECT * FROM reports"))


def load_cn(db, path):
    if _is_pit_sqlite(path):
        return load_pit_sqlite(db, path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src:
        for code, in src.execute("SELECT DISTINCT symbol FROM statements"):
            ticker, exchange = code.split(".")
            db.execute("INSERT INTO symbols VALUES ('cn',?,?,?,?)",
                       (exchange.lower() + ticker, code, "0001-01-01", "9999-12-31"))
        for code, statement, period, disclosed, raw in src.execute(
                "SELECT symbol, statement, report_period, disclosed, payload FROM statements WHERE disclosed IS NOT NULL"):
            r = json.loads(raw)
            # A revised row cannot precede either publication date on that row.
            published = max(disclosed, r.get("ann_date") or disclosed)
            meta = {k: r[k] for k in sorted(CN_META) if k in r}
            meta["source"] = "tushare." + statement
            facts = [{"item": k, "value": v, "unit": "CNY/share" if k in {"basic_eps", "diluted_eps"}
                      else "CNY"} for k, v in sorted(r.items()) if k not in CN_META and v is not None]
            report(db, "cn", code, period, published, statement, meta, facts)


def records(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=16384):
        yield from zip(*(col.to_pylist() for col in batch.columns))


def load_sec_quarter(db, folder, seen):
    filings = {}
    for acc, cik, period, filed, accepted, form in records(folder / "filings.parquet",
            ["adsh", "cik", "period", "filed", "accepted", "form"]):
        if acc in seen or not filed or not period:
            continue
        published = max(iso(filed), iso(str(accepted)[:10]) if accepted else iso(filed))
        filings[acc] = (str(int(cik)), iso(period), published, {
            "source": "sec_edgar", "accession": acc, "form": form, "accepted": accepted,
            "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{acc}-index.htm"})
    if not filings:
        return
    lines = defaultdict(dict)
    for acc, tag, taxonomy, stmt, label in records(folder / "presentation.parquet",
            ["adsh", "tag", "version", "stmt", "plabel"]):
        if acc in filings and stmt in TYPES:
            lines[acc, tag, taxonomy].setdefault(TYPES[stmt], label)
    groups = defaultdict(list)
    for acc, tag, taxonomy, end, qtrs, unit, segment, entity, value in records(
            folder / "numbers.parquet", ["adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "coreg", "value"]):
        if segment or entity or value in (None, ""):
            continue
        for stmt, label in lines.get((acc, tag, taxonomy), {}).items():
            groups[acc, stmt].append(dict(item=tag, label=label, taxonomy=taxonomy, period_end=iso(end),
                                          quarters=int(qtrs), unit=unit, value=value))
    for (acc, stmt), facts in groups.items():
        issuer, period, published, meta = filings[acc]
        report(db, "us", issuer, period, published, stmt, meta, sorted(
            facts, key=lambda r: (r["period_end"], r["item"], r["quarters"], r["unit"] or ""), reverse=True))
    seen.update(acc for acc, stmt in groups)


def load_us(db, path):
    if _is_pit_sqlite(path):
        return load_pit_sqlite(db, path)
    supplement = path / "issuer-supplement"
    base = json.loads((path / "mapping.json").read_text())
    mappings = {s: [(cik, None, None)] for s, vals in base["matched"].items() for cik in vals}
    if (supplement / "issuer_map.json").is_file():
        mappings.update(json.loads((supplement / "issuer_map.json").read_text())["as_of_symbol_to_issuer"])
    extra_path = supplement / "additional_disclosures.json"
    extra = json.loads(extra_path.read_text()) if extra_path.is_file() else []
    for doc in extra:
        if doc["kind"] in {"issuer_earnings_release", "audited_statement_pages"}:
            mappings.setdefault(doc["symbol"], [(doc["symbol"], None, None)])
    for symbol, links in mappings.items():
        for cik, start, end in links:
            db.execute("INSERT INTO symbols VALUES ('us',?,?,?,?)",
                       (symbol, str(cik), start or "0001-01-01", end or "9999-12-31"))
    seen = set()
    for root in (path, supplement):
        for folder in sorted((root / "periods").glob("*")):
            if (folder / "filings.parquet").is_file():
                load_sec_quarter(db, folder, seen)
                db.commit()
                print(folder.name, len(seen), flush=True)
    for doc in extra:
        kind = doc["kind"]
        if kind not in {"issuer_statement_tables", "issuer_earnings_release", "audited_statement_pages"}:
            continue
        meta = {"source": kind, "url": doc["source"], "accession": doc["report"],
                "available_at": doc["available_at"]}
        disclosed = doc.get("filing_date") or doc["available_at"][:10]
        if kind == "issuer_statement_tables":
            grouped = defaultdict(list)
            for row in pq.read_table(supplement / doc["file"]).to_pylist():
                if row["statement"] in TYPES:
                    grouped[str(int(row["issuer_cik"])), TYPES[row["statement"]]].append(row)
            for (issuer, stmt), facts in grouped.items():
                report(db, "us", issuer, doc["period_end"], disclosed, stmt, meta, facts)
        else:
            report(db, "us", doc["symbol"], doc["period_end"], disclosed, "document", meta, [])


def build(cn, us, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "financials.sqlite"
        with closing(sqlite3.connect(dest)) as db:
            db.executescript(SCHEMA)
            if cn is not None:
                load_cn(db, cn)
            db.commit()
            if us is not None:
                load_us(db, us)
            db.execute("CREATE INDEX reports_by_issuer ON reports(market,issuer,period,disclosed)")
            db.execute("PRAGMA user_version=1")
            db.commit()
            print(db.execute("SELECT market,COUNT(*) FROM reports GROUP BY market").fetchall(), flush=True)
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise RuntimeError("SQLite integrity check failed")
        os.link(dest, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cn", type=Path)
    p.add_argument("--us", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if not (a.cn or a.us):
        p.error("supply --cn or --us")
    build(a.cn, a.us, a.output)

def copy_window(source, output, market, start, end, symbols):
    """Copy the disclosures and ticker mappings visible within the requested window."""
    FinancialStatements(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output, uri=True)) as db:
        db.executescript(SCHEMA)
        db.execute("ATTACH DATABASE ? AS original", (Path(source).resolve().as_uri() + "?mode=ro",))
        db.execute("CREATE TEMP TABLE scope(symbol TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO scope VALUES (?)", ((s.lower(),) for s in symbols))
        db.execute("""INSERT INTO symbols SELECT market,symbol,issuer,max(start,?),min(end,?)
                      FROM original.symbols WHERE market=? AND end>=? AND start<=?
                      AND lower(symbol) IN (SELECT symbol FROM scope)""",
                   (str(start), str(end), market, str(start), str(end)))
        db.execute("""INSERT INTO reports SELECT * FROM original.reports WHERE market=?
                      AND disclosed BETWEEN ? AND ? AND issuer IN (SELECT issuer FROM symbols)""",
                   (market, str(start), str(end)))
        db.execute("CREATE INDEX reports_by_issuer ON reports(market,issuer,period,disclosed)")
        db.execute("PRAGMA user_version=1")
        db.commit()
        return db.execute("SELECT count(*) FROM reports").fetchone()[0]
