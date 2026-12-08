"""QuantBench arXiv metadata census, Python 3.10+. No network, no full texts.
Usage: python scripts/screen_arxiv.py meta.zip out
Accepts the unmodified Cornell arXiv metadata ZIP or its JSONL member.
"""

import csv
import json
import re
import sys
import zipfile
from contextlib import contextmanager
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

CORE = ["q-fin.PM", "q-fin.TR", "q-fin.ST", "q-fin.CP", "q-fin.RM"]
# These are the 15 expressions from the proposed rules. Spaces include hyphens.
TERMS = {
    "因子挖掘": [r"alpha mining", r"formulaic alphas?", r"factor discovery"],
    "收益预测": [r"stock returns? predictions?", r"cross sectional predictions?"],
    "组合优化": [r"portfolio optimi[sz]ation", r"asset allocations?", r"risk parity"],
    "资产定价": [r"empirical asset pricing", r"market anomal(?:y|ies)"],
    "交易策略": [r"quantitative trading", r"momentum", r"mean reversion"],
    "量化智能体": [r"financial agents?", r"llm based trading"],
}
# Market / investment context must coincide with at least one method.
CONTEXT = [
    r"financ(?:e|ial)",
    r"(?:asset|equity|portfolio|investment|stock|market|bond|index|security|currency|excess|expected|risk adjusted) returns?",
    r"(?:capital|stock|equity|bond|securities|currency|futures|commodity|options|foreign exchange|crypto(?:currency)?|fx|bull|bear|prediction) markets?",
    r"stocks?",
    r"equities",
    r"asset pricing",
    r"(?:risky|tradable|investable|risk free|portfolio|digital|crypto|financial) assets?",
    r"asset allocation",
    r"portfolio (?:returns?|risk|selection|investment|weights?|rebalancing)",
    r"(?:trading|investment) (?:strateg(?:y|ies)|signals?|portfolios?|decisions?|costs?)",
    r"(?:algorithmic|systematic|quantitative|securities|pairs?|equity|high frequency|forex|crypto(?:currency)?|automated|option|llm based) trading",
    r"(?:hedge|mutual|index|exchange traded) funds?",
    r"invest(?:or|ors|ing|ments?)",
    r"arbitrage",
    r"sharpe ratio",
    r"fama (?:french|macbeth)",
    r"factor investing",
    r"(?:equity|risk|value|momentum) premi(?:a|um)",
    r"long short",
    r"interest rates?",
    r"exchange rates?",
    r"(?:bond|treasury) yields?",
    r"cryptocurrenc(?:y|ies)",
    r"bitcoin",
    r"forex",
    r"nasdaq",
    r"nyse",
    r"s p 500",
    r"csi (?:300|500|1000)",
    r"limit order books?",
    r"black scholes",
    r"capm",
    r"crsp",
    r"option pric(?:e|es|ing)",
    r"futures? prices?",
    r"price volume",
    r"alpha factors?",
    r"formulaic alphas?",
]


def rx(pats):
    return re.compile(r"\b(?:" + "|".join(pats) + r")\b")


C = rx(CONTEXT)
R = {name: rx(pats) for name, pats in TERMS.items()}
GATE = rx([p for pats in TERMS.values() for p in pats])
NORM = re.compile("[^a-z0-9]+")
# Momentum, stock and exchange rate also occur in physics or inventory management.
# Require a concrete finance expression for ambiguous methods outside q-fin.
STRONG = rx(
    [
        r"(?:stock|financial|equity|equities|bond|capital|asset|futures|commodity|currency|bull|bear|oil|crypto|option|derivatives|securities|foreign exchange|prediction|cryptocurrency|emerging|forex) markets?",
        r"(?:financial|equity|risk|market|security|portfolio|asset|stock|crypto|excess|expected|cumulative|trading|abnormal|currency|factor|investment|risk adjusted|index|log) returns?",
        r"(?:financial|asset|share|stock|equity|currency|commodity|oil|market|option|futures|crypto|bitcoin|bond|security|closing) pric(?:ing|es?)",
        r"(?:quantitative|mathematical|computational|behavioral|behavioural|empirical|traditional|asset|decentralized) finance",
        r"financial (?:economics|econometrics|assets?|portfolios?|forecasting|instruments?|time series|trading|risks?|news|indices|indexes|signals?|investments?|securities|derivatives|data|products?|analysts?|sector|services?|institutions?|advisors?|agents?|decision making|analysis|predictions?|transactions?|sentiment|anomalies|bubbles?|crashes|engineering)",
        r"(?:equity|stock|portfolio|securities|currency|commodity|market|crypto|algorithmic|automated|arbitrage|pair|pairs|high frequency|forex|bitcoin|option|futures|quantitative|llm based|asset) trading",
        r"(?:asset|portfolio|capital|investment) allocation",
        r"(?:trading|investment|portfolio|investment fund|hedging|pricing|market timing|long short|trend following|arbitrage|contrarian|buy and hold) strateg(?:y|ies)",
        r"portfolio (?:risk|returns?|assets?|weights?|selection|rebalancing|management|construction|allocation|diversification|performance|theory|choice|value)",
        r"(?:trading|investment|stock|equity|financial|market|asset|optimal|efficient|mean variance|diversified|investment fund|minimum variance|market neutral|multi asset) portfolios?",
        r"trading (?:signals?|decisions?|costs?|agents?|volume|rules?|systems?|bots?|performance|algorithms?)",
        r"investment (?:decisions?|funds?|risk|performance|horizon|management|advice|advisors?|opportunities|assets?|banking)",
        r"asset management",
        r"stock (?:selection|prediction|indices|index|exchange|portfolios?|ranking|movement|volatility|prediction|traders?)",
        r"fund managers?",
        r"securities exchange",
        r"order books?",
        r"hedge funds?",
        r"index funds?",
        r"mutual funds?",
        r"exchange traded funds?",
        r"investors?",
        r"crypto(?:currency|currencies|assets?)",
        r"bitcoin",
        r"forex",
        r"nyse|nasdaq|sp500|s p 500|csi 300|csi 500|csi 1000|russell 2000|a shares?|crsp|fama (?:macbeth|french)|black scholes|capm|sharpe ratio|markowitz|risk parity|asset pricing|risk prem(?:ium|ia)|alpha factors?|formulaic alphas?|asset classes|financial returns|financial portfolios|equity prem(?:ia|ium)|safe haven|short selling|carry trade|hedge ratio|market microstructure|cross sectional returns?|exchange traded|equity funds?|traded assets?|treasury yields?|currency pairs?|trading days?|forex markets?|financial contagion|yield curves?|dollar index|market liquidity|abnormal returns?|currency returns?|money markets?|exchange rate forecasting|fx rates?|currency risk",
    ]
)
SPECIFIC = rx(
    [
        r"(?:stock returns? predictions?|asset allocation|empirical asset pricing|quantitative trading|risk parity|formulaic alphas?|financial agents?|llm based trading)"
    ]
)


def check(rec):
    cats = rec["categories"].split()
    core = [v for v in cats if v in CORE]
    s = (rec["title"] + " " + rec["abstract"]).lower()
    if not core and not any(
        w in s
        for w in (
            "alpha",
            "formulaic",
            "factor discovery",
            "factor-discovery",
            "prediction",
            "optimi",
            "allocation",
            "parity",
            "pricing",
            "anomal",
            "trading",
            "momentum",
            "reversion",
            "agent",
            "discover",
        )
    ):
        return
    s = NORM.sub(" ", s)
    if not core and not GATE.search(s):
        return
    finance = next((v for v in cats if v.startswith("q-fin.")), None)
    if not core and not finance:
        m = (
            STRONG.search(s)
            or SPECIFIC.search(s)
            or (C.search(s) if re.search(r"\bportfolio optimi[sz]ation\b", s) else None)
        )
        if not m:
            return
        finance = m[0]
    matches = {topic: sorted({m[0] for m in reg.finditer(s)}) for topic, reg in R.items()}
    matches = {k: v for k, v in matches.items() if v}
    if not (core or matches):
        return
    return cats, core, matches, finance


@contextmanager
def records(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z, z.open("arxiv-metadata-oai-snapshot.json") as f:
            yield f
    else:
        with open(path, "rb") as f:
            yield f


def extract(path, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with records(path) as inp:
        for ln in inp:
            if not ln.strip():
                continue
            raw = ln.lower()
            if b"q-fin." not in raw and not any(
                x in raw
                for x in (
                    b"alpha",
                    b"discover",
                    b"stock",
                    b"sectional",
                    b"portfolio",
                    b"allocat",
                    b"parity",
                    b"pricing",
                    b"anomal",
                    b"trading",
                    b"momentum",
                    b"revers",
                    b"agent",
                )
            ):
                continue
            rec = json.loads(ln)
            hit = check(rec)
            if not hit:
                continue
            core = hit[1]
            first = next(v for v in rec["versions"] if v["version"] == "v1")
            day = parsedate_to_datetime(first["created"]).astimezone(timezone.utc).date()
            rows.append((rec["id"], day, core[0] if core else "extra"))
    with (out / "inventory.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arXiv编号", "初版提交日UTC", "首个命中核心分类"])
        writer.writerows(sorted(rows, key=lambda row: (row[1], row[0])))
    print(f"{len(rows)} first versions")


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
