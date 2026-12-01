"""Confirmed full-day intervals in AKTools stock_tfp_em historical reports."""
from datetime import date

REPORT = "stock_tfp_em"


def _date(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def confirmed_at_open(rows, symbol, day):
    market = "上交所" if symbol.startswith("sh") else "深交所"
    for row in rows:
        if not str(row.get("所属市场", "")).startswith(market):
            continue
        if str(row.get("代码", "")).zfill(6) != symbol[2:]:
            continue
        term = row.get("停牌期限")
        if term not in {"停牌一天", "连续停牌"}:
            # AKShare truncates intraday timestamps to dates.
            continue
        start = _date(row.get("停牌时间"))
        end = _date(row.get("停牌截止时间"))
        if term == "停牌一天" and day != start:
            continue
        if start and start <= day <= (end or start):
            return True
    return False
