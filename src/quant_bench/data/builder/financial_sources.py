"""Public quote and filed-statement sources for the offline fundamentals builder."""
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from quant_bench.contracts import DataUnavailable
from quant_bench.data.akshare_skill import data_proxy_env


def _data_get(url, params, **kwargs):
    env = data_proxy_env()
    proxies = None
    if env:
        bypass = requests.utils.should_bypass_proxies(url, no_proxy=env["no_proxy"])
        # Empty entries override inherited proxies, including ALL_PROXY, for this request.
        proxies = {"http": "" if bypass else env["http_proxy"],
                   "https": "" if bypass else env["https_proxy"],
                   "all": "", "no_proxy": env["no_proxy"]}
    return requests.get(url, params=params, timeout=30, proxies=proxies, **kwargs)


def _get_json(url, params):
    response = _data_get(url, params)
    response.raise_for_status()
    return response.json()


def eastmoney_rows(symbol, report, columns, *, daily_window=None):
    code = f"{symbol[2:]}.{symbol[:2].upper()}"
    condition = f'(SECUCODE="{code}")'
    if daily_window:
        start, end = daily_window
        condition += f"(TRADE_DATE>='{start}')(TRADE_DATE<='{end}')"
    host = ("datacenter-web.eastmoney.com/api" if daily_window else
            "datacenter.eastmoney.com/securities/api")
    params = {"reportName": report, "columns": columns, "filter": condition,
              "pageSize": 5000 if daily_window else 500, "pageNumber": 1,
              "sortColumns": "TRADE_DATE" if daily_window else ("END_DATE" if report == "RPT_F10_EH_EQUITY" else "REPORT_DATE"), "sortTypes": "1",
              "source": "WEB" if daily_window else "HSF10", "client": "WEB" if daily_window else "PC"}
    rows = []
    while True:
        data = _get_json(f"https://{host}/data/v1/get", params)
        if data.get("code") == 9201:
            return []
        if not data.get("success"):
            raise DataUnavailable(f"{symbol} {report}: {data.get('message')}")
        result = data["result"]
        rows.extend(result["data"])
        if params["pageNumber"] >= int(result["pages"]):
            return rows
        params["pageNumber"] += 1


def daily_equity(symbol, start, end):
    fields = "TRADE_DATE,PE_TTM,PB_MRQ,PS_TTM,TOTAL_SHARES,FREE_SHARES_A,CLOSE_PRICE"
    rows = eastmoney_rows(symbol, "RPT_VALUEANALYSIS_DET", fields, daily_window=(start, end))
    return [{"date": r["TRADE_DATE"][:10], "pe_ttm": r["PE_TTM"], "pb": r["PB_MRQ"],
             "ps_ttm": r["PS_TTM"], "total_shares": r["TOTAL_SHARES"], "float_shares": r["FREE_SHARES_A"],
             "raw_close": r["CLOSE_PRICE"]} for r in rows]


def equity_events(symbol):
    rows = eastmoney_rows(symbol, "RPT_F10_EH_EQUITY", "END_DATE,NOTICE_DATE,TOTAL_SHARES,LISTED_A_SHARES")
    return [{"effective": r["END_DATE"][:10], "published": (r["NOTICE_DATE"] or "")[:10],
             "shares": r["TOTAL_SHARES"], "float_shares": r["LISTED_A_SHARES"]}
            for r in rows if r["END_DATE"] and r["TOTAL_SHARES"]]


def disclosure_dates(symbol):
    rows = eastmoney_rows(symbol, "RPT_F10_FINANCE_MAINFINADATA", "REPORT_DATE,NOTICE_DATE")
    return [{"period": r["REPORT_DATE"][:10], "published": r["NOTICE_DATE"][:10]}
            for r in rows if r["REPORT_DATE"] and r["NOTICE_DATE"]]


_PARENT_ITEMS = {
    "lrb": ("归属于母公司所有者的净利润", "归属于母公司的净利润", "归属于母公司股东的净利润"),
    "fzb": ("归属于母公司股东权益合计", "归属于母公司的股东权益合计", "归属于母公司股东的权益",
            "归属于母公司所有者权益合计", "归属于母公司所有者的权益合计"),
}


def statement_values(symbol, kind):
    params = {"paperCode": symbol, "source": kind, "type": 0, "page": 1, "num": 1000}
    url = "https://quotes.sina.cn/cn/api/openapi.php/CompanyFinanceService.getFinanceReport2022"
    payload = _get_json(url, params)["result"]
    if str(payload["status"]["code"]) != "0":
        raise DataUnavailable(f"{symbol} {kind}: {payload['status'].get('msg')}")
    data = payload["data"]
    result = []
    for period, entry in (data.get("report_list") or {}).items():
        if not str(entry.get("rType", "")).startswith("合并"):
            continue
        values = {field["item_title"]: field.get("item_value") for field in entry["data"]}
        value = next((values[key] for key in _PARENT_ITEMS[kind] if values.get(key) not in (None, "", "--")), None)
        published = entry.get("publish_date")
        if not published or not str(published).isdigit() or len(str(published)) != 8:
            continue
        asof = datetime.strptime(str(published), "%Y%m%d").date()
        stamp = int(entry.get("update_time") or 0)
        observed = datetime.fromtimestamp(stamp, ZoneInfo("Asia/Shanghai")).date() if stamp > 0 else asof
        result.append({"period": datetime.strptime(period, "%Y%m%d").date().isoformat(),
                       "filed": asof.isoformat(), "observed": observed.isoformat(),
                       "currency": entry.get("rCurrency"), "value": float(value) if value is not None else None})
    return result


def average_roe(disclosures, income, balance):
    """Cumulative parent net income / average opening and closing parent equity."""
    income = {r["period"]: r for r in income}
    balance = {r["period"]: r for r in balance}
    first_notice = {r["period"]: r["published"] for r in sorted(disclosures, key=lambda r: r["published"], reverse=True)}
    reports = []
    for period in sorted(first_notice.keys() | income.keys()):
        values = [income.get(period), balance.get(period), balance.get(f"{int(period[:4])-1}-12-31")]
        pub = first_notice.get(period) or (income.get(period) or {}).get("filed")
        if not pub or pub < period:
            continue
        row = {"period": period, "published": pub, "roe": None}
        reports.append(row)
        if any(v is None or v["value"] is None for v in values) or len({v["currency"] for v in values}) != 1:
            continue
        profit, closing, opening = values
        equity = (opening["value"] + closing["value"]) / 2
        if equity == 0:
            continue
        # Source update evidence can corroborate a value at first filing. If it came later,
        # expose the archived version only from that later date.
        known = max([pub, first_notice.get(opening["period"], opening["filed"])] +
                    [v["observed"] for v in values])
        if known > pub:
            reports.append({**row, "known": known, "roe": profit["value"] / equity})
        else:
            row["roe"] = profit["value"] / equity
    return reports
