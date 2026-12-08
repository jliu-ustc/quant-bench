from datetime import date
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import pyarrow.parquet as pq

from quant_bench.data.builder.financial_sources import average_roe, equity_events, statement_values
from quant_bench.data.builder.fundamentals import align_fundamentals, fetch_inputs, write_fundamentals
from quant_bench.data.builder.market import _RawStageCache
from quant_bench.data.snapshot.store import LocalSnapshotStore


def bars(*days):
    return pd.DataFrame({"market": "cn", "symbol": "sh603688", "date": list(map(date.fromisoformat, days)),
                         "raw_close": 43.76, "outstanding_share": float("nan")})


class FundamentalSnapshotTests(unittest.TestCase):
    def test_standalone_financial_requests_use_the_data_proxy(self):
        from requests import Response
        from requests.utils import select_proxy

        observed = []
        def send(adapter, request, **kwargs):
            observed.append(select_proxy(request.url, kwargs["proxies"]) or None)
            response = Response()
            response.status_code = 200
            response.url = request.url
            response._content = (b'{"code":9201}' if "eastmoney.com" in request.url else
                                 b'{"result":{"status":{"code":0},"data":{}}}')
            return response

        shell = {"HTTPS_PROXY": "http://shell.invalid", "ALL_PROXY": "http://fallback.invalid"}
        with TemporaryDirectory() as tmp, patch.object(sys, "prefix", tmp), \
                patch.dict(os.environ, shell, clear=True), patch("requests.adapters.HTTPAdapter.send", new=send):
            equity_events("sh603688")
            config = Path(tmp) / "etc/quant-bench/aktools-proxy.json"
            config.parent.mkdir(parents=True)
            config.write_text(json.dumps({"http_proxy": "", "https_proxy": "http://data.invalid",
                                          "no_proxy": "quotes.sina.cn"}))
            equity_events("sh603688")
            statement_values("sh603688", "lrb")
            self.assertEqual(dict(os.environ), shell)
            self.assertEqual(observed, ["http://shell.invalid", "http://data.invalid", None])

    def test_quartz_on_share_change_and_daily_valuations(self):
        q = bars("2024-05-21", "2024-05-22", "2024-05-23")
        valuations = [{"date": "2024-05-22", "pe_ttm": "-5", "pb": "0", "ps_ttm": "3.730067"}]
        reports = [{"published": "2024-04-30", "period": "2024-03-31", "roe": "0.020817"}]
        changes = [{"effective": "2023-12-31", "published": "2024-03-01", "shares": 361277126},
                   {"effective": "2024-05-22", "published": "2024-05-16", "shares": 541678289}]
        a, b, c = align_fundamentals(q, valuations, reports, changes).to_pylist()
        self.assertEqual([a["total_shares"], b["total_shares"]], [361277126, 541678289])
        self.assertAlmostEqual(b["total_mv"], 23703841926.64, places=4)
        self.assertIsNone(b["circ_mv"])
        self.assertEqual((b["pe_ttm"], b["pb"], b["ps_ttm"]), (-5, 0, 3.730067))
        self.assertIsNone(a["pe_ttm"])
        self.assertIsNone(c["pe_ttm"])
        self.assertEqual((b["report_pub_date"], b["report_date"], b["roe"]),
                         (date(2024, 4, 30), date(2024, 3, 31), 0.020817))

    def test_report_publication_precedence_and_missing_report_value(self):
        q = bars("2024-04-29", "2024-04-30", "2024-05-06", "2024-05-07", "2024-08-26")
        r = [{"published": "2024-04-30", "period": "2024-03-31", "roe": "0.02"},
             {"published": "2024-05-06", "period": "2023-12-31", "roe": "-0.20"},
             {"published": "2024-04-29", "period": "2023-12-31", "roe": "0.01"},
             {"published": "2024-08-24", "period": "2024-06-30", "roe": ""}]
        rows = align_fundamentals(q, [], r, []).to_pylist()
        self.assertEqual([v["roe"] for v in rows], [None, .01, .02, .02, None])
        self.assertEqual(rows[-1]["report_date"], date(2024, 6, 30))

    def test_late_publication_and_repeated_capital(self):
        q = bars("2024-05-14", "2024-05-15", "2024-05-16", "2024-05-17", "2024-05-20")
        c = [{"effective": "2024-01-01", "published": "2024-01-02", "shares": 100},
             {"effective": "2024-05-14", "published": "2024-05-19", "shares": 100},
             {"effective": "2024-05-16", "published": "2024-05-17", "shares": 150}]
        self.assertEqual(align_fundamentals(q, [], [], c)["total_shares"].to_pylist(),
                         [100, 100, None, None, 150])

    @patch("quant_bench.data.builder.fundamentals.load_disclosures", return_value=[])
    def test_ingestion_cache_and_readback(self, trailing_inputs):
        client = Mock()
        client.fetch_valuations.return_value = [{"date": "2024-05-22", "pe_ttm": "5.415997"}]
        client.fetch_profits.return_value = [{"period": "2024-03-31", "published": "2024-04-30", "roe": "0.020817"}]
        provider = Mock()
        changes = [{"effective": "2024-05-22", "published": "2024-05-16", "shares": 541678289}]
        with TemporaryDirectory() as tmp, patch("quant_bench.data.builder.financial_sources.daily_equity", return_value=[]), \
                patch("quant_bench.data.builder.financial_sources.equity_events", return_value=changes) as events:
            root = Path(tmp)
            cache = _RawStageCache(root / "cache")
            d = date(2024, 5, 22)
            path = root / "market/fundamentals_pit.parquet"
            for _ in range(2):
                _, audit = write_fundamentals(path, bars(str(d)), d, d, client, provider, cache)
            self.assertEqual(audit["non_null"]["total_mv"], 1)
            events.assert_called_once()
            client.fetch_profits.assert_called_once()
            self.assertEqual(pq.read_table(path)["total_shares"].to_pylist(), [541678289])
            store = object.__new__(LocalSnapshotStore)
            store.root, store.max_cutoff_date = root, None
            dates = pd.to_datetime(["2024-05-22", "2024-05-23"])
            out = store.fundamentals_as_of(["sh603688"], dates, fields=["roe", "pe_ttm"])
            self.assertEqual(out["roe"].tolist(), [.020817, .020817])
            self.assertTrue(pd.isna(out["pe_ttm"].iloc[-1]))

    def test_depositary_receipts_use_quoted_units(self):
        client, provider = Mock(), Mock()
        client.fetch_valuations.return_value = client.fetch_profits.return_value = []
        rows = [{"effective": "2020-10-29", "published": "2020-10-28", "shares": 704091670}]
        with TemporaryDirectory() as tmp, patch("quant_bench.data.builder.financial_sources.daily_equity", return_value=[]), \
                patch("quant_bench.data.builder.financial_sources.equity_events", return_value=rows):
            d = date(2020, 10, 29)
            self.assertEqual(fetch_inputs("sh689009", d, d, client, provider, _RawStageCache(Path(tmp)),
                                          stock_sources={"valuation": "baostock", "reports": "baostock"})[2], rows)
            provider.fetch.assert_not_called()

    def test_available_version_of_parent_equity_roe(self):
        notice = [{"period": "2024-03-31", "published": "2024-04-30"}]
        def item(period, filed, value, observed):
            return {"period": period, "filed": filed, "observed": observed, "value": value, "currency": "CNY"}
        earnings = [item("2024-03-31", "2024-04-30", 15, "2024-05-08")]
        equity = [item("2023-12-31", "2024-03-01", 100, "2024-02-29"),
                  item("2024-03-31", "2024-04-30", 200, "2024-04-29")]
        reports = average_roe(notice, earnings, equity)
        q = bars("2024-04-30", "2024-05-06", "2024-05-08", "2024-05-09")
        rows = align_fundamentals(q, [], reports, []).to_pylist()
        self.assertEqual([r["roe"] for r in rows], [None, None, None, .1])
        self.assertEqual(rows[1]["report_pub_date"], date(2024, 4, 30))
        self.assertIsNone(rows[0]["report_date"])

    def test_dated_quote_cap_and_fallback_for_missing_float(self):
        q = bars("2024-05-21", "2024-05-22")
        history = [{"effective": "2024-05-01", "published": "2024-04-30", "shares": 100, "float_shares": 80}]
        quotes = [{"date": "2024-05-22", "total_shares": 150, "float_shares": 120}]
        a, b = align_fundamentals(q, quotes, [], history).to_pylist()
        self.assertAlmostEqual(a["circ_mv"], 80*43.76)
        self.assertAlmostEqual(b["circ_mv"], 120*43.76)
        self.assertEqual([a["total_shares"], b["total_shares"]], [100,150])

    def test_float_shares_wait_for_disclosure_and_use_daily_quote_first(self):
        q = bars("2024-05-21", "2024-05-22", "2024-05-23", "2024-05-24").assign(
            volume=5000, turnover_rate=0.05)
        events = [{"effective": "2024-05-21", "published": "2024-05-22", "float_shares": 80}]
        quotes = [{"date": "2024-05-24", "float_shares": 90}]
        rows = align_fundamentals(q, quotes, [], events).to_pylist()
        self.assertEqual([r["circ_mv"] for r in rows], [None, None, 80 * 43.76, 90 * 43.76])

    def test_stock_without_any_quoted_day(self):
        rows = bars("2024-05-22").assign(raw_close=float("nan"))
        table = align_fundamentals(rows, [], [], [])
        self.assertEqual(table.num_rows, 0)
        self.assertEqual(str(table.schema.field("effective_date").type), "date32[day]")

    def test_vendor_unavailable_auto_selection_and_pinned_replay(self):
        client = Mock()
        client.fetch_valuations.side_effect = client.fetch_profits.side_effect = RuntimeError("vendor offline")
        d = date(2024, 5, 22)
        quote = [{"date": str(d), "pb": 2.0}]
        with TemporaryDirectory() as tmp, patch("quant_bench.data.builder.financial_sources.daily_equity", return_value=quote), \
                patch("quant_bench.data.builder.financial_sources.equity_events", return_value=[]), \
                patch("quant_bench.data.builder.financial_sources.disclosure_dates", return_value=[]) as notices, \
                patch("quant_bench.data.builder.financial_sources.statement_values", return_value=[]):
            cache = _RawStageCache(Path(tmp))
            used = {}
            daily, _, _ = fetch_inputs("sh603688", d, d, client, None, cache, used_sources=used)
            self.assertEqual(daily, quote)
            self.assertEqual(used, {"valuation": "eastmoney", "reports": "statements"})
            notices.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "vendor offline"):
                fetch_inputs("sh603688", d, d, client, None, cache,
                             stock_sources={"valuation": "baostock", "reports": "baostock"})

    def test_trailing_roe_as_filed_and_later_revisions(self):
        from quant_bench.data.builder.filing_reports import published_versions, trailing_roe

        def filing(p, date, field, v):
            return {"period": p, "published": date, "field": field, "currency": "CNY", "value": v}
        fy, prev, end = "2023-12-31", "2023-03-31", "2024-03-31"
        originals = [filing(fy, "2024-03-23", "profit", 60), filing(prev, "2023-04-28", "profit", 10),
                     filing(prev, "2023-04-28", "equity", 100), filing(end, "2024-04-30", "profit", 20),
                     filing(end, "2024-04-30", "equity", 180), filing(fy, "2024-03-23", "equity", 150),
                     filing("2022-12-31", "2023-03-20", "equity", 90)]
        # A later comparative changes an operand of the current TTM, even though its period is older.
        revision = {"period": prev, "filed": "2024-05-08", "observed": "2024-04-15", "value": 12, "currency": "CNY"}
        h = published_versions([], [revision], [], originals)
        self.assertIsNone(trailing_roe(h, end, "2024-04-30"))
        self.assertAlmostEqual(trailing_roe(h, end, "2024-05-06"), 70 / 140)
        self.assertAlmostEqual(trailing_roe(h, end, "2024-05-08"), 70 / 140)
        self.assertAlmostEqual(trailing_roe(h, end, "2024-05-09"), 68 / 140)
        self.assertAlmostEqual(trailing_roe(h, fy, "2024-04-30"), 60 / 120)
        fresh = "2024-06-30"
        self.assertIsNone(trailing_roe(h, fresh, "2024-09-01"))
        late = dict(revision, period=end, filed="2025-04-30", value=999)
        later = published_versions([], [revision, late], [], originals)
        self.assertEqual(trailing_roe(h, end, "2024-05-22"), trailing_roe(later, end, "2024-05-22"))
        reports = [{"period": end, "published": "2024-04-30", "roe": .16},
                   {"period": fresh, "published": "2024-08-30", "roe": .22}]
        t = align_fundamentals(bars("2024-05-22", "2024-09-02"), [], reports, [])
        self.assertEqual(t["roe"].to_pylist(), [.16, .22])
        self.assertEqual(t["roe_ttm_proxy"].to_pylist(), [None, None])

    def test_trailing_roe_zero_denominator_and_mixed_currency(self):
        from quant_bench.data.builder.filing_reports import published_versions, trailing_roe
        def item(period, value, currency="CNY"):
            return {"period": period, "filed": "2024-04-01", "observed": "2024-04-02",
                    "currency": currency, "value": value}
        fy = "2023-12-31"
        for closing, opening in [(item(fy, -10), item("2022-12-31", -30)),
                                 (item(fy, 50), item("2022-12-31", -1)),
                                 (item(fy, 0), item("2022-12-31", 30)),
                                 (item(fy, 50), item("2022-12-31", -50)),
                                 (item(fy, 50, "USD"), item("2022-12-31", 30))]:
            h = published_versions([], [item(fy, 2)], [closing, opening], [])
            self.assertIsNone(trailing_roe(h, fy, "2024-04-03"))

    def test_filing_units_belong_to_the_current_table(self):
        from quant_bench.data.builder.filing_reports import filing_amounts
        table = ("<table><tr><td>项目</td><td>本报告期</td></tr>"
                 "<tr><td>归属于上市公司股东的净利润</td><td>42</td></tr></table>")
        other = "<p>单位：人民币亿元</p><table><tr><td>资本</td></tr></table>"
        self.assertEqual(filing_amounts(other + table, "2024-06-30"), {})
        self.assertEqual(filing_amounts("<p>基本每股收益（人民币元）</p>" + table, "2024-06-30"), {})
        result = filing_amounts(other + "<p>单位：千元 币种：人民币</p>" + table, "2024-06-30")
        self.assertEqual(result[("2024-06-30", "profit")], 42000)

    def test_filing_table_uses_ytd_column_and_preserves_units(self):
        from quant_bench.data.builder.filing_reports import filing_amounts
        text = """<p>单位：人民币万元</p><table><tr><td>项目</td><td>本报告期</td>
        <td>同比</td><td>年初至报告期末</td></tr><tr><td>归属于上市公司股东的净利润</td>
        <td>500</td><td>1.8%</td><td>(2,500)</td></tr><tr><td>项目</td><td>本报告期末</td>
        <td>上年度末</td></tr><tr><td>归属于上市公司股东的净资产</td><td>11,000</td><td>7,000</td></tr></table>"""
        self.assertEqual(filing_amounts(text, "2024-09-30"), {("2024-09-30", "profit"): -25000000, ("2024-09-30", "equity"): 110000000,
                          ("2023-12-31", "equity"): 70000000})
        self.assertNotIn(("2024-09-30", "profit"), filing_amounts(text.replace("年初至报告期末", "上年同期"), "2024-09-30"))

    def test_proxy_is_daily_and_preserves_losses(self):
        days = pd.bdate_range("2024-02-01", periods=7).strftime("%Y-%m-%d").tolist()
        inputs = [(2, 10), (3, -15), (0, 3), (-1, -2), (1, 0), (None, 10), (3, float("inf"))]
        rows = [dict(date=d, pb=pb, pe_ttm=pe) for d, (pb, pe) in zip(days, inputs)]
        t = align_fundamentals(bars(*days), rows, [], [])
        self.assertNotIn("roe_ttm", t.column_names)
        self.assertEqual(t["roe_ttm_proxy"].to_pylist(), [.2, -.2, None, None, None, None, None])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "market").mkdir()
            pq.write_table(t, root / "market/fundamentals_pit.parquet")
            store = LocalSnapshotStore.__new__(LocalSnapshotStore)
            store.root = root
            with patch.object(store, "_check_date_bound"):
                values = store.fundamentals_as_of(["sh603688"], pd.to_datetime([days[0], "2024-02-03"]))
            self.assertEqual(values.roe_ttm_proxy.iloc[0], .2)
            self.assertTrue(pd.isna(values.roe_ttm_proxy.iloc[1]))

    def test_legacy_snapshot_has_no_trailing_roe(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "market").mkdir()
            t = align_fundamentals(bars("2024-05-22"), [], [], [])
            pq.write_table(t.drop(["roe_ttm_proxy"]), root / "market/fundamentals_pit.parquet")
            store = object.__new__(LocalSnapshotStore)
            store.root, store.max_cutoff_date = root, None
            out = store.fundamentals_as_of(["sh603688"], pd.to_datetime(["2024-05-22"]), fields=["roe_ttm"])
            self.assertTrue(pd.isna(out["roe_ttm"].iloc[0]))

    def test_restatement_column_spans_and_as_reported_comparative(self):
        from quant_bench.data.builder.filing_reports import extract_filing
        body = """<p>单位：元</p><table><tr><td rowspan="2">项目</td><td rowspan="2">本报告期</td>
        <td colspan="2">上年同期</td><td rowspan="2">同比</td><td rowspan="2">年初至报告期末</td>
        <td colspan="2">上年同期</td></tr><tr><td>调整前</td><td>调整后</td><td>调整前</td><td>调整后</td></tr>
        <tr><td>归属于上市公司股东的净利润</td><td>14</td><td>8</td><td>7</td>
        <td>100</td><td>40</td><td>31</td><td>32</td></tr></table>"""
        filing = {"id": "123", "period": "2024-09-30", "published": "2024-10-24"}
        facts = extract_filing(filing, body)
        self.assertEqual([(f["period"], f["value"], f["published"]) for f in facts],
                         [("2024-09-30", 40, "2024-10-24"), ("2023-09-30", 32, "2024-10-24")])

    def test_plaintext_and_interrupted_caption(self):
        from quant_bench.data.builder.filing_reports import extract_filing
        f = {"period": "2025-03-31", "published": "2025-04-26", "id": "1001"}
        disclaimer = "本公司董事会及全体董事保证本公告内容不存在任何虚假记载、误导性陈述或者重大遗漏，并对其内容的真实性、准确性和完整性承担法律责任。"
        table = "<table><tr><td>项目</td><td>本报告期</td><td>上年同期</td></tr><tr><td>归属于上市公司股东的净利润</td><td>80</td><td>50</td></tr></table>"
        html = "<p>单位：千元 币种：人民币</p>" + disclaimer + table
        plain = "<pre>单位：人民币千元\n   本报告期    上年同期\n归属于上市公司股东的净利润     80     50\n</pre>"
        for sample in (html, plain):
            rows = extract_filing(f, sample)
            self.assertEqual({(r["period"], r["value"], r["published"]) for r in rows},
                             {("2025-03-31", 80000, f["published"]), ("2024-03-31", 50000, f["published"])})
        self.assertEqual(extract_filing(f, html.replace(disclaimer, "每股收益说明")), [])
        self.assertEqual(extract_filing(f, plain.replace("人民币千元", "美元")), [])

    def test_issuer_index_can_anchor_missing_quarter_after_disclosure(self):
        quoted = bars("2024-04-26", "2024-04-29")
        data = align_fundamentals(quoted, [], [], [], disclosures=[
            {"period": "2024-03-31", "published": "2024-04-26"}])
        self.assertEqual(data["report_date"].to_pylist(), [None, date(2024, 3, 31)])
        self.assertEqual(data["roe"].to_pylist(), [None, None])

    def test_missing_unit_can_use_only_previously_disclosed_comparative(self):
        from quant_bench.data.builder.filing_reports import earlier_cny_amount
        from quant_bench.data.builder.filing_tables import additional_amounts

        table = """<table><tr><td>项目</td><td>2022年</td><td>2021年</td></tr>
        <tr><td>归属于上市公司股东的净利润</td><td>82,123.45</td><td>64,321.87</td></tr></table>"""
        histories = {("2021-12-31", "profit"): (["2023-03-25"], [("CNY", 64321870)])}
        for cutoff in ["2023-03-24", "2023-03-25"]:
            self.assertEqual(additional_amounts(table, "2022-12-31", earlier_cny_amount(histories, cutoff)), {})
        got = additional_amounts(table, "2022-12-31", earlier_cny_amount(histories, "2023-03-26"))
        self.assertAlmostEqual(got["2022-12-31", "profit"], 82123450)
        self.assertEqual(additional_amounts(table.replace("64,321.87", "64,321.00"),
                                           "2022-12-31", earlier_cny_amount(histories, "2023-03-26")), {})

    def test_flattened_annual_table_preserves_period_and_units(self):
        from quant_bench.data.builder.filing_tables import additional_amounts
        flat = "<p>2022年2021年本年比上年增减2020年营业收入（元）</p><p>归属于上市公司股东的净利润（元）2,326,378,260.59385,769,802.83503.05%</p>"
        self.assertEqual(additional_amounts(flat, "2022-12-31"),
                         {("2022-12-31", "profit"): 2326378260.59, ("2021-12-31", "profit"): 385769802.83})
        self.assertEqual(additional_amounts(flat.replace("（元）", ""), "2022-12-31"), {})


    def test_adjacent_pdf_money_columns(self):
        from collections import defaultdict
        from quant_bench.data.builder.filing_tables import _annual_summary
        text = """单位：人民币元
                               2024 年末         2023 年末       同比
归属于上市公司股东的净资产(元)       8,541,315,873.148,084,091,479.86     5.66%"""
        facts = defaultdict(set)
        _annual_summary(text, "2024-12-31", facts)
        self.assertEqual(dict(facts), {("2024-12-31", "equity"): {8541315873.14},
                                       ("2023-12-31", "equity"): {8084091479.86}})

    def test_annual_from_issuer_quarter_breakdown(self):
        from quant_bench.data.builder.filing_tables import annual_from_quarters
        hdr = "".join(f"<td>第{q}季度</td>" for q in "一二三四")
        data = "".join(f"<td>{v}</td>" for v in ("12458.32", "-25.00", "318.42", "56.76"))
        table = f"<table><tr><td>项目</td>{hdr}</tr><tr><td>归属于上市公司股东的净利润</td>{data}</tr></table>"
        self.assertEqual(annual_from_quarters(table, "2020-12-31", None), {})
        earlier = lambda p, f: 12458.32 if p == "2020-03-31" else None
        self.assertEqual(annual_from_quarters(table, "2020-12-31", earlier), {("2020-12-31", "profit"): 12808.5})
        self.assertEqual(annual_from_quarters(table.replace("第四季度", "前三季度"), "2020-12-31", earlier), {})

    def test_unreadable_pdf_preserves_disclosed_html_values(self):
        from pypdf.errors import LimitReachedError
        from quant_bench.data.builder.filing_reports import extract_filing
        table = ('<p>单位：元</p><table><tr><td>项目</td><td>本报告期</td></tr>'
                 '<tr><td>归属于上市公司股东的净利润</td><td>12</td></tr></table>'
                 '<a href="https://file.finance.sina.com.cn/sample/123.PDF">公告原文</a>')
        filing = {"period": "2024-03-31", "published": "2024-04-29", "id": "123"}
        with patch("quant_bench.data.builder.filing_reports._data_get"), \
                patch("quant_bench.data.builder.filing_tables.pdf_amounts", side_effect=LimitReachedError("stream")):
            rows = extract_filing(filing, table, include_attachment=True)
        self.assertEqual([(r["field"], r["value"]) for r in rows], [("profit", 12)])

    def test_adjacent_amounts_and_wrapped_growth_header(self):
        from quant_bench.data.builder.filing_reports import _amount
        from quant_bench.data.builder.filing_tables import comparative_amounts
        page = "<pre>单位：元\n  本报告期末    上年度末    同比\n归属于上市公司股东的净资产   61,046,736,320.50 60,723,861,445.95    0.53\n</pre>"
        self.assertEqual(comparative_amounts(page, "2017-06-30")[("2016-12-31", "equity")], 60723861445.95)
        self.assertIsNone(_amount("33,931,54430,231,112", 1))
        bank = "<pre>单位：百万元\n项目    2022年    2022年7-9月    2022年    2022年1-9月\n 7-9月   比上年同期增减   1-9月   比上年同期增减\n归属于本行股东的净利润   14,579    14.57    47,103    12.81\n</pre>"
        self.assertNotIn(("2022-09-30","profit"), comparative_amounts(bank,"2022-09-30"))

    def test_issuer_growth_rate_checks_pair_in_wrapped_text(self):
        from quant_bench.data.builder.filing_tables import growth_checked_amounts
        text = "<pre>主要财务数据\n单位：人民币元\n 本报告期末    上年度末    比上年度末增减\n归属于上市公司股东的净资产      1,125,000.00  1,000,000.00     12.50%\n</pre>"
        good = growth_checked_amounts(text, "2018-06-30")
        self.assertEqual(good, {("2018-06-30","equity"):1125000, ("2017-12-31","equity"):1000000})
        self.assertEqual(growth_checked_amounts(text.replace("12.50%", "0.12%"), "2018-06-30"), {})
