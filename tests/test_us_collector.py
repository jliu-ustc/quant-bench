import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

from quant_bench.collect import market_us as us


class Fixture:
    def __init__(self, days):
        self.days = days

    def sina(self, symbol):
        p = pd.DataFrame(10., columns=us.FIELDS + ["amount"], index=self.days)
        p["amount"] = [100., 0., 2000., 100.]
        return p

    def yahoo(self, symbol):
        return us.empty_quotes()

    def factors(self, symbol):
        return us.empty_quotes()[["split", "div"]]


class USCollectorTest(unittest.TestCase):
    def setUp(self):
        self.days = pd.date_range("2024-07-01", "2024-07-05", freq="B").drop(pd.Timestamp("2024-07-04"))

    def test_external_membership_beyond_bundled_dates(self):
        days = pd.bdate_range("2017-01-03", periods=3)
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp)/"members.csv"
            header = "symbol,start_date,end_date\n"
            csv.write_text(header+"abc,2017-01-01,2017-01-04\nXYZ,2017-01-05,2017-02-01\n")
            spans = us.resolve_universe(csv, days)
            self.assertEqual(spans.symbol.tolist(), ["ABC","XYZ"])
            self.assertEqual(spans.iloc[0].start_date, days[0])
            self.assertEqual(spans.iloc[-1].end_date, days[-1])
            csv.write_text(header+"ABC,2017-01-01,2017-01-03\n")
            with self.assertRaisesRegex(ValueError, "without constituents"):
                us.resolve_universe(csv,days)
            csv.write_text(header+"ABC,2017-01-01,2017-01-04\nABC,2017-01-04,2017-02-01\n")
            with self.assertRaisesRegex(ValueError, "overlapping"):
                us.resolve_universe(csv,days)

    def test_membership_follows_effective_sessions(self):
        days = pd.to_datetime(["2026-09-30", "2026-10-01", "2026-10-05", "2026-10-06"])
        for spec in (None, " ", "sp500"):
            members = us.resolve_universe(spec, days)
            for symbol, expected in [("PSKY", [1, 1, 1, 0]), ("SKYD", [0, 0, 0, 1]),
                                     ("CTVA", [1, 1, 1, 0]), ("VYLR", [0, 1, 1, 1])]:
                np.testing.assert_array_equal(us.membership_mask(members[members.symbol == symbol], days), expected)
        self.assertEqual(us.resolve_universe("aapl,BRK.B,AAPL", days).symbol.to_list(), ["AAPL", "BRK.B"])
        with self.assertRaises(ValueError):
            us.resolve_universe(None, pd.to_datetime(["2026-12-01"]))

    def test_split_and_cash(self):
        actions = us.sina_actions([{"d": "2020-08-31", "f": 1, "c": 0},
                                   {"d": "2020-08-07", "f": .25, "c": 0},
                                   {"d": "2020-08-06", "f": .25, "c": -.205}])
        self.assertAlmostEqual(actions.iloc[0]["div"], .82)
        self.assertEqual(actions.iloc[1].split, 4)
        prices = pd.Series([400.82, 400., 100.], index=pd.to_datetime(["2020-08-06", "2020-08-07", "2020-08-31"]))
        scale = us.adjustment(prices, actions.reindex(prices.index))
        np.testing.assert_allclose(scale * prices, 400.82)
        self.assertEqual(scale.iloc[0], 1.)

    def test_yahoo_undo_split_once(self):
        stamps = [int(pd.Timestamp(t+" 13:30:00Z").timestamp()) for t in ("2020-08-28", "2020-08-31")]
        y = us.yahoo_bars({"timestamp": stamps, "events": {
            "splits": {"s": {"date": stamps[1], "numerator": 4, "denominator": 1}}},
            "indicators": {"quote": [{**{c: [125., 126.] for c in us.OHLC}, "volume": [400., 500.]}]}})
        self.assertEqual(y.close.to_list(), [500., 126.])
        self.assertEqual(y.volume.to_list(), [100., 500.])
        np.testing.assert_allclose(y.close * us.adjustment(y.close, y), [500., 504.])

    def test_quiver_schema_and_issuer(self):
        payload = {"ticker": "PXD", "rows": [
            ["2023-06-05", 209., 209.1099, 202.81, 202.85, 196.442, 1665239, ""]]}
        row = us.quiver_bars(payload, "PXD").iloc[0]
        self.assertEqual(row.close, 202.85)
        self.assertEqual(row.volume, 1665239)
        with self.assertRaises(ValueError):
            us.quiver_bars(payload, "FOXA")
        payload["rows"] *= 2
        with self.assertRaises(ValueError):
            us.quiver_bars(payload, "PXD")

    def _transition(self, symbol, lookup, dates, prices, fill, event=""):
        days = pd.to_datetime(dates)
        api = Fixture(days)
        q = pd.DataFrame({col: prices for col in us.OHLC}, index=days)
        q["volume"] = 5000.
        api.sina = lambda _: us.empty_quotes()
        api.yahoo = lambda _: q.assign(split=1., div=0.).drop(days[fill])

        def quiver(ticker):
            self.assertEqual(ticker, lookup)
            return q.iloc[fill].assign(event=event)

        api.quiver = quiver
        frame, stats = us._stock_quotes(symbol, days, api)
        self.assertEqual(stats.quiver.sum(), len(fill))
        self.assertTrue(frame.amount.isna().all())
        self.assertFalse(frame.source_row_missing.any())
        np.testing.assert_allclose(frame.raw_close, prices)
        return frame

    def test_bemis_exchange_and_masterbrand_distribution(self):
        a = self._transition("AMCR", "BMS", ["2019-06-03", "2019-06-07", "2019-06-10", "2019-06-11"],
                             [11.15, 58.08, 57.25, 11.18], [1, 2])
        np.testing.assert_allclose(a.hfq_factor, [1., 1., 1., 5.1])
        b = self._transition("FBHS", "FBIN", ["2022-12-14", "2022-12-15", "2022-12-16"],
                             [61.90, 57.62, 57.13], [1, 2], "$8.21 dividend; Ticker changed from FBHS")
        np.testing.assert_allclose(b.hfq_factor, [1., 61.9/53.69, 61.9/53.69])
        with self.assertRaisesRegex(ValueError, "MasterBrand"):
            self._transition("FBHS", "FBIN", ["2022-12-14", "2022-12-15"], [61.9, 57.62], [1])

    def test_old_fox_ignores_when_issued_and_restarts(self):
        days = pd.to_datetime(["2019-03-18", "2019-03-19"])
        api = Fixture(days)
        api.sina = lambda _: us.empty_quotes()
        y = pd.DataFrame(40., columns=us.FIELDS, index=days).assign(split=1., div=[0., 1.])
        api.yahoo = lambda _: y
        api.quiver = lambda name: pd.DataFrame(51.36, columns=us.FIELDS, index=days[:1]) if name=="TFCFA" else None
        frame, stats = us._stock_quotes("FOXA", days, api)
        self.assertEqual(stats.quiver.to_list(), [True, False])
        np.testing.assert_allclose(frame.hfq_close, [51.36, 40.])

    def test_plain_rename_carries_factor(self):
        days = pd.to_datetime(["2019-10-16", "2019-10-17", "2019-10-18", "2019-10-21"])
        api = Fixture(days)
        quotes = pd.DataFrame(10., columns=us.FIELDS, index=days).assign(split=1., div=[0., 1., 0., 0.])
        api.yahoo = lambda _: quotes.copy()
        with patch.object(us, "_membership", side_effect=AssertionError("unexpected index lookup")):
            bkr, _ = us._stock_quotes("BKR", days, api)
        np.testing.assert_allclose(bkr.hfq_factor, [np.nan, np.nan, 10/9, 10/9])

    def test_stop_overrides_stray_trades_and_clips_to_sessions(self):
        days = pd.to_datetime(["2020-05-08", "2020-05-11", "2020-05-12", "2020-05-13"])
        frame, _ = us._stock_quotes("AGN", days, Fixture(days))
        self.assertEqual(frame.suspended.to_list(), [False, True, False, False])
        self.assertTrue(frame.loc[1, ["raw_close", "hfq_close", "volume", "amount", "hfq_factor"]].isna().all())
        self.assertEqual(us._halts(["AGN"], days[1:]).iloc[0].reason, "merger_exit")
        self.assertTrue(us._halts(["AGN"], days[:1]).empty)

    def test_recycled_identity_and_halts(self):
        dates = pd.to_datetime(["2019-01-02", "2021-12-09", "2023-03-13", "2023-03-14"])
        fixture = Fixture(dates)
        frame, _ = us._stock_quotes("HCP", dates, fixture)
        self.assertTrue(frame.source_row_missing.all())
        self.assertFalse(frame.suspended.any())
        fixture.sina = lambda symbol: us.empty_quotes()
        frame, _ = us._stock_quotes("SBNY", dates, fixture)
        self.assertEqual(frame.suspended.to_list(), [False, False, True, True])

    def test_conflicting_turnover_keeps_yahoo_prices_and_shares(self):
        fixture = Fixture(self.days)
        s = fixture.sina("TEST")
        s.loc[:, us.OHLC] = 74.71
        s["volume"] = [10009., 2620800., 10009., 10009.]
        s["amount"] = [747772., 74.71 * 2620800, 100., 747772.]
        y = us.empty_quotes().reindex(self.days)
        y.loc[:, us.FIELDS] = [65., 68.01, 64.51, 66., 2620800.]
        y.loc[self.days[-1], us.OHLC] = [74., 75., 73., 74.]
        fixture.sina = lambda symbol: s
        fixture.yahoo = lambda symbol: y
        frame, stats = us._stock_quotes("TEST", self.days, fixture)
        self.assertEqual(stats.reason.to_list(), ["turnover_source_conflict"] * 2
                         + ["turnover_outside_range", "complete"])
        np.testing.assert_allclose(frame.volume, [2620800, 2620800, 10009, 10009])
        np.testing.assert_allclose(frame.amount, [np.nan, np.nan, np.nan, 747772])
        np.testing.assert_allclose(frame.raw_open, y.open)

    def test_invalid_sina_prices_allow_only_verified_original_turnover(self):
        fixture = Fixture(self.days)
        s = fixture.sina("TEST")
        s.loc[:, us.OHLC] = [150., 144.47, 140.78, 143.]
        s["volume"] = [918443., 0., 800000., 918443.]
        s["amount"] = [132329000., 132329000., 132329000., 170000000.]
        y = us.empty_quotes().reindex(self.days)
        y.loc[:, us.FIELDS] = [141., 144.47, 140.78, 143., 918400.]
        fixture.sina = lambda symbol: s
        fixture.yahoo = lambda symbol: y
        frame, stats = us._stock_quotes("TEST", self.days, fixture)
        np.testing.assert_allclose(frame.amount, [132329000., np.nan, np.nan, np.nan])
        np.testing.assert_allclose(frame.volume, y.volume)
        self.assertEqual(stats.reason.to_list(), ["complete"] + ["no_matching_sina_bar"] * 3)

    def test_index_selection_direct_symbol_and_pre_entry_fallback_match(self):
        days = pd.bdate_range("2023-06-05", periods=4)
        membership = pd.DataFrame({"symbol": ["AAPL", "CTRA"],
                                   "start_date": [days[0], days[1]], "end_date": [days[-1]] * 2})
        api = Fixture(days)
        sina = api.sina
        api.sina = lambda symbol: sina(symbol).drop(days[0]) if symbol == "CTRA" else sina(symbol)
        api.quiver = lambda symbol: pd.DataFrame(13., index=days[:1], columns=us.FIELDS).assign(event="")
        opts = dict(start_date=days[0], end_date=days[-1], workers=1, client=api)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(us, "_membership", return_value=membership):
                indexed = us.collect_snapshot(**opts, universe_spec="sp500", output_dir=root/"index")
            with patch.object(us, "_membership", side_effect=AssertionError("unexpected index lookup")):
                us.collect_snapshot(**opts, universe_spec="CTRA", output_dir=root/"direct")
                with patch.object(us, "MarketAPI", return_value=api):
                    single = us.get_stock_quotes("CTRA", days[0], days[-1])
            def labels(frame):
                return frame.astype({"symbol": "string", "market": "string"})

            def read(path):
                frame = pd.read_parquet(path/"market/market_daily.parquet")
                return labels(frame.loc[frame.symbol == "CTRA"].reset_index(drop=True))
            a, b = read(root/"index"), read(root/"direct")
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            # Parquet dates are stored as date32; normalize that serialization detail only.
            single["date"] = single.date.dt.date
            pd.testing.assert_frame_equal(a, labels(single), check_exact=True)
            self.assertEqual(a.raw_close.iloc[0], 13.)
            self.assertEqual(indexed["coverage"]["all"]["quiver_bars"], 1)
            self.assertEqual(indexed["coverage"]["members"]["quiver_bars"], 0)

    def test_explicit_meta_outside_bundled_index_dates(self):
        days = pd.bdate_range("2026-12-01", periods=4)
        with patch.object(us, "_membership", side_effect=AssertionError("unexpected index lookup")), \
             patch.object(us, "MarketAPI", return_value=Fixture(days)):
            rows = us.get_stock_quotes("META", days[0], days[-1])
        self.assertFalse(rows.source_row_missing.any())
        self.assertEqual(len(rows), 4)

    def test_complete_snapshot_no_synthetic_amount(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sample"
            result = us.collect_snapshot(start_date="2024-07-01", end_date="2024-07-05", universe_spec="TEST",
                                         output_dir=root, client=Fixture(self.days), workers=1)
            self.assertEqual(result["verification"]["files_verified"], 5)
            d = pd.read_parquet(root / "market/market_daily.parquet")
            self.assertEqual(d.shape, (4, 19))
            np.testing.assert_allclose(d.amount, [100., np.nan, np.nan, 100.])
            self.assertTrue(d.no_price_limit.all())
            self.assertTrue(d.limit_up.isna().all() and d.limit_down.isna().all())
            self.assertEqual(result["coverage"]["members"]["columns"]["amount"]["missing"], 2)
            self.assertEqual(json.loads((root / "manifest.json").read_text())["coverage"]["markets"], ["us"])
            with self.assertRaises(FileExistsError):
                us.collect_snapshot(start_date="2024-07-01", end_date="2024-07-05",
                                    universe_spec="TEST", output_dir=root)

