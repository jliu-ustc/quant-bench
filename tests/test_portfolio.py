import unittest
import pandas as pd
from quant_bench.contracts import Trading, MissingCapability
from quant_bench.evaluation.portfolio import score


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        # Day 2: target 5 units at decision close 10. Fill at 12, not at 10.
        # Day 3: sell those settled units at 11. Fees 1% on both sides.
        dates = pd.date_range("2024-01-01",periods=3)
        rows = pd.DataFrame({"open":[10.,12.,11.],"close":[10.,10.,10.],"volume":100,
                             "high":[11.,12.,11.],"low":9.,"limit_up":13.,"limit_down":7.},index=dates)
        self.panel = pd.concat([rows],keys=["sh600000"],names=["symbol","date"])
        self.period = (dates[0].date(),dates[-1].date())
        self.rules = Trading(initial_cash=100,max_weight=1,max_turnover=2,buy_fee=.01,sell_fee=.01)
        self.order = "def weights(s): return {'sh600000': 0.5 if s['date']=='2024-01-01' else 0}"

    def test_next_open_cash_fees_and_settlement(self):
        result=score(self.order,self.panel,self.period,self.rules)
        self.assertAlmostEqual(result["arr"],((100-60*.01-55*.01-5)/100)**126-1)
        self.assertAlmostEqual(result["mean_turnover"],(.6+55/89.4)/2)
        self.assertAlmostEqual(result["mdd"],.106)

    def test_unknown_limit_does_not_follow_daily_high(self):
        bars = self.panel.drop(columns=["limit_up", "limit_down"]).copy()
        buy = bars.index[1]
        bars.loc[buy, ["open", "high"]] = 10.60
        result = score(self.order, bars, self.period, self.rules)
        self.assertGreater(result["mean_turnover"], .5)

    def test_directional_limits_only_block_one_side(self):
        bars = self.panel.copy()
        buy, sell = bars.index[1:]
        directional = self.rules.model_copy(update={"price_limits":"directional"})
        bars.loc[buy, "limit_up"] = bars.at[buy, "open"]
        self.assertEqual(score(self.order, bars, self.period, directional)["mean_turnover"], 0)
        self.assertGreater(score(self.order, bars, self.period, self.rules)["mean_turnover"], .5)
        bars.loc[buy, "limit_up"] = 13.
        bars.loc[buy, "limit_down"] = bars.at[buy, "open"]
        bars.loc[sell, "limit_down"] = bars.at[sell, "open"]
        self.assertAlmostEqual(score(self.order, bars, self.period, directional)["mean_turnover"], .3)
        bars.loc[sell, "limit_down"] = 7.
        bars.loc[sell, "limit_up"] = bars.at[sell, "open"]
        self.assertGreater(score(self.order, bars, self.period, directional)["mean_turnover"], .5)

    def test_optional_limits_on_new_symbol(self):
        bars = self.panel.rename(index={"sh600000": "sz300001"}, level="symbol").drop(columns=["limit_up", "limit_down"])
        order = self.order.replace("sh600000", "sz300001")
        rules = self.rules.model_copy(update={"price_limits": "directional"})
        full = score(order, bars, self.period, self.rules)["mean_turnover"]
        # Executions at 12 (buy) and 11 (sell). A missing side never blocks the opposite order.
        for fields, expected in [({}, full),
                                 ({"limit_up": [None, 12., None]}, 0.),
                                 ({"limit_up": [None, 11.99, None]}, 0.),
                                 ({"limit_up": [None, None, 11.]}, full),
                                 ({"limit_down": [None, None, 11.]}, .3),
                                 ({"limit_down": [None, None, 11.01]}, .3),
                                 ({"limit_down": [None, 12., None]}, full),
                                 ({"limit_up": [None, 0., None], "limit_down": [None, None, float("inf")]}, full),
                                 ({"limit_up": 12., "limit_down": 11., "no_price_limit": True}, full)]:
            with self.subTest(fields=fields):
                self.assertAlmostEqual(score(order, bars.assign(**fields), self.period, rules)["mean_turnover"], expected)

    def test_missing_limits_do_not_bypass_open_checks(self):
        rules = self.rules.model_copy(update={"price_limits": "directional"})
        bars = self.panel.drop(columns=["limit_up", "limit_down"]).copy()
        buy = bars.index[1]
        bars.loc[buy, "volume"] = 0.
        self.assertEqual(score(self.order, bars, self.period, rules)["mean_turnover"], 0)
        bars.loc[buy, ["volume", "open"]] = [100., float("nan")]
        bars["suspended"] = False
        bars.loc[buy, "suspended"] = True
        self.assertEqual(score(self.order, bars, self.period, rules)["mean_turnover"], 0)
        bars.loc[buy, "suspended"] = False
        with self.assertRaisesRegex(MissingCapability, "missing valid execution open"):
            score(self.order, bars, self.period, rules)

    def test_zero_volume_blocks_both_directions(self):
        for i, expected in [(1, 0), (2, .3)]:
            with self.subTest(i=i):
                bars = self.panel.copy()
                bars.loc[bars.index[i], "volume"] = 0.
                result = score(self.order, bars, self.period, self.rules)
                self.assertAlmostEqual(result["mean_turnover"], expected)

    def test_explicit_halt_skips_order_even_without_open(self):
        bars = self.panel.copy()
        bars["suspended"] = False
        bars.loc[bars.index[1], "suspended"] = True
        bars.loc[bars.index[1], "open"] = float("nan")
        self.assertEqual(score(self.order, bars, self.period, self.rules)["mean_turnover"], 0)

    def test_missing_quote_only_matters_to_an_order(self):
        bars = self.panel.copy()
        bars.loc[bars.index[1], :] = float("nan")
        cash = score("def weights(s): return {}", bars, self.period, self.rules)
        self.assertEqual(cash["mean_turnover"], 0)
        with self.assertRaisesRegex(MissingCapability, "sh600000 2024-01-02: missing valid execution open"):
            score(self.order, bars, self.period, self.rules)
