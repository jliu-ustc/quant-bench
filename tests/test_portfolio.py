import math
import unittest
import pandas as pd
from quant_bench.contracts import Trading, MissingCapability
from quant_bench.evaluation.portfolio.backtest import score as backtest


def score(strategy, panel, period, rules):
    # All supplied sessions are decision or execution observations. Add the terminal valuation.
    end = pd.Timestamp(period[1])
    terminal = panel.xs(end, level="date").assign(date=end+pd.Timedelta(days=1)).set_index("date",append=True)
    return backtest(strategy, pd.concat([panel,terminal]).sort_index(), (period[0],end+pd.Timedelta(days=1)), rules)


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        # Day 2: buy 50 in value at the open of 12.
        # Day 3: sell the resulting position at 11. Fees 1% on both sides.
        dates = pd.date_range("2024-01-01",periods=3)
        rows = pd.DataFrame({"open":[10.,12.,11.],"close":[10.,10.,10.],"volume":100,
                             "high":[11.,12.,11.],"low":9.,"limit_up":13.,"limit_down":7.},index=dates)
        rows["raw_open"] = rows["open"]
        self.panel = pd.concat([rows],keys=["sh600000"],names=["symbol","date"])
        self.period = (dates[0].date(),dates[-1].date())
        self.rules = Trading(initial_cash=100,max_weight=1,max_turnover=2,buy_fee=.01,sell_fee=.01)
        self.order = lambda day, state, limits, signals: {next(iter(state["weights"])): .5 if day.day == 1 else 0.}

    def test_next_open_weights_and_fees(self):
        result=score(self.order,self.panel,self.period,self.rules)
        sale = 50 * 11 / 12
        self.assertAlmostEqual(result["arr"], ((49.5 + sale * .99) / 100) ** 126 - 1)
        self.assertAlmostEqual(result["mean_turnover"], (.5 + sale / (49.5 + sale)) / 2)
        self.assertAlmostEqual(result["mdd"], 1 - (49.5 + sale * .99) / 100)

    def test_blocked_sale_cannot_fund_another_stock(self):
        days = pd.date_range("2024-01-01", periods=4)
        first = pd.DataFrame({"open": 10., "close": 10., "raw_open": 5., "volume": 100,
                              "limit_down": [4., 4., 5., 4.]}, index=days)
        second = first.assign(raw_open=8., limit_down=7.)
        panel = pd.concat({"a": first, "b": second}, names=["symbol", "date"])
        def source(day, s, limits, signals):
            if str(day.date()) == '2024-01-01': return {'a': 1}
            if str(day.date()) == '2024-01-03':
               assert abs(s['weights']['a']-1) < 1e-9 and s['weights']['b'] == 0 and s['cash'] == 0
            return {'b': 1}
        rules = self.rules.model_copy(update={"buy_fee": 0, "sell_fee": 0, "price_limits": "directional"})
        result = score(source, panel, (days[0], days[-1]), rules)
        self.assertEqual(result["arr"], 0.)
        self.assertEqual(result["mean_turnover"], 1.)  # buys 100, skips, sells 100 and buys 100

    def test_buy_fees_scale_all_fills_proportionally(self):
        days = pd.date_range("2024-01-01", periods=3)
        stock = pd.DataFrame({"open": 10., "close": 10., "volume": 100}, index=days)
        panel = pd.concat({"a": stock, "b": stock}, names=["symbol", "date"])
        def source(day, s, limits, signals):
            if str(day.date()) == '2024-01-01': return {'a': .25, 'b': .75}
            assert abs(s['weights']['a']-.25) < 1e-9 and abs(s['weights']['b']-.75) < 1e-9
            assert abs(s['cash']) < 1e-9
            return s['weights']
        result = score(source, panel, (days[0], days[-1]), self.rules)
        self.assertAlmostEqual(result["mean_turnover"], 1 / 1.01 / 2)
        self.assertAlmostEqual(result["mdd"], 1 - 1 / 1.01)

    def test_unknown_limit_does_not_follow_daily_high(self):
        bars = self.panel.drop(columns=["limit_up", "limit_down"]).copy()
        buy = bars.index[1]
        bars.loc[buy, ["open", "high"]] = 10.60
        result = score(self.order, bars, self.period, self.rules)
        self.assertGreater(result["mean_turnover"], .25)

    def test_directional_limits_only_block_one_side(self):
        bars = self.panel.copy()
        buy, sell = bars.index[1:]
        directional = self.rules.model_copy(update={"price_limits":"directional"})
        bars.loc[buy, "limit_up"] = bars.at[buy, "open"]
        self.assertEqual(score(self.order, bars, self.period, directional)["mean_turnover"], 0)
        self.assertGreater(score(self.order, bars, self.period, self.rules)["mean_turnover"], .25)
        bars.loc[buy, "limit_up"] = 13.
        bars.loc[buy, "limit_down"] = bars.at[buy, "open"]
        bars.loc[sell, "limit_down"] = bars.at[sell, "open"]
        self.assertAlmostEqual(score(self.order, bars, self.period, directional)["mean_turnover"], .25)
        bars.loc[sell, "limit_down"] = 7.
        bars.loc[sell, "limit_up"] = bars.at[sell, "open"]
        self.assertGreater(score(self.order, bars, self.period, directional)["mean_turnover"], .25)

    def test_directional_limits_tolerate_price_roundoff(self):
        rules = self.rules.model_copy(update={"price_limits": "directional"})
        unrestricted = score(self.order, self.panel, self.period, self.rules)["mean_turnover"]
        for distance, blocked in [(math.ulp(11.0), True), (5e-10, True), (2e-9, False), (.01, False)]:
            for direction in ("buy", "sell"):
                with self.subTest(direction=direction, distance=distance):
                    bars = self.panel.copy()
                    buy_day, sell_day = bars.index[1:]
                    if direction == "buy":
                        bars.loc[buy_day, ["raw_open", "limit_up"]] = [11.0 - distance, 11.0]
                        blocked_turnover = 0.0
                    else:
                        bars.loc[sell_day, ["raw_open", "limit_down"]] = [11.0 + distance, 11.0]
                        blocked_turnover = .25  # Only the first day's buy fills.
                    result = score(self.order, bars, self.period, rules)
                    self.assertAlmostEqual(result["mean_turnover"], blocked_turnover if blocked else unrestricted)

    def test_small_long_position_and_full_liquidation(self):
        days = pd.date_range("2024-01-01", periods=4)
        stock = pd.DataFrame({"open": 13.7, "close": 13.7, "volume": 100}, index=days)
        panel = pd.concat({"a": stock}, names=["symbol", "date"])
        def source(day, s, limits, signals):
            if str(day.date()) == '2024-01-01': return {'a': 1e-8}
            if str(day.date()) == '2024-01-02': assert 0 < s['weights']['a'] < 2e-8
            if str(day.date()) == '2024-01-03': assert s['weights']['a'] == 0.0
            return {}
        score(source, panel, (days[0], days[-1]), self.rules)

    def test_optional_limits_on_new_symbol(self):
        bars = self.panel.rename(index={"sh600000": "sz300001"}, level="symbol").drop(columns=["limit_up", "limit_down"])
        order = self.order
        rules = self.rules.model_copy(update={"price_limits": "directional"})
        full = score(order, bars, self.period, self.rules)["mean_turnover"]
        # Executions at 12 (buy) and 11 (sell). A missing side never blocks the opposite order.
        for fields, expected in [({}, full),
                                 ({"limit_up": [None, 12., None]}, 0.),
                                 ({"limit_up": [None, 11.99, None]}, 0.),
                                 ({"limit_up": [None, None, 11.]}, full),
                                 ({"limit_down": [None, None, 11.]}, .25),
                                 ({"limit_down": [None, None, 11.01]}, .25),
                                 ({"limit_down": [None, 12., None]}, full),
                                 ({"limit_up": [None, 0., None], "limit_down": [None, None, float("inf")]}, full),
                                 ({"limit_up": 12., "limit_down": 11., "no_price_limit": True}, full)]:
            with self.subTest(fields=fields):
                self.assertAlmostEqual(score(order, bars.assign(**fields), self.period, rules)["mean_turnover"], expected)

    def test_limit_check_requires_an_unadjusted_open_for_that_direction(self):
        rules = self.rules.model_copy(update={"price_limits": "directional"})
        bars = self.panel.drop(columns="raw_open")
        with self.assertRaisesRegex(MissingCapability, "missing valid execution open"):
            score(self.order, bars, self.period, rules)
        available = score(self.order, bars.drop(columns=["limit_up", "limit_down"]), self.period, rules)
        self.assertGreater(available["mean_turnover"], 0)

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
        for i, expected in [(1, 0), (2, .25)]:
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
        cash = score(lambda *args: {}, bars, self.period, self.rules)
        self.assertEqual(cash["mean_turnover"], 0)
        with self.assertRaisesRegex(MissingCapability, "sh600000 2024-01-02: missing valid execution open"):
            score(self.order, bars, self.period, self.rules)
