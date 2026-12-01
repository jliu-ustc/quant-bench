from datetime import date
import unittest

from quant_bench.contracts import DataUnavailable, MissingCapability, Trading
from quant_bench.data.policy import BARS, CALENDAR
from quant_bench.data.session import Session
from quant_bench.data.suspensions import confirmed_at_open, REPORT
from quant_bench.evaluation.portfolio import score
from test_benchmark import sample


DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
SYMBOL = "sh600000"
RECORD = {"代码":"600000", "所属市场":"上交所主板", "停牌时间":DAYS[2],
          "停牌截止时间":DAYS[2], "预计复牌时间":DAYS[3], "停牌期限":"连续停牌"}
RULES = Trading(initial_cash=100,max_weight=1,max_turnover=2,buy_fee=0,sell_fee=0)


class History:
    def __init__(self, rows):
        self.rows = rows
        self.lookups = []

    def fetch(self, name, params):
        if name == CALENDAR:
            return [{"trade_date":d} for d in ["2023-12-29", *DAYS]]
        if name == "stock_dividend_cninfo":
            return []
        if name == BARS and params.get("adjust") == "hfq-factor":
            return [{"date": "2023-12-29", "hfq_factor": 1.0}]
        if name == BARS:
            return [dict(date=d, open=o, close=c, high=max(o,c), low=min(o,c), volume=1000)
                    for d,o,c in [("2023-12-29",10,10),(DAYS[0],10,10),(DAYS[1],10,12),(DAYS[3],13,15)]
                    if params["start_date"] <= d.replace("-", "") <= params["end_date"]]
        if name != REPORT:
            raise AssertionError(name)
        self.lookups.append(params["date"])
        if self.rows is None:
            raise DataUnavailable("report unavailable")
        return self.rows


class SuspensionTests(unittest.TestCase):
    def panel(self, rows):
        history = History(rows)
        task = sample("portfolio").model_copy(update={"universe":[SYMBOL]})
        session = Session(task, history, lambda *a, **kw: None)
        session.partition("validation")
        return session, session.execution_panels["validation"], task.validation, history

    def test_realistic_gap_marks_holding_and_trades_on_resumption(self):
        session, panel, dates, history = self.panel([RECORD])
        self.assertEqual(list(panel.source_row_missing), [False,False,True,False])
        sell = """def weights(s):
 if s['date'] == '2024-01-02': return {'sh600000':.5}
 assert s['cash'] == 50 and abs(s['weights']['sh600000'] - 60/110) < 1e-6
 return {}"""
        result = score(sell, panel, dates, RULES, session.confirmed_open_halt)
        self.assertAlmostEqual(result["mean_turnover"], (.5 + 65/110)/3)
        self.assertAlmostEqual(result["arr"], 1.15**84 - 1)
        buy = "def weights(s): return {'sh600000': .5} if s['date']=='2024-01-03' else {}"
        self.assertEqual(score(buy,panel,dates,RULES,session.confirmed_open_halt)["mean_turnover"], 0)
        self.assertEqual(history.lookups, ["20240104"])

    def test_unknown_gap_requires_order(self):
        order = "def weights(s): return {'sh600000':.5} if s['date']=='2024-01-03' else {}"
        for rows, error in [([], MissingCapability), (None, DataUnavailable)]:
            session, panel, dates, history = self.panel(rows)
            score("def weights(s): return {}", panel, dates, RULES, session.confirmed_open_halt)
            self.assertFalse(history.lookups)
            with self.assertRaisesRegex(error, "sh600000 2024-01-04"):
                score(order, panel, dates, RULES, session.confirmed_open_halt)

    def test_only_confirmed_intervals(self):
        d = date.fromisoformat(DAYS[2])
        for fields in [{"停牌时间":"2025-01-01"}, {"代码":"600001"}, {"所属市场":"深交所主板"},
                       {"停牌期限":"盘中停牌"}, {"停牌期限":"停牌一天", "停牌时间":DAYS[0]},
                       {"停牌时间":DAYS[0],"停牌截止时间":None}]:
            self.assertFalse(confirmed_at_open([{**RECORD, **fields}], SYMBOL, d))
        self.assertFalse(confirmed_at_open([RECORD], SYMBOL, date.fromisoformat(DAYS[3])))
