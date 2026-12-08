import unittest
from datetime import date

import pandas as pd

from quant_bench.data.builder.universe import align_constituent_changes, truncate_delisted_members
from quant_bench.data.snapshot.store import metadata_through


class SnapshotLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.days = list(pd.bdate_range("2025-02-28", "2025-03-12").date)
        self.a, self.b, self.c, self.d = date(2025, 3, 3), date(2025, 3, 4), date(2025, 3, 7), date(2025, 3, 10)
        self.members = pd.DataFrame([
            ("csi300", "cn", "old", self.days[0], self.c),
            ("csi300", "cn", "new", self.d, self.days[-1]),
        ], columns=["universe", "market", "symbol", "start_date", "end_date"])

    def test_listing_delisting_and_late_publication(self):
        row = dict(market="cn", symbol="X", name="退市X", list_date=self.b, delist_date=self.d,
                   available_at="2025-02-28T09:00:00+08:00", effective_date=self.days[0], is_st=False)
        df = pd.DataFrame([row, dict(row, effective_date=self.c, is_st=True,
                                     available_at="2025-03-10T10:00:00+08:00")])
        self.assertTrue(metadata_through(df, self.a).empty)
        asof = metadata_through(df, self.c)
        self.assertEqual(list(asof.effective_date), [self.b])
        self.assertTrue(asof.delist_date.isna().all())
        self.assertFalse(asof.iloc[0].is_st)
        self.assertTrue(asof.name.isna().all())
        end = metadata_through(df, self.d)
        self.assertEqual(end.iloc[-1].delist_date, self.d)
        self.assertEqual(end.iloc[-1].effective_date, self.d)
        self.assertTrue(end.iloc[-1].is_st)
        pd.testing.assert_frame_equal(metadata_through(end, self.d), end)

    def test_historical_metadata_for_an_already_delisted_security(self):
        row = dict(market="cn", symbol="retired", list_date=self.days[0], delist_date=self.b,
                   available_at="2025-03-07T09:00:00+08:00", effective_date=self.c, is_st=False)
        result = metadata_through(pd.DataFrame([row]), self.d)
        self.assertEqual((result.iloc[0].effective_date, result.iloc[0].delist_date), (self.c, self.b))

    def test_only_confirmed_gaps_during_listing_are_suspended(self):
        from quant_bench.data.builder.market import confirmed_full_day_halts
        days = pd.date_range("2025-03-01", periods=7)
        missing = pd.Series([True, True, True, True, True, False, True], index=days)
        status = pd.Series([0, 0, None, 1, "0", 0, 0], index=days)
        volume = pd.Series(100.0, index=days).mask(missing)
        result = confirmed_full_day_halts(missing, volume, volume * 5, status, days[1].date(), days[6].date())
        self.assertEqual(result.tolist(), [False, True, False, False, True, False, False])

    def test_zero_volume_quote_needs_halt_confirmation_and_zero_amount(self):
        from quant_bench.data.builder.market import confirmed_full_day_halts
        result = confirmed_full_day_halts(
            pd.Series([False] * 5), pd.Series([0, 0, 0, 10, 0]),
            pd.Series([0, 0, 0, 50, 50]), pd.Series(["0", 1, None, 0, 0]),
        )
        self.assertEqual(result.tolist(), [True, False, False, False, False])

    def test_entry_exit_and_last_trading_day(self):
        result, applied = align_constituent_changes(self.members, self.days, {("csi300", "new"): self.b})
        self.assertEqual(list(result.end_date)[0], self.a)
        self.assertEqual(list(result.start_date)[1], self.b)
        self.assertEqual(len(applied), 1)
        truncated = truncate_delisted_members(self.members, self.days, {"old": self.b, "new": self.a})
        self.assertEqual(list(truncated.symbol), ["old"])
        self.assertEqual(truncated.iloc[0].end_date, self.a)

    def test_merger_successor_enters_on_listing_after_predecessor_exit(self):
        members = self.members.copy()
        members.loc[0, "end_date"] = self.days[0]
        result, applied = align_constituent_changes(
            members, self.days, {}, [("csi300", self.b, ["new"], ["old"])])
        self.assertEqual(result.iloc[0].end_date, self.days[0])
        self.assertEqual(result.iloc[1].start_date, self.b)
        self.assertEqual(applied[0]["removals"], [])

    def test_published_date_can_be_later_than_the_observed_switch(self):
        result, changes = align_constituent_changes(
            self.members, self.days, {("csi300", "new"): self.days[-1]})
        self.assertEqual(len(changes), 1)
        self.assertEqual(result.iloc[0].end_date, self.days[-2])
        self.assertEqual(result.iloc[1].start_date, self.days[-1])

    def test_unconfirmed_batch_is_not_shifted(self):
        other = self.members.copy()
        other["symbol"] = ["another-old", "another-new"]
        group = pd.concat([self.members, other], ignore_index=True)
        same, applied = align_constituent_changes(group, self.days, {("csi300", "new"): self.b})
        pd.testing.assert_frame_equal(same, group)
        self.assertFalse(applied)
        event = ("csi300", self.b, ["new", "another-new"], ["old", "another-old"])
        result, applied = align_constituent_changes(group, self.days, {}, [event])
        self.assertEqual(len(applied), 1)
        self.assertTrue(result[result.symbol.str.endswith("new")].start_date.eq(self.b).all())

