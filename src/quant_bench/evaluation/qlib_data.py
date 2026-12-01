"""Qlib inputs backed exclusively by the current evaluator's Session panel."""
import math
import numpy as np
import pandas as pd
from qlib.backtest.decision import Order

from quant_bench.contracts import MissingCapability
from qlib.backtest.exchange import Exchange
from qlib.config import C
from qlib.data.base import Feature


class PanelField(Feature):
    def load(self, instrument, start_index, end_index, frame):
        # The evaluator supplies exactly one instrument and its stage-bounded calendar.
        return frame[self._name].iloc[start_index:end_index + 1].astype("float32")


class PanelExchange(Exchange):
    def __init__(self, quotes, rules, confirm_halt=None):
        if not hasattr(C, "trade_unit"):
            C.set_region("cn")
        self.quote_df = quotes[["open", "close", "volume"]].copy()
        self.quote_df["suspended"] = quotes["suspended"].eq(True).fillna(False) if "suspended" in quotes else False
        self.quote_df["source_row_missing"] = quotes.get("source_row_missing", False)
        self.quote_df.loc[self.quote_df.suspended, "close"] = np.nan
        self.confirm_halt = confirm_halt
        self.directional = rules.price_limits == "directional"
        if self.directional:
            for field in ("limit_up", "limit_down"):
                self.quote_df[field] = pd.to_numeric(quotes[field], errors="coerce").astype(float) if field in quotes else np.nan
            exempt = quotes["no_price_limit"].eq(True).fillna(False) if "no_price_limit" in quotes else False
            self.quote_df["no_price_limit"] = exempt
        self.quote_df.index = self.quote_df.index.set_names(["instrument", "datetime"])
        super().__init__(codes=list(quotes.index.unique("symbol")), freq="day",
                         deal_price="open",
                         open_cost=rules.buy_fee, close_cost=rules.sell_fee, min_cost=0,
                         impact_cost=0, trade_unit=None)

    def get_quote_from_qlib(self):
        # Exchange calls this hook before building its in-memory quote index.
        self.trade_w_adj_price = False
        self.quote_df = self.quote_df.rename(columns=lambda c: "$" + c)
        self.quote_df["$factor"] = 1.0  # Session supplies unadjusted prices and shares.

    def skip_open(self, symbol, day):
        if self.get_quote_info(symbol, day, day, "$suspended"):
            return True
        if self.get_quote_info(symbol, day, day, "$volume") == 0:
            return True
        opening = self.get_quote_info(symbol, day, day, "$open")
        if opening is None or not math.isfinite(opening) or opening <= 0:
            missing_row = bool(self.get_quote_info(symbol, day, day, "$source_row_missing"))
            if self.confirm_halt and self.confirm_halt(symbol, day, missing_row):
                return True
            raise MissingCapability(f"{symbol} {day.date()}: missing valid execution open")
        return False

    def is_stock_tradable(self, stock_id, start_time, end_time, direction=None):
        if self.skip_open(stock_id, start_time):
            return False
        if self.directional and direction is not None:
            if self.get_quote_info(stock_id, start_time, end_time, "$no_price_limit"):
                return True
            limit = "$limit_up" if direction == Order.BUY else "$limit_down"
            bound = self.get_quote_info(stock_id, start_time, end_time, limit)
            if bound is None or not math.isfinite(bound) or bound <= 0:
                return True
            opening = self.get_quote_info(stock_id, start_time, end_time, "$open")
            return opening < bound if direction == Order.BUY else opening > bound
        return True

    def _get_buy_amount_by_cash_limit(self, trade_price, cash, cost_ratio):
        # Qlib 0.9.7 divides by cost_ratio for its minimum commission model.
        # This bench always has zero minimum commission and permits zero fees.
        return cash / ((1 + cost_ratio) * trade_price)
