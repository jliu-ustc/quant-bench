from datetime import datetime
from typing import Literal, get_args
from zoneinfo import ZoneInfo

BarField = Literal["open", "high", "low", "close", "volume"]
FIELDS = get_args(BarField)
BARS = "stock_zh_a_hist_sina"
TENCENT_BARS = "stock_zh_a_hist_tx"
BAOSTOCK_HFQ = "baostock_hfq"
HFQ_SOURCE_OVERRIDES = {"sh689009": BAOSTOCK_HFQ}
CALENDAR = "calendar_trade_date_hist_sina"
SHANGHAI = ZoneInfo("Asia/Shanghai")


def research_visible(available_at, cutoff):
    try:
        stamp = datetime.fromisoformat(available_at)
    except (TypeError, ValueError):
        return False
    return stamp.tzinfo is not None and stamp <= cutoff
