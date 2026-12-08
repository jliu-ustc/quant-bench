from datetime import date, datetime, time, timedelta
from typing import Literal, get_args
from zoneinfo import ZoneInfo
from quant_bench.contracts import CandidateError

BarField = Literal["open", "high", "low", "close", "volume"]
FIELDS = get_args(BarField)
BARS = "stock_zh_a_hist_sina"
TENCENT_BARS = "stock_zh_a_hist_tx"
BAOSTOCK_HFQ = "baostock_hfq"
HFQ_SOURCE_OVERRIDES = {"sh689009": BAOSTOCK_HFQ}
CALENDAR = "calendar_trade_date_hist_sina"
SHANGHAI = ZoneInfo("Asia/Shanghai")


def query_bounds(task, symbol, start, end):
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    if symbol not in task.universe or not task.train[0] <= start <= end <= task.train[1]:
        raise CandidateError("Queries must use a task symbol and dates within training.")
    return start, end


def research_as_of(task, as_of):
    decision = task.research_deadline
    if as_of is not None:
        try:
            if len(as_of) == 10:
                decision = datetime.combine(date.fromisoformat(as_of), time.min, SHANGHAI)
            else:
                decision = datetime.fromisoformat(as_of)
        except (TypeError, ValueError) as exc:
            raise CandidateError("invalid research cutoff") from exc
        if decision.tzinfo is None or decision > task.research_deadline:
            raise CandidateError("invalid research cutoff")
    day = decision.astimezone(SHANGHAI).date()
    if day == date.min:
        raise CandidateError("invalid research cutoff")
    return datetime.combine(day - timedelta(days=1), time.max, SHANGHAI)


def research_visible(available_at, cutoff):
    try:
        stamp = datetime.fromisoformat(available_at)
    except (TypeError, ValueError):
        return False
    return stamp.tzinfo is not None and stamp <= cutoff
