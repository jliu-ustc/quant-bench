import math
import pandas as pd
from qlib.backtest.decision import Order
from qlib.backtest.account import Account
from .qlib_data import PanelExchange
from quant_bench.contracts import CandidateError, MissingCapability
from .execution import Worker
from .metrics import performance


def score(source, panel, period, rules, confirm_halt=None, signal_close=None):
    close = panel.close.unstack("symbol")
    signals = close if signal_close is None else signal_close
    returns = signals.pct_change(fill_method=None)
    forecast = -signals.pct_change(5, fill_method=None)
    dates = close.loc[str(period[0]):str(period[1])].index
    symbols = sorted(close.columns)
    exchange = PanelExchange(panel.loc[(slice(None), dates[1:]), :], rules, confirm_halt)
    account = Account(init_cash=rules.initial_cash, benchmark_config={"benchmark": None})
    position = account.current_position
    registrations = {}
    entitlements = {}
    if "distributions" in panel:
        for (symbol, _), events in panel.loc[(slice(None), dates), "distributions"].items():
            for event in events:
                registrations.setdefault(event.record, set()).add(symbol)
    with Worker(source) as worker:
        for day, following in zip(dates[:-1], dates[1:]):
            for symbol in registrations.get(day, ()):
                entitlements[day, symbol] = position.get_stock_amount(symbol)
            current = dict.fromkeys(symbols, 0.0)
            current.update(position.get_stock_weight_dict(only_stock=False))
            state = {"date": str(day.date()), "cash": position.get_cash(), "weights": current,
                     "limits": rules.model_dump(), "predictions": forecast.loc[day].dropna().to_dict(),
                     "history": {s: returns.loc[:day, s].dropna().tail(20).tolist() for s in symbols}}
            weights = worker.call("weights", state)
            if not isinstance(weights, dict) or set(weights)-set(symbols):
                raise CandidateError("invalid weight map")
            if any(type(v) not in (int,float) or not math.isfinite(v) or not 0 <= v <= rules.max_weight
                   for v in weights.values()) or sum(weights.values()) > 1+1e-9:
                raise CandidateError("budget or position cap exceeded")
            if sum(abs(weights.get(s,0)-current[s]) for s in symbols) > rules.max_turnover+1e-9:
                raise CandidateError("turnover cap exceeded")
            bars = panel.xs(following, level="date")
            if "distributions" in bars:
                mark = bars.reference
                for symbol, events in bars.distributions.items():
                    for event in events:
                        held = entitlements.get((event.record, symbol), 0)
                        if held and event.shares:
                            raise MissingCapability(f"{symbol} {following.date()}: unsupported stock distribution")
                        position.position["cash"] += held * float(event.cash)
                    if events and position.get_stock_amount(symbol):
                        position.update_stock_price(symbol, mark[symbol])
            else:
                mark = close.loc[:day].ffill().iloc[-1]
            # Weights were frozen at decision close. Size after ex-date bookkeeping.
            account_value = position.calculate_value()
            buys = []
            for symbol in symbols:
                target = weights.get(symbol, 0)
                if target and pd.isna(mark[symbol]):
                    if exchange.skip_open(symbol, following):
                        continue
                    raise MissingCapability(f"{symbol} {day.date()}: missing decision close")
                quantity = target * account_value / mark[symbol] if target else 0.0
                delta = quantity - position.get_stock_amount(symbol)
                if abs(delta) < 1e-8:
                    continue
                direction = Order.BUY if delta > 0 else Order.SELL
                order = Order(symbol, abs(delta), direction, following, following)
                if not exchange.check_order(order):
                    continue
                if direction == Order.SELL:
                    exchange.deal_order(order, trade_account=account)
                else:
                    buys.append(order)
            required = sum(order.amount * bars.at[order.stock_id, "open"] for order in buys) * (1 + rules.buy_fee)
            scale = min(1.0, position.get_cash() / required) if required else 0.0
            for order in buys:
                order.amount *= scale
                exchange.deal_order(order, trade_account=account)
            account.update_current_position(following, following, exchange)
            account.update_portfolio_metrics(following, following)
    report = account.portfolio_metrics.generate_portfolio_metrics_dataframe()
    return performance([rules.initial_cash, *report["account"]], report["turnover"])
