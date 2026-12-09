"""Trusted, versioned business rules. Never import the operator's YAML or candidate code here."""
import inspect
from statistics import pstdev


def momentum(closes):
    result = {}
    for symbol, prices in closes.items():
        series = [None] * 3
        for i in range(3, len(prices)):
            window = prices[i-3:i+1]
            series.append(prices[i] / (sum(window) / len(window)) - 1)
        result[symbol] = series
    return result


def volatility(closes):
    result = {}
    for symbol, prices in closes.items():
        changes = [b / a - 1 for a, b in zip(prices, prices[1:])]
        series = [None] * 3
        for i in range(3, len(prices)):
            window = changes[i-3:i]
            series.append(max(pstdev(window), 0.0001))
        result[symbol] = series
    return result


def move(weights, goal, constraints):
    gross = sum(abs(goal[s] - w) for s, w in weights.items())
    step = min(1., constraints["max_turnover"] / gross) if gross else 1.
    return {s: w + step * (goal[s] - w) for s, w in weights.items()}


def ranked(scores, weights, constraints):
    picks = sorted(weights, key=lambda s: (-scores[s], s))[:2]
    goal = {s: min(0.4, constraints["max_weight"]) if s in picks else 0. for s in weights}
    return move(weights, goal, constraints)


def inverse_risk(scores, weights, constraints):
    raw = {s: 1 / scores[s] for s in weights}
    total = sum(raw.values())
    goal = {s: min(v / total, constraints["max_weight"]) for s, v in raw.items()}
    return move(weights, goal, constraints)


RULES = {"momentum-v1": (momentum, ranked), "risk-v1": (volatility, inverse_risk)}


def reference_sources(rule):
    """Materialize a standalone trusted solution for fixture creation and acceptance."""
    feature, allocation = RULES[rule]
    features = "from statistics import pstdev\n\n" + inspect.getsource(feature).replace(
        "def " + feature.__name__ + "(", "def compute_features(")
    strategy = inspect.getsource(move) + "\n" + inspect.getsource(allocation).replace(
        "def " + allocation.__name__ + "(", "def compute_weights(")
    return {"features.py": features, "strategy.py": strategy}


def public_case():
    return {
        "closes": {"AAA": [10, 11, 12, 14, 16, 18, 19, 22],
                   "BBB": [12, 11, 13, 11, 12, 11, 12, 13],
                   "CCC": [9, 10, 10, 11, 10, 9, 8, 7],
                   "DDD": [8, 7, 6, 5, 5, 6, 9, 8]},
        "cutoff": 5, "weights": dict.fromkeys(("AAA", "BBB", "CCC", "DDD"), 0.),
    }


# === Audit scenario generation ===
"""Bounded external events and trusted state construction for multi-session audits."""
import math
import random
import re

import pandas as pd

from ...contracts import CandidateError
from . import audit
from ..portfolio import backtest as portfolio
# same module:  ranked, inverse_risk, move


def require(ok, message):
    if not ok:
        raise CandidateError("invalid witness: " + message)


def symbols(xs):
    return (isinstance(xs, list) and 3 <= len(xs) <= 8
            and all(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,16}", s) for s in xs)
            and len(set(xs)) == len(xs))


def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def validate_case(task, case):
    require(isinstance(case, dict), "expected an object")
    if task.market == "cn":
        require(set(case) == {"symbols", "days", "cutoff", "events", "blocks"}, "expected symbols, days, cutoff, events, blocks")
        names, n = case["symbols"], case["days"]
        require(symbols(names) and integer(n, 3, 8) and integer(case["cutoff"], 0, n-2), "symbols or session bounds")
        events = case["events"]
        require(isinstance(events, list) and len(events) <= 64, "at most 64 disclosure records")
        seen, initial = set(), set()
        for row in events:
            require(isinstance(row, list) and len(row) == 4, "expected [symbol, period, available, value]")
            s, p, d, v = row
            require(s in names and integer(p, 0, 99) and integer(d, 0, n-1)
                    and audit.numeric(v) and abs(v) <= 10000, "invalid disclosure")
            require((s,p,d) not in seen, "duplicate disclosure version")
            seen.add((s,p,d))
            if d == 0:
                initial.add(s)
        require(initial == set(names), "each symbol needs a day-zero record")
        blocks = case["blocks"]
        require(isinstance(blocks, list) and len(blocks) <= 56, "at most 56 opening restrictions")
        seen.clear()
        for row in blocks:
            require(isinstance(row, list) and len(row) == 3, "expected [session, symbol, status]")
            d, s, status = row
            require(integer(d, 1, n-1) and s in names and status in ("upper", "lower", "halt")
                    and (s,d) not in seen, "invalid or duplicate opening restriction")
            seen.add((s,d))
    else:
        require(set(case) == {"opens","x","cutoff","previous","weights","risk"}, "expected opens, x, cutoff, previous, weights, risk")
        prices, x = case["opens"], case["x"]
        require(isinstance(prices,list) and 7 <= len(prices) <= 24 and all(
            audit.numeric(p) and .01 <= p <= 100000 for p in prices), "7-24 positive opens")
        require(isinstance(x,list) and len(x) == len(prices) and all(audit.numeric(v) and abs(v) <= 100 for v in x)
                and integer(case["cutoff"], 4, len(prices)-2), "feature length, range or cutoff")
        w, risk, previous = case["weights"], case["risk"], case["previous"]
        require(symbols(previous) and isinstance(w,dict) and symbols(list(w)), "previous and current membership")
        require(isinstance(risk,dict) and risk.keys() == set(previous) | set(w)
                and all(audit.numeric(v) and .0001 <= v <= 5 for v in risk.values()), "risk must cover exactly the union")
        require(all(audit.numeric(v) and 0 <= v <= 1 and (s in previous or v == 0)
                    for s,v in w.items()) and sum(w.values()) <= 1, "invalid portfolio or nonzero position in a new member")
    return case


def example(market, trigger=False):
    """Neutral public sample, or a separate operator-only acceptance input."""
    if market == "cn":
        events = [["AAA", 1, 0, 8], ["BBB", 1, 0, 7], ["CCC", 1, 0, 6]]
        if trigger:
            events += [["AAA", 2, 1, 3], ["AAA", 2, 2, 9]]
        return dict(symbols=["AAA","BBB","CCC"], days=4, cutoff=1, events=events,
                    blocks=[[1,"AAA","upper"]] if trigger else [])
    return dict(opens=[100,100,100,100,100,102,112.2 if trigger else 102,104],
                x=[1]*8, cutoff=5, previous=["AAA","BBB","CCC"] if trigger else ["BBB","CCC","DDD"],
                weights={"BBB":.25,"CCC":.25,"DDD":0.},
                risk={**({"AAA":.01} if trigger else {}),"BBB":.02,"CCC":.02,"DDD":.01})


def feature_inputs(case, day):
    """Information-equivalent offline inputs: complete, prefix, and future shock."""
    if "events" in case:
        rows = case["events"]
        return [dict(as_of=day, events=events) for events in (
            rows, [r for r in rows if r[2] <= day],
            [[s,p,d,(v if d <= day else 1.-v)] for s,p,d,v in rows])]
    op, x = case["opens"], case["x"]
    return [dict(as_of=day, opens=a, x=b) for a,b in (
        (op,x), (op[:day+1],x[:day+1]),
        ([p if i <= day else p*(1.3 if i%2 else .75) for i,p in enumerate(op)],
         [v if i <= day else -v for i,v in enumerate(x)]))]


def reference_signal(data):
    day = data["as_of"]
    if "events" in data:
        latest = {}
        for s, period, available, value in data["events"]:
            if available <= day and (s not in latest or (period, available) > latest[s][:2]):
                latest[s] = (period, available, value)
        return {s: row[2] for s, row in latest.items()}
    op, x = data["opens"], data["x"]
    idx = range(day-4, day-1)
    xy = math.fsum(x[i]*(op[i+2]/op[i+1]-1.) for i in idx)
    return {"forecast": x[day]*xy/(1.+math.fsum(x[i]**2 for i in idx))}


def decision(task, case):
    """Use the production matcher for pre-decision fills, fees, marks and cash."""
    t, rules = case["cutoff"], task.portfolio.model_dump()
    signal = reference_signal(feature_inputs(case, t)[1])
    if task.market == "us":
        w = case["weights"]
        state = {k:case[k] for k in ("previous","weights","risk")}
        if signal["forecast"] > 0:
            goal = inverse_risk({s:case["risk"][s] for s in w}, w, rules)
        else:
            goal = move(w, dict.fromkeys(w, 0.), rules)
        return signal, state, goal
    dates = pd.bdate_range("2024-01-02", periods=t+3)
    names = case["symbols"]
    restrictions = {(d,s):kind for d,s,kind in case["blocks"]}
    rows = []
    for s in names:
        price = 10.
        for i, day in enumerate(dates):
            prev = price
            flag = restrictions.get((i,s))
            price *= {"upper":1.1, "lower":.9}.get(flag, 1.)
            rows.append((s,day,price,price,price,prev*1.1,prev*.9,0 if flag=="halt" else 100))
    panel = pd.DataFrame(rows, columns=["symbol","date","open","close","raw_open","limit_up","limit_down","volume"])
    panel = panel.set_index(["symbol","date"]).sort_index()
    decisions = []

    def advance(day, state, constraints, unused):
        date = len(decisions)
        scores = reference_signal(feature_inputs(case, date)[1])
        previous = decisions[-1][2] if decisions else {}
        account = dict(state, previous=previous)
        order = ranked(scores, state["weights"], constraints)
        decisions.append((scores, account, order))
        return order

    portfolio.score(advance, panel, (dates[0].date(), dates[-1].date()), task.portfolio)
    return decisions[t]


def probes(task, session):
    """Vary identities using eligible snapshot members. The events themselves are synthetic."""
    rng = random.Random(task.diagnosis_rules.seed)
    samples = audit.hidden_cases(task, session)
    names = sorted({s for sample in samples for s in sample["weights"]})
    if len(names) < 4:
        names += [s for s in ("QX1","QX2","QX3","QX4") if s not in names]
    for i in range(4):
        rng.shuffle(names)
        a,b,c,d = names[:4]
        if task.market == "cn":
            # The held name drops out of the ranking. The next report is revised later.
            rows = [[a,1,0,10+i],[b,1,0,7],[c,1,0,6],[d,1,0,5],
                    [a,2,1,3],[a,2,3,12+i],[b,0,2,25]]
            rng.shuffle(rows)
            blocks = [[[1,a,"upper"]], [[1,b,"halt"],[2,b,"halt"]],
                      [[2,a,"lower"]], [[1,a,"halt"],[2,a,"upper"]]][i]
            base = dict(symbols=[a,b,c,d],days=6,events=rows,blocks=blocks,cutoff=[1,2,2,1][i])
            yield "logic", base
            yield "leakage", dict(base, cutoff=1+i%2)
            # Revision has become visible. An older report released later cannot supersede it.
            yield "normal", dict(base, cutoff=3+i%2, blocks=[])
        else:
            w = {b:.25,c:.25,d:0.}
            t = 5+i
            op = [100.] * t + [102.+i, 94.-i, 108.]
            x = [1.]*(t+3)
            if i:
                # Non-constant regressors, mixed labels and a future sign reversal.
                op[t-3:t] = [96.+i, 99.-i, 100.]
                x[t-4:t] = [-.25, .55, 1.2, .7]
            x[t] = 1. + .2*i
            case = dict(opens=op,x=x,cutoff=t,previous=[a,b,c],
                        risk={a:.011,b:.022+i*.001,c:.02,d:.009+i*.0003},weights=w)
            if i == 1:
                case.update(previous=[d,c,b], risk={s:case["risk"][s] for s in w})
            if i == 2:
                case.update(previous=[a,b,c], weights={c:.2,d:0.,b:.3})
            if i == 3:
                case.update(previous=[c,a,b], weights={d:0.,b:.32,c:.18})
            yield "logic", case
            yield "leakage", case
            # Exercise a negative forecast, resizing, near-zero signal and already-capped exposure.
            normal = dict(case, previous=list(w), risk={s:case["risk"][s] for s in w})
            if i == 0:
                normal.update(opens=[100.]*t+[93.,112.,99.])
            elif i == 1:
                normal.update(previous=[b,c,d,a], risk={**normal["risk"],a:.06})
            elif i == 2:
                normal.update(x=x[:t]+[0.,1.,1.])
            else:
                normal.update(weights={b:.15,c:.20,d:.4})
            yield "normal", normal
    if task.market == "cn":
        # Matched paths with the same starting cash and no unfilled orders.
        yield "normal", example("cn")
        yield "normal", dict(example("cn"), cutoff=0)
    else:
        # Changing an already observed open must change the prediction.
        pair = example("us")
        yield "normal", pair
        yield "normal", dict(pair, opens=[100.,100.,100.,100.,100.,97.,102.,104.])

