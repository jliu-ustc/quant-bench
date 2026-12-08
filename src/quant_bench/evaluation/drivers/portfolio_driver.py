"""Executed with history.py and portfolio_risk.py in the isolated scoring container."""
import json
import os
import sys
from numbers import Real

out = os.fdopen(os.dup(1), "w", buffering=1)
with open(os.devnull, "w") as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
os.chdir("/bundle")
sys.path.insert(0, "/bundle")
from strategy import compute_weights

market = MarketHistory()
with np.load("/history.npz", allow_pickle=False) as seed:
    frame = pd.DataFrame(seed["values"], columns=seed["fields"].tolist())
    frame["symbol"] = seed["names"].astype(object)[seed["symbols"]]
    frame["date"] = seed["days"].astype(object)[seed["dates"]]
    market._frame = frame[["symbol","date",*seed["fields"].tolist()]]
del frame
for line in sys.stdin:
    date, delta, account, constraints, forecasts = json.loads(line)
    history = market.advance(delta)
    packet = constraints.pop("risk_packet", None)
    if packet is not None:
        estimator = RiskEstimate.unpack(packet)
        exits = account.get("exit_weights", {})
        # Pending exits remain at their current weights for this pretrade estimate.
        constraints["estimate_tracking_error"] = lambda targets: estimator.candidate(targets, exits)
    weights = compute_weights(date, history, account, constraints, forecasts)
    del history
    if not isinstance(weights, dict) or any(not isinstance(k, str) or isinstance(v, bool)
            or not isinstance(v, Real) for k, v in weights.items()):
        raise ValueError("expected a finite weight map")
    out.write(json.dumps({k:float(v) for k,v in weights.items()}, allow_nan=False) + "\n")

