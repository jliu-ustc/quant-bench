"""Executed in the strategy container. Only the caller advances the clock."""
import json
import os
import sys
from numbers import Real
import pandas as pd

out = os.fdopen(os.dup(1), "w", buffering=1)
with open(os.devnull, "w") as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
os.chdir("/bundle")
sys.path.insert(0, "/bundle")
fraction_only = len(sys.argv) > 1 and sys.argv[1] == "fraction"
if fraction_only:
    from strategy import rebalance_fraction
else:
    from strategy import compute_weights

rows = []
for request in sys.stdin:
    date, delta, portfolio, constraints, signals = json.loads(request)
    rows.extend(delta)
    history = pd.DataFrame.from_records(rows)
    if fraction_only:
        alpha = rebalance_fraction(date, history, portfolio, signals, constraints)
        if isinstance(alpha, bool) or not isinstance(alpha, Real):
            raise ValueError("expected a scalar")
        out.write(json.dumps(float(alpha), allow_nan=False) + "\n")
        continue
    weights = compute_weights(date, history, portfolio, constraints, signals)
    if not isinstance(weights, dict) or any(not isinstance(k, str) or isinstance(v, bool) or
                                            not isinstance(v, Real) for k, v in weights.items()):
        raise ValueError("expected a finite weight map")
    out.write(json.dumps({k: float(v) for k, v in weights.items()}, allow_nan=False) + "\n")
