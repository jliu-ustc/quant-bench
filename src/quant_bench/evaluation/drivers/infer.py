"""Runs inside the scoring container. stdin receives only information known as of a call."""
import json
import os
from numbers import Real
import sys
from pathlib import Path


reply = os.fdopen(os.dup(1), "w", buffering=1)
with open(os.devnull, "w") as devnull:
    os.dup2(devnull.fileno(), 1)
    os.dup2(devnull.fileno(), 2)
os.chdir("/bundle")
sys.path.insert(0, str(Path.cwd()))
from predict import predict

market = MarketHistory()
for line in sys.stdin.buffer:
    request = json.loads(line)
    if "since" in request:
        import numpy as np
        size = len(request["ids"]) * len(request["cols"]) * 4
        data = np.frombuffer(sys.stdin.buffer.read(size), dtype="<f4").reshape(-1, len(request["cols"]))
        delta = pd.DataFrame(data, columns=request["cols"])
        delta.insert(0, "date", request["dates"])
        delta.insert(0, "symbol", request["ids"])
        history = market.window(delta, request["since"])
    else:
        history = market.advance(request.pop("rows"))
    values = predict(history, request["as_of"], request["symbols"])
    del history
    if not isinstance(values, dict) or set(values) != set(request["symbols"]):
        raise ValueError("wrong symbol coverage")
    scores = {}
    for symbol, value in values.items():
        scalar = value.item() if hasattr(value, "item") else value
        if isinstance(scalar, bool) or not isinstance(scalar, Real):
            raise ValueError("non-numeric prediction")
        scores[symbol] = float(scalar)
    reply.write(json.dumps(scores, allow_nan=False) + "\n")
