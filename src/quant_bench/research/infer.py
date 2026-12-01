"""Runs inside the scoring container. stdin receives only information known as of a call."""
import json
import os
from numbers import Real
import sys
from pathlib import Path

import pandas as pd

reply = os.fdopen(os.dup(1), "w", buffering=1)
with open(os.devnull, "w") as devnull:
    os.dup2(devnull.fileno(), 1)
    os.dup2(devnull.fileno(), 2)
os.chdir("/bundle")
sys.path.insert(0, str(Path.cwd()))
from predict import predict

records = []
for line in sys.stdin:
    request = json.loads(line)
    records.extend(request["rows"])
    history = pd.DataFrame.from_records(records)
    values = predict(history, request["as_of"], request["symbols"])
    if not isinstance(values, dict) or set(values) != set(request["symbols"]):
        raise ValueError("wrong symbol coverage")
    scores = {}
    for symbol, value in values.items():
        scalar = value.item() if hasattr(value, "item") else value
        if isinstance(scalar, bool) or not isinstance(scalar, Real):
            raise ValueError("non-numeric prediction")
        scores[symbol] = float(scalar)
    reply.write(json.dumps(scores, allow_nan=False) + "\n")
