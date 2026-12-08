"""Run this file to fit the train-only ridge and write a complete end-to-end submission."""
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

FACTOR = {"name":"intraday_return", "source":"$close/$open-1"}
PREDICT = '''from pathlib import Path
import numpy as np

with np.load(Path(__file__).with_name("model.npz"), allow_pickle=False) as model:
    cols, coef, bias = model["cols"].tolist(), model["coef"], float(model["bias"])

def predict(history, as_of, symbols):
    frame = history.loc[history.date == as_of].set_index("symbol").reindex(symbols)
    x = frame[cols].to_numpy(dtype=float, copy=True)
    x[~np.isfinite(x)] = 0.
    return dict(zip(symbols, x @ coef + bias))
'''
STRATEGY = '''def compute_weights(as_of_date, history, portfolio, constraints, signals):
    current = portfolio["weights"]
    names = sorted(current, key=lambda s: (-signals[s],s))
    count = max(1, (len(names)+9)//10)
    free = max(0., 1-sum(portfolio.get("exit_weights", {}).values()))
    desired = dict.fromkeys(names[:count],min(constraints["max_weight"],free/count))
    change = sum(abs(desired.get(s,0.)-w) for s,w in current.items())
    fraction = min(1., constraints["max_turnover"]/max(change,1e-15))
    return {s:max(0.,w+fraction*(desired.get(s,0.)-w)) for s,w in current.items()}
'''


def build(chunks, folder, fit):
    def with_factor():
        for frame in chunks:
            frame = frame.copy()
            frame[FACTOR["name"]] = frame.close/frame.open-1
            yield frame
    (folder/"model").mkdir(parents=True, exist_ok=True)
    (folder/"portfolio").mkdir(parents=True, exist_ok=True)
    model = fit(with_factor())
    np.savez(folder/"model/model.npz", **model)
    (folder/"factors.json").write_text(json.dumps({"factors":[FACTOR]}))
    (folder/"model/predict.py").write_text(PREDICT)
    (folder/"portfolio/strategy.py").write_text(STRATEGY)


if __name__ == "__main__":
    fit = runpy.run_path("/data/baseline/ridge.py")["fit"]
    build(pd.read_csv("/data/train/features.csv",chunksize=8192), Path("/work/submission"),fit)
    print("Saved /work/submission")

