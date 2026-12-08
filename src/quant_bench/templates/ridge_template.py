"""Run with runpy.run_path('/data/baseline/train.py', run_name='__main__')."""
from pathlib import Path
import numpy as np
import pandas as pd

def fit(chunks, alpha=100.0):
    """Stream sufficient statistics. Replace non-finite features with zero before scaling."""
    n = 0
    scale = total = xtx = xty = sy = 0.
    for frame in chunks:
        frame = frame.loc[np.isfinite(frame.y)]
        cols = [c for c in frame if c not in ("y", "date", "symbol")]
        x = frame[cols].to_numpy(dtype=np.float32).astype(np.float64)
        x[~np.isfinite(x)] = 0.
        y = frame.y.to_numpy(dtype=np.float64)
        n += len(y)
        total = total + x.sum(axis=0)
        sy += y.sum()
        xtx = xtx + x.T @ x
        xty = xty + x.T @ y
    if not n:
        raise ValueError("no training labels")
    mean = total / n
    gram = xtx - np.outer(total, mean)
    scale = np.sqrt(np.maximum(gram.diagonal()/n, 0))
    scale[scale < 1e-8] = 1.
    coef = np.linalg.solve(gram / np.outer(scale, scale) + alpha*np.eye(len(cols)),
                           (xty - sy*mean)/scale) / scale
    return dict(cols=np.array(cols), coef=coef, bias=sy/n - mean @ coef)


def predict(history, as_of, symbols):
    with np.load(Path(__file__).with_name("model.npz"), allow_pickle=False) as model:
        frame = history.loc[history.date == as_of].set_index("symbol").loc[symbols, model["cols"]]
        x = frame.to_numpy(dtype=np.float64, copy=True)
        x[~np.isfinite(x)] = 0.
        return dict(zip(symbols, x @ model["coef"] + model["bias"]))


if __name__ == "__main__":
    folder = Path("/work/model")
    folder.mkdir(exist_ok=True)
    model = fit(pd.read_csv("/data/train/features.csv", chunksize=8192))
    np.savez(folder / "model.npz", **model)
    (folder / "predict.py").write_bytes(Path(__file__).read_bytes())
    print("Saved", folder)
