"""Train a return predictor and submit the same daily inference function used in validation."""
from functools import lru_cache
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

METHODS = ("single", "ols", "ridge", "lightgbm", "xgboost", "mlp", "gru", "transformer", "ensemble")
DEEP = ("mlp", "gru", "transformer")
ENSEMBLE = ("ridge", "lightgbm", "xgboost", *DEEP)
STEPS = 5
SEED = 1207


def windows(frame, cols, rows):
    """Gather trailing observations without crossing symbol boundaries."""
    data = frame[cols].to_numpy(dtype="float32")
    indices = rows[:, None] - np.arange(STEPS - 1, -1, -1)
    starts = rows - frame.groupby("symbol", sort=False).cumcount().to_numpy()[rows]
    return data[np.maximum(starts[:, None], indices)]


def standardize(x, mean, scale):
    return np.clip((np.nan_to_num(x, nan=0., posinf=0., neginf=0.) - mean) / scale, -8., 8.).astype("float32")


def network(kind, dim):
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(dim, 24)
            self.out = nn.Linear(24, 1)
            if kind == "gru":
                self.core = nn.GRU(24, 24, batch_first=True)
            if kind == "transformer":
                self.pos = nn.Parameter(torch.randn(1, STEPS, 24) * .02)
                self.core = nn.TransformerEncoderLayer(24, 4, 48, dropout=0., batch_first=True)

        def forward(self, x):
            z = torch.relu(self.input(x))
            if kind == "gru":
                z, _ = self.core(z)
            elif kind == "transformer":
                z = self.core(z + self.pos)
            return self.out(z[:, -1]).flatten()

    return Model()


def fit(method, folder):
    train = "/data/train/features.csv"
    numeric = {c:"float32" for c in pd.read_csv(train, nrows=0).columns if c not in ("symbol","date")}
    frame = pd.read_csv(train, dtype=numeric).sort_values(["symbol", "date"], ignore_index=True)
    cols = [c for c in frame if c not in ("date", "symbol", "y")]
    rows = np.flatnonzero(np.isfinite(frame.y.to_numpy()))
    if not len(rows):
        raise ValueError("no finite training labels")
    # One deterministic training sample per run, shared by every component of an ensemble.
    rng = np.random.default_rng(SEED)
    if len(rows) > 32768:
        rows = np.sort(rng.choice(rows, 32768, replace=False))
    x, y = windows(frame, cols, rows), frame.y.to_numpy(dtype="float32")[rows]
    z = np.nan_to_num(x[:, -1], nan=0., posinf=0., neginf=0.)
    mean, scale = z.mean(0, dtype="float64"), z.std(0, dtype="float64")
    scale[scale < 1e-7] = 1.
    x = standardize(x, mean, scale)
    methods = ENSEMBLE if method == "ensemble" else (method,)
    np.savez(folder / "scaling.npz", mean=mean, scale=scale)
    (folder / "schema.json").write_text(json.dumps(dict(columns=cols, methods=methods)))
    for name in methods:
        if name in DEEP:
            import torch
            torch.manual_seed(SEED)
            torch.set_num_threads(1)
            model = network(name, len(cols))
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            xx, yy = torch.from_numpy(x), torch.from_numpy(y) * 100.
            for _ in range(3):
                for indices in torch.randperm(len(rows)).split(256):
                    opt.zero_grad()
                    (model(xx[indices]) - yy[indices]).square().mean().backward()
                    opt.step()
            torch.save(model.state_dict(), folder / f"{name}.pt")
        elif name != "single":
            if name == "lightgbm":
                from lightgbm import LGBMRegressor
                model = LGBMRegressor(n_jobs=1, n_estimators=35, num_leaves=15, random_state=SEED, verbosity=-1)
            elif name == "xgboost":
                from xgboost import XGBRegressor
                model = XGBRegressor(n_jobs=1, n_estimators=35, max_depth=4, random_state=SEED, tree_method="hist")
            else:
                from sklearn.linear_model import LinearRegression, Ridge
                model = Ridge(alpha=100.) if name == "ridge" else LinearRegression()
            model.fit(x[:, -1], y)
            (folder / f"{name}.pkl").write_bytes(pickle.dumps(model))


@lru_cache(maxsize=1)
def load_model(folder):
    schema = json.loads((folder / "schema.json").read_text())
    with np.load(folder / "scaling.npz") as f:
        mean, scale = f["mean"], f["scale"]
    models = {}
    for name in schema["methods"]:
        if name in DEEP:
            import torch
            model = network(name, len(mean))
            model.load_state_dict(torch.load(folder / f"{name}.pt", weights_only=True, map_location="cpu"))
            models[name] = model.eval()
        elif name != "single":
            models[name] = pickle.loads((folder / f"{name}.pkl").read_bytes())
        else:
            models[name] = None
    return schema["columns"], mean, scale, models


def predict(history, as_of, symbols):
    cols, mean, scale, models = load_model(Path(__file__).parent)
    frame = history.sort_values(["symbol", "date"], ignore_index=True)
    today = frame.loc[frame.date == as_of, ["symbol"]].reset_index().set_index("symbol")
    rows = today.loc[symbols, "index"].to_numpy()
    x = standardize(windows(frame, cols, rows), mean, scale)
    signals = []
    for name, model in models.items():
        if name in DEEP:
            import torch
            with torch.no_grad():
                signals.append(model(torch.from_numpy(x)).numpy() / 100.)
        elif name == "single":
            signals.append(-x[:, -1, cols.index("ROC5")])
        else:
            signals.append(model.predict(x[:, -1]))
    return dict(zip(symbols, np.mean(signals, axis=0).astype(float), strict=True))


def training_script(method):
    if method not in METHODS:
        raise ValueError(f"unknown prediction method {method}")
    source = Path(__file__).read_text()
    return ("from pathlib import Path\nimport runpy\np=Path('/work/model')\np.mkdir(exist_ok=True)\n"
            + f"(p/'predict.py').write_text({source!r})\nrunpy.run_path(str(p/'predict.py'))['fit']({method!r},p)")
