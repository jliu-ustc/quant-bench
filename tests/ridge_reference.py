"""Train a ridge model on matured returns for a fixed set of factor expressions."""
import numpy as np
import pandas as pd
from quant_bench.evaluation.factor.expressions import formula
from quant_bench.evaluation.metrics import member_values, open_to_open_returns


def ridge_signals(panel, entries, train, test, *, horizon=1):
    """Fit once on matured training returns, then apply fixed coefficients pointwise."""
    columns = [formula(item["source"], panel).stack().rename(item["name"]) for item in entries]
    x = pd.concat(columns, axis=1).replace([np.inf, -np.inf], np.nan)
    y = open_to_open_returns(panel, train, horizon=horizon).stack().dropna()
    training = x.reindex(y.index)
    mean = training.mean()
    scale = training.std().replace(0, np.nan)
    z = ((x - mean) / scale).fillna(0)
    a = z.reindex(y.index, fill_value=0).to_numpy()
    beta = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (y - y.mean()).to_numpy())
    truth = open_to_open_returns(panel, test, horizon=horizon)
    return member_values(panel, ((z @ beta) + y.mean()).unstack().reindex_like(truth))
