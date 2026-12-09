"""Deterministic single-expression baselines. Fit on train, select on validation, test once."""
import random

import numpy as np
from qlib.contrib.data.loader import Alpha158DL

from quant_bench.evaluation.factor.expressions import formula
from quant_bench.evaluation.factor.mining import validate_expression

METHODS = ("alpha158", "grid", "gp", "ridge")
SEED = 1207


def alpha158():
    return list(Alpha158DL.get_feature_config()[0])


def grid():
    for n in (1, 2, 3, 5, 8, 10, 15, 20, 40, 60):
        yield f"1-$close/Ref($close,{n})"
        yield f"$close/Ref($close,{n})-1"
        yield f"Mean($open/$close-1,{n})"
        yield f"Mean(($high-$low)/$close,{n})"
        if n > 1:
            yield f"-Std($close/Ref($close,1)-1,{n})"
            yield f"$volume/(Mean($volume,{n})+1)"
            yield f"($close-Min($low,{n}))/(Max($high,{n})-Min($low,{n})+1e-6)"


def genetic_programming(fitness, *, seed=SEED):
    """Elitism, subtree crossover and mutation of a bounded formula tree."""
    rng = random.Random(seed)
    atoms = list(grid())
    population = rng.sample(atoms, 16)
    archive = {}
    for generation in range(4):
        archive.update((expr, fitness(expr)) for expr in population)
        if generation == 3:
            break
        parents = sorted(archive, key=lambda expr: (-archive[expr], expr))[:6]
        children = {}
        for _ in range(200):
            left, right = rng.sample(parents, 2)
            if rng.random() < .45:
                right = rng.choice(atoms)
            child = f"({left}){rng.choice('+-*')}({right})"
            if rng.random() < .35:
                child = f"{rng.choice(['Mean','Rank','Delta'])}({child},{rng.choice([3,5,10,20])})"
            if len(child) <= 512 and child not in archive:
                children[child] = None
            if len(children) == 16:
                break
        population = list(children)
    return list(archive)


RIDGE_FEATURES = ("$open/$close-1", "$close/Ref($close,5)-1", "$close/Ref($close,20)-1",
                  "($high-$low)/$close", "Std($close/Ref($close,1),10)",
                  "$volume/(Mean($volume,20)+1)", "$open/Ref($close,1)-1",
                  "Mean($close/$open-1,5)")


def ridge(bars, labels):
    """Fit a standardized ridge path. A constant intercept cannot affect ranks."""
    x = np.column_stack([formula(s, bars).reindex_like(labels).to_numpy(dtype=float).ravel()
                         for s in RIDGE_FEATURES])
    y = labels.to_numpy(dtype=float).ravel()
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    if ok.sum() <= x.shape[1]:
        raise ValueError("insufficient finite training rows for ridge")
    x, y = x[ok], y[ok]
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    x = (x - x.mean(axis=0)) / scale
    y = y - y.mean()
    gram, rhs = x.T @ x / len(y), x.T @ y / len(y)
    for alpha in (1e-5, 1e-4, .001, .01, .1, 1., 10., 100.):
        beta = np.linalg.solve(gram + alpha * np.eye(len(scale)), rhs) / scale
        if not np.any(beta):
            continue
        beta /= np.abs(beta).max()
        yield "+".join(f"({w:.8g})*({s})" for w, s in zip(beta, RIDGE_FEATURES, strict=True))


def train_ic(frame, labels):
    """Mean of daily signed Spearman correlations on exactly the paired observations."""
    x = frame.reindex_like(labels).where(labels.notna())
    y = labels.where(x.notna())
    a, b = x.rank(axis=1), y.rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    norm = np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
    daily = (a*b).sum(axis=1) / norm.where(norm > 0)
    if daily.notna().sum() < .9 * len(labels):
        return -np.inf
    return float(daily.mean())


def shortlist(bars, labels, methods=METHODS, budget=5):
    scores = {}
    def fitness(expr):
        if expr not in scores:
            validate_expression(expr)
            scores[expr] = train_ic(formula(expr, bars), labels)
        return scores[expr]

    candidates = {"alpha158": alpha158, "grid": grid,
                  "gp": lambda: genetic_programming(fitness), "ridge": lambda: ridge(bars, labels)}
    result = {}
    for method in methods:
        pool = list(dict.fromkeys(candidates[method]()))
        ranked = sorted(pool, key=lambda s: (-fitness(s), s))
        top = [dict(source=s, train_ic=scores[s]) for s in ranked if np.isfinite(scores[s])][:budget]
        result[method] = dict(searched=len(pool), shortlist=top)
        print(method, len(pool), "train candidates,", len(top), "shortlisted", flush=True)
    return result


def select(shortlisted, score):
    """No test callbacks or test inputs are available in this step."""
    for method in shortlisted.values():
        for entry in method["shortlist"]:
            entry["validation"] = score(entry["source"])
        valid = [r for r in method["shortlist"] if r["validation"] is not None]
        winner = max(valid, key=lambda r: r["validation"], default=None)
        method["selected"] = winner["source"] if winner else None


def training_values(expression, bars):
    """Vectorized training proxy for the fixed search grammar on daily stock columns."""
    import ast
    import operator
    import re
    import pandas as pd
    fields = bars.attrs["fields"]

    def rolling(x, n):
        return x.rolling(n, min_periods=1)

    def linear(x, n, mode):
        # Pair each observed price with its date so missing entries remain missing.
        t = pd.DataFrame(np.broadcast_to(np.arange(len(x))[:, None], x.shape), index=x.index, columns=x.columns).where(x.notna())
        rx, rt = rolling(x, n), rolling(t, n)
        cov = rx.cov(t)
        slope = cov.div(rt.var().replace(0., np.nan))
        if mode == "slope":
            return slope
        if mode == "resi":
            return x - rx.mean() - slope * (t - rt.mean())
        return cov.pow(2).div((rx.var() * rt.var()).replace(0., np.nan))

    def extrema(x, n, high):
        # First occurrence, with positions counted from one within the actual trailing window.
        values = x.to_numpy()
        pad = np.pad(values, ((n-1, 0), (0, 0)), constant_values=np.nan)
        chunks = np.lib.stride_tricks.sliding_window_view(pad, n, axis=0)
        out = np.empty(values.shape)
        for start in range(0, len(x), 16):
            window = chunks[start:start+16]
            safe = np.where(np.isnan(window), -np.inf if high else np.inf, window)
            out[start:start+16] = (safe.argmax(-1) if high else safe.argmin(-1)) + 1
        out -= np.maximum(0, (n-1)-np.arange(len(x)))[:, None]
        return pd.DataFrame(out, index=x.index, columns=x.columns).where(rolling(x,n).count()>0)

    ops = dict(Log=np.log, Abs=np.abs, Less=np.minimum, Greater=np.maximum,
               Ref=lambda x,n:x.shift(n), Delta=lambda x,n:x.diff(n),
               Mean=lambda x,n:rolling(x,n).mean(), Std=lambda x,n:rolling(x,n).std(),
               Min=lambda x,n:rolling(x,n).min(), Max=lambda x,n:rolling(x,n).max(),
               Sum=lambda x,n:rolling(x,n).sum(), Rank=lambda x,n:rolling(x,n).rank(pct=True),
               Quantile=lambda x,n,q:rolling(x,n).quantile(q),
               Corr=lambda x,y,n:rolling(x,n).corr(y),
               Slope=lambda x,n:linear(x,n,"slope"), Rsquare=lambda x,n:linear(x,n,"r2"),
               Resi=lambda x,n:linear(x,n,"resi"), IdxMax=lambda x,n:extrema(x,n,True),
               IdxMin=lambda x,n:extrema(x,n,False))
    # Only the bundled Alpha158, grid, ridge and GP generators supply this expression.
    src = re.sub(r"\$([a-z]+)", r"bar_\1", expression)
    names = {**ops, **{"bar_"+k:v for k,v in fields.items()}}
    arithmetic = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
                  ast.Div:operator.truediv, ast.Gt:operator.gt, ast.Lt:operator.lt}
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int,float):
            return node.value
        if isinstance(node, ast.Name) and node.id.startswith("bar_"):
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in arithmetic:
            return arithmetic[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in arithmetic:
            return arithmetic[type(node.ops[0])](evaluate(node.left), evaluate(node.comparators[0])).astype(float)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ops and not node.keywords:
            return ops[node.func.id](*(evaluate(a) for a in node.args))
        raise ValueError("unsupported baseline expression")
    return evaluate(ast.parse(src.strip(), mode="eval").body)


def search_script(method):
    """Send public search code to run_python. The interpreter reads only the training CSV."""
    import inspect
    if method not in METHODS:
        raise ValueError(f"unknown search method {method}")
    declarations = [inspect.getsource(f) for f in (grid, genetic_programming, ridge, train_ic, shortlist, training_values)]
    # Validation uses the official parser. The research script generates its own candidates.
    return "\n".join([
        "import json, random\nimport numpy as np\nimport pandas as pd",
        f"SEED={SEED!r}\nMETHODS={METHODS!r}\nRIDGE_FEATURES={RIDGE_FEATURES!r}",
        "def alpha158(): return " + repr(alpha158()),
        "def validate_expression(expr):\n    if len(expr)>512: raise ValueError('expression too long')",
        *declarations,
        "formula=training_values",
        "frame=pd.read_csv('/data/train/bars.csv')",
        "frame=frame.set_index(['date','symbol']).sort_index()",
        "labels=frame.y.unstack('symbol')",
        "frame.attrs['fields']={c:frame[c].unstack('symbol') for c in ('open','high','low','close','volume','vwap')}",
        f"result=shortlist(frame, labels, ({method!r},))[{method!r}]",
        "print(json.dumps([row['source'] for row in result['shortlist']]))",
    ])
