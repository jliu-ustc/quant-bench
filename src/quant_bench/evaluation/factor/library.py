"""A fixed, ordered feature library for one model-development task."""
from dataclasses import dataclass
from datetime import date
import json
import re
from pathlib import Path

import pandas as pd
from qlib.data.base import Expression

from . import expressions as alpha158
from .expressions import formula, parse, syntax_tree
from ...contracts import CandidateError
from ...report import fingerprint


@dataclass
class FeatureLibrary:
    document: dict
    columns: dict
    standard: bool
    digest: str
    qlib_columns: dict
    needs_vwap: bool

    @property
    def members(self):
        return [{"id": row.get("id", row["name"]), "name": row["name"], "source": row["source"]}
                for row in self.document["factors"]]

    @property
    def filename(self):
        return "alpha158.csv" if self.standard else "features.csv"

    @classmethod
    def load(cls, path, train_end):
        sources, names = alpha158.Alpha158DL.get_feature_config()
        standard = dict(zip(names, sources, strict=True))
        if path is None:  # Historical prediction_inputs: alpha158
            doc = {"schema_version": 1, "provider": "qlib-0.9.7", "selected_through": None,
                   "factors": [{"id": k, "name": k, "source": v} for k, v in standard.items()]}
        else:
            doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc["schema_version"] != 1:
            raise ValueError("expected a complete factor library with schema_version: 1")
        factors = doc.get("factors")
        if not isinstance(factors, list) or not factors:
            raise ValueError("factor library requires a nonempty ordered factors list")
        columns, ids = {}, set()
        for row in factors:
            if not isinstance(row, dict):
                raise ValueError("expected a factor definition")
            name, source = row.get("name"), row.get("source")
            key = row.get("id", name)
            if not isinstance(name, str) or not name.strip() or not name.isprintable() or name in {"date", "symbol", "y"} or name in columns:
                raise ValueError(f"invalid, reserved or duplicate factor name: {name!r}")
            if not isinstance(key, str) or not key.strip() or key in ids:
                raise ValueError(f"invalid or duplicate factor ID: {key!r}")
            if not isinstance(source, str):
                raise ValueError(f"missing formula for {name}")
            ids.add(key)
            columns[name] = source

        is_standard = list(columns.items()) == list(standard.items())
        qlib_columns = {}
        if not is_standard:
            known = dict(zip(sources, names, strict=True))
            for name, source in columns.items():
                # Only built-in expressions are passed to the Qlib loader.
                # All other input goes through the mining evaluator's restricted parser.
                try:
                    if not isinstance(parse(syntax_tree(source)), Expression):
                        raise CandidateError("expected a stock series")
                except (CandidateError, ArithmeticError) as exc:
                    if source not in known:
                        raise ValueError(f"invalid formula for {name}: {exc}") from exc
                    qlib_columns[name] = known[source]

        if "selected_through" not in doc:
            raise ValueError("factor library requires selected_through")
        cutoff = doc["selected_through"]
        if cutoff is None and not is_standard:
            seeds = json.loads(Path(__file__).parents[2].joinpath("factor_seeds.json").read_text())
            if columns != {s["name"]: s["source"] for s in seeds}:
                raise ValueError("a custom factor library must declare its selection cutoff")
        if cutoff is not None:
            if not isinstance(cutoff, str) or date.fromisoformat(cutoff) > train_end:
                raise ValueError("factor library selection cutoff exceeds the training period or is invalid")
        digest = fingerprint(doc)
        if path is not None:
            managed = re.fullmatch(r"(?:seed|[0-9]{4}-[0-9]{2}-[0-9]{2})_([0-9a-f]{64})", path.stem)
            if managed and managed[1] != digest:
                raise ValueError("snapshot content does not match its filename hash")
        return cls(doc, columns, is_standard, digest, qlib_columns,
                   is_standard or any("$vwap" in source for source in columns.values()))

    def compute(self, panel):
        if self.standard:
            return alpha158.factors(panel)
        # Use the mining evaluator verbatim, including its float32 and gap semantics.
        series = {}
        if self.qlib_columns:
            native = alpha158.factors(panel, names=set(self.qlib_columns.values()), need_vwap=self.needs_vwap)
            series.update({name: native[key] for name, key in self.qlib_columns.items()})
        for name, source in self.columns.items():
            if name in series:
                continue
            wide = formula(source, panel)
            series[name] = wide.rename_axis(columns="symbol").T.stack()
        return pd.DataFrame(series, columns=list(self.columns)).reindex(panel.index)


# === Cross-sectional factor library metrics (from library_metrics.py) ===
"""Cross-sectional comparisons on one stage of a factor-library task."""
import numpy as np

from ...contracts import (
    DEFAULT_FACTOR_MIN_VALID_DAYS, LEGACY_COMPLETE_DAY_VERSIONS, LEGACY_FULL_COVERAGE_VERSIONS, LEGACY_LIBRARY_FACTOR_VERSIONS, LEGACY_LIBRARY_IR_VERSIONS,
)
from .expressions import formula
from ..metrics import factor_metrics, member_values, next_close_returns, open_to_open_returns

MIN_RANK_IC = 0.02
HIGH_SIMILARITY = 0.80
MIN_GAIN = 0.005
RELATIVE_GAIN = 0.10


def rank_corr(left, right):
    """Row-wise Spearman on pre-aligned, jointly masked stock panels."""
    x = left.rank(axis=1)
    y = right.rank(axis=1)
    x = x.sub(x.mean(axis=1), axis=0)
    y = y.sub(y.mean(axis=1), axis=0)
    scale = np.sqrt(x.pow(2).sum(axis=1) * y.pow(2).sum(axis=1))
    return (x * y).sum(axis=1).div(scale.where(scale > 0)).clip(-1, 1)


def compare(left, right, available, target, *, min_valid_days=DEFAULT_FACTOR_MIN_VALID_DAYS, measure_gain=True):
    stocks = available.sum(axis=1)
    possible = int((stocks >= 5).sum())
    common = available & np.isfinite(left) & np.isfinite(right)
    count = common.sum(axis=1)
    enough = (count >= 5) & (count * 5 >= stocks * 4)
    rho = rank_corr(left.where(common), right.where(common)).where(enough).dropna()
    days = len(rho)
    sufficient = days >= min_valid_days and 10 * days >= 9 * possible
    result = {"status": "ok" if sufficient else "insufficient_overlap",
              "correlation": float(rho.mean()) if sufficient else None,
              "valid_days": days, "possible_days": possible}

    if not measure_gain or not sufficient or abs(result["correlation"]) < HIGH_SIMILARITY:
        return result

    # Both upgrade scores must use the exact same stocks, dates and outcomes.
    paired = common & np.isfinite(target)
    n = paired.sum(axis=1)
    paired_days = enough & (n >= 5) & (n * 5 >= 4 * stocks) & enough.index.isin(rho.index)
    truth = target.where(paired)
    x = rank_corr(left.where(paired), truth)
    y = rank_corr(right.where(paired), truth)
    valid = paired_days & x.notna() & y.notna()
    n_days = int(valid.sum())
    matched = n_days >= min_valid_days and n_days * 10 >= 9 * possible
    result.update(paired_days=n_days, candidate_rank_ic=float(x[valid].mean()) if matched else None,
                  reference_rank_ic=float(y[valid].mean()) if matched else None)
    return result


def nearest(comparisons):
    usable = [row for row in comparisons if row["correlation"] is not None]
    best = min(usable, key=lambda row: (-abs(row["correlation"]), row["id"])) if usable else None
    return {"status": "ok" if usable and len(usable) == len(comparisons) else "indeterminate",
            "nearest": {k: best[k] for k in ("id", "name", "correlation", "valid_days")} if best else None,
            "compared": len(usable), "total": len(comparisons)}


class FactorStage:
    def __init__(self, task, session, stage, *, evaluator=None):
        self.min_valid_days = task.factor_library_rules.min_valid_days
        self.panel = session.history(stage)
        start, end = getattr(task, stage)
        prices = member_values(self.panel, self.panel.close.unstack("symbol").loc[str(start):str(end)])
        if evaluator in LEGACY_LIBRARY_FACTOR_VERSIONS:
            self.target = next_close_returns(prices).iloc[:-1]
        else:
            self.target = open_to_open_returns(self.panel, (start, end), horizon=task.horizon)
        self.available = np.isfinite(prices.reindex_like(self.target))
        self.references = {}
        library = task.reference_library
        if library and (library.standard or library.qlib_columns):
            # Built-in Qlib formulas can use operators outside the submission language.
            frame = library.compute(self.panel)
            for member in library.members:
                self.references[member["id"]] = frame[member["name"]].unstack("symbol").reindex_like(self.target)

    def values(self, source):
        scores = formula(source, self.panel).reindex_like(self.target)
        return scores.where(self.available) if "in_universe" in self.panel else scores

    def comparisons(self, values, members, *, measure_gain=False):
        rows = []
        for member in members:
            key = member["id"]
            if key not in self.references:
                self.references[key] = self.values(member["source"])
            row = compare(values, self.references[key], self.available, self.target,
                          min_valid_days=self.min_valid_days, measure_gain=measure_gain)
            rows.append(dict(id=key, name=member["name"], **row))
        return rows

    def score(self, values, members, *, evaluator=None):
        metrics = factor_metrics(values, self.target, legacy_ir=evaluator in LEGACY_LIBRARY_IR_VERSIONS,
                                 complete_days_only=evaluator in LEGACY_COMPLETE_DAY_VERSIONS,
                                 require_all_scores=evaluator in LEGACY_FULL_COVERAGE_VERSIONS)
        metrics["library_similarity"] = nearest(self.comparisons(values, members))
        return metrics

