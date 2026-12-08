"""A fixed, ordered feature library for one model-development task."""
from dataclasses import dataclass
from datetime import date
import json
import re
from pathlib import Path

import pandas as pd
from qlib.data.base import Expression

from . import alpha158
from .factor import formula, parse, syntax_tree
from ..contracts import CandidateError
from ..report import fingerprint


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
            seeds = json.loads(Path(__file__).parents[1].joinpath("factor_seeds.json").read_text())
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
                   is_standard or any("$vwap" in columns[name] for name in qlib_columns))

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
