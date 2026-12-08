from datetime import date, datetime, time
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Literal
import re
import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


LEGACY_FACTOR_VERSIONS = ("factor-coverage-1-raw", "factor-coverage-1-hfq", "factor-coverage-2-raw", "factor-coverage-2-hfq",
                          "factor-coverage-2.1-raw", "factor-coverage-2.1-hfq", "factor-coverage-2.2-raw", "factor-coverage-2.2-hfq")
LEGACY_FACTOR_VERSIONS += ("factor-coverage-2.3-raw", "factor-coverage-2.3-hfq")
FACTOR_VERSIONS = ("factor-coverage-3-raw", "factor-coverage-3-hfq")
LEGACY_LIBRARY_IR_VERSIONS = ("factor-library-1-raw", "factor-library-1-hfq")
LEGACY_COMPLETE_DAY_VERSIONS = LEGACY_LIBRARY_IR_VERSIONS + ("factor-library-1.1-raw", "factor-library-1.1-hfq")
LEGACY_FULL_COVERAGE_VERSIONS = LEGACY_COMPLETE_DAY_VERSIONS + ("factor-library-1.2-raw", "factor-library-1.2-hfq")
LEGACY_LIBRARY_FACTOR_VERSIONS = LEGACY_FULL_COVERAGE_VERSIONS + ("factor-library-1.3-raw", "factor-library-1.3-hfq")
LIBRARY_FACTOR_VERSIONS = ("factor-library-2-raw", "factor-library-2-hfq")
PREDICTION_PRIMARY_METRIC = "rank_ic"
DEFAULT_FACTOR_MIN_VALID_DAYS = 60
MAX_PYTHON_CALLS = 15
PYTHON_BUDGET_EXHAUSTED = "run_python budget exhausted. Validate a prepared bundle or submit a scored candidate."
FACTOR_VALID_DAY_PERCENT = 90
# Absolute tolerance in daily correlation units, shared by factor scoring and reporting.
FACTOR_IR_STD_ATOL = 1e-10


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FactorLibraryRules(Strict):
    min_valid_days: int = Field(default=DEFAULT_FACTOR_MIN_VALID_DAYS, strict=True, gt=0)


class Trading(Strict):
    price_limits: Literal["ignore", "directional"] = "ignore"
    initial_cash: float = Field(gt=0)
    max_weight: float = Field(gt=0, le=1)
    max_turnover: float = Field(gt=0, le=2)
    buy_fee: float = Field(ge=0, lt=1)
    sell_fee: float = Field(ge=0, lt=1)


class PriceAdjustment(Strict):
    research: Literal["hfq"]
    execution: Literal["none", "hfq"] | None = None


class Task(Strict):
    version: Literal[1]
    id: str
    kind: Literal["factor", "prediction", "portfolio"]
    prediction_inputs: Literal["bars", "alpha158"] = "bars"
    factor_library_path: Path | None = None
    _feature_library = PrivateAttr(default=None)
    objective: str
    universe: list[str] = Field(min_length=3)
    train: tuple[date, date]
    validation: tuple[date, date]
    admission: tuple[date, date] | None = None
    factor_library_rules: FactorLibraryRules | None = None
    factor_library_scope: Literal["research", "smoke"] | None = None
    test: tuple[date, date]
    signal_time: Literal["after_close_Asia/Shanghai"]
    horizon: Literal[1]
    adjustment: Literal["none"] | PriceAdjustment
    max_trials: int = Field(ge=0, le=5)
    max_python_calls: int | None = Field(default=None, strict=True, ge=1, le=MAX_PYTHON_CALLS)
    timeout_seconds: int = Field(gt=0)
    portfolio: Trading | None = None

    research_sources: tuple[Literal["arxiv", "semantic_scholar", "openreview", "github",
                                    "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv", "duckduckgo"], ...] = ()
    research_cutoff: datetime | None = None

    @property
    def research_price(self):
        return "none" if self.adjustment == "none" else self.adjustment.research

    @property
    def evaluator_version(self):
        if self.kind == "portfolio":
            return "portfolio-weights-1-hfq"
        versions = {"prediction": ("prediction-rankic-2-raw", "prediction-rankic-2-hfq"),
                    "factor": FACTOR_VERSIONS}
        if self.reference_library:
            return LIBRARY_FACTOR_VERSIONS[int(self.research_price == "hfq")]
        return versions[self.kind][int(self.research_price == "hfq")]

    def public_config(self):
        private = {"test", "admission", "factor_library_scope", "factor_library_path"}
        if not self.reference_library:
            private.add("factor_library_rules")
        if self.kind != "prediction":
            private.add("max_python_calls")
        public = self.model_dump(mode="json", exclude=private)
        if self.kind == "prediction":
            public["primary_metric"] = PREDICTION_PRIMARY_METRIC
        if self.feature_library:
            public["prediction_inputs"] = "alpha158" if self.feature_library.standard else "factor_library"
        return public

    @property
    def reference_library(self):
        return self._feature_library if self.kind == "factor" else None

    @property
    def feature_library(self):
        if self.kind != "prediction":
            return None
        if self._feature_library is None and self.prediction_inputs == "alpha158":
            from .evaluation.feature_library import FeatureLibrary
            self._feature_library = FeatureLibrary.load(None, self.train[1])
        return self._feature_library

    @property
    def periods(self):
        if self.admission:
            return ("train", "validation", "admission", "test")
        return ("train", "validation", "test")

    @property
    def research_deadline(self):
        return self.research_cutoff or datetime.combine(self.train[1], time.max, ZoneInfo("Asia/Shanghai"))

    @model_validator(mode="after")
    def consistent(self):
        if self.kind == "portfolio":
            # Normalize older YAML files that specified unadjusted settlement prices.
            self.adjustment = PriceAdjustment(research="hfq", execution="hfq")
        elif isinstance(self.adjustment, PriceAdjustment) and self.adjustment.execution is not None:
            raise ValueError("only portfolio tasks specify execution prices")
        if len(set(self.research_sources)) != len(self.research_sources):
            raise ValueError("duplicate research source")
        if self.research_cutoff is not None:
            end = datetime.combine(self.train[1], time.max, ZoneInfo("Asia/Shanghai"))
            if self.research_cutoff.tzinfo is None or self.research_cutoff > end:
                raise ValueError("research cutoff requires a timezone and must end within training")
        if not (self.train[0] < self.train[1] < self.validation[0] < self.validation[1]
                < self.test[0] < self.test[1]):
            raise ValueError("periods must be strictly ordered and disjoint")
        if self.admission and (self.kind != "factor" or not
                self.validation[1] < self.admission[0] < self.admission[1] < self.test[0]):
            raise ValueError("admission is a factor-only period between validation and test")
        if self.kind == "factor" and self.factor_library_path is not None and self.factor_library_rules is None:
            self.factor_library_rules = FactorLibraryRules()
        if self.factor_library_rules is not None and self.kind != "factor":
            raise ValueError("factor_library_rules requires a factor task")
        if self.factor_library_scope == "smoke" and self.kind != "factor":
            raise ValueError("smoke library scope requires a factor task")
        if len(set(self.universe)) != len(self.universe) or not all(
                re.fullmatch(r"(sh|sz)[0-9]{6}", s) for s in self.universe):
            raise ValueError("expected distinct exchange-qualified stock codes")
        if self.prediction_inputs == "alpha158" and self.kind != "prediction":
            raise ValueError("Alpha158 inputs require a prediction task")
        if self.kind == "prediction" and self.max_python_calls is None:
            self.max_python_calls = MAX_PYTHON_CALLS
        if self.kind != "prediction" and self.max_python_calls is not None:
            raise ValueError("max_python_calls requires a prediction task")
        if self.kind == "prediction" and self.max_trials < 1:
            raise ValueError("prediction tasks need at least one trial to select a final bundle")
        if (self.kind == "portfolio") != (self.portfolio is not None):
            raise ValueError("portfolio tasks require trading parameters")
        if self.factor_library_path is not None and self.kind == "portfolio":
            raise ValueError("factor_library_path requires a factor or prediction task")
        if self.factor_library_path is not None and self.prediction_inputs == "alpha158":
            raise ValueError("choose factor_library_path or the legacy alpha158 setting")
        if self.factor_library_path is not None or self.prediction_inputs == "alpha158":
            from .evaluation.feature_library import FeatureLibrary
            self._feature_library = FeatureLibrary.load(self.factor_library_path, self.train[1])
            if self.reference_library:
                namespace = self.reference_library.document.get("namespace")
                if namespace is not None:
                    scopes = {f"{scope}-{self.research_price}": scope for scope in ("research", "smoke")}
                    if namespace not in scopes or self.factor_library_scope not in (None, scopes[namespace]):
                        raise ValueError("reference snapshot namespace differs from task scope or price adjustment")
                    self.factor_library_scope = scopes[namespace]
                elif self.factor_library_scope is None:
                    self.factor_library_scope = "research"
        return self

    @classmethod
    def load(cls, path, *, frozen_library=None):
        path = Path(path)
        config = yaml.safe_load(path.read_text())
        if isinstance(config, dict) and config.get("prediction_inputs") == "alpha158":
            raise ValueError("set factor_library_path to the Alpha158 JSON file in the task YAML")
        if isinstance(config, dict) and config.get("factor_library_path") is not None:
            if not isinstance(config["factor_library_path"], str) or not config["factor_library_path"].strip():
                raise ValueError("factor_library_path requires a JSON file path")
            if config.get("kind") == "prediction" and "prediction_inputs" in config:
                raise ValueError("choose factor_library_path or prediction_inputs")
            config["factor_library_path"] = frozen_library or (path.parent / config["factor_library_path"]).resolve()
        return cls.model_validate(config)


class CandidateError(ValueError):
    pass


class DataUnavailable(RuntimeError):
    pass


class DataConflict(DataUnavailable):
    pass


class MissingCapability(DataUnavailable):
    """The configured Skill cannot certify required task semantics."""
