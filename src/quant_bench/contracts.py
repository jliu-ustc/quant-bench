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
MAX_PYTHON_CALLS = 15  # Archived v1 defaults
PYTHON_BUDGET_EXHAUSTED = "run_python budget exhausted. Validate a prepared bundle or submit a scored candidate."
FACTOR_VALID_DAY_PERCENT = 90
# Absolute tolerance in daily correlation units, shared by factor scoring and reporting.
FACTOR_IR_STD_ATOL = 1e-10


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FactorLibraryRules(Strict):
    min_valid_days: int = Field(default=DEFAULT_FACTOR_MIN_VALID_DAYS, strict=True, gt=0)


class MiningRules(Strict):
    rule: Literal["rank-mining-v1", "rank-mining-v3"]
    windows: tuple[tuple[date, date], ...]
    group_by: Literal["index", "volatility"] | None = None
    penalty: float = Field(default=0.5, ge=0, le=2)
    min_stocks: int = Field(default=100, ge=5, strict=True)
    min_days: int = Field(default=45, ge=2, strict=True)


class Trading(Strict):
    price_limits: Literal["ignore", "directional"] = "ignore"
    initial_cash: float = Field(gt=0)
    max_weight: float = Field(gt=0, le=1)
    max_turnover: float = Field(gt=0, le=2)
    buy_fee: float = Field(ge=0, lt=1)
    sell_fee: float = Field(ge=0, lt=1)


class VolumeLimitedTrading(Trading):
    slippage_bps: float = Field(ge=0, lt=10000)
    volume_lookback: int = Field(strict=True, ge=1)
    max_volume_fraction: float = Field(gt=0, le=1)


class PriceAdjustment(Strict):
    research: Literal["hfq"]
    execution: Literal["none", "hfq"] | None = None


TASK_KINDS = ("factor", "prediction", "portfolio", "diagnosis", "strategy_improvement", "end_to_end")


class AuditRules(Strict):
    rule: Literal["momentum-v1", "risk-v1", "winsor-v1", "vol-floor-v1",
                  "filing-execution-v1", "ridge-risk-v1"]
    truth: Literal["logic", "leakage", "clean"]
    seed: int = Field(strict=True, ge=0)

    @property
    def difficulty(self):
        # Derived on the operator side. Keep historical serialized contracts intact.
        if self.rule in ("momentum-v1", "risk-v1"):
            return "easy"
        if self.rule in ("winsor-v1", "vol-floor-v1"):
            return "medium"
        return "hard"


class FractionRules(Strict):
    rule: Literal["equal-fraction-v1"]
    windows: tuple[tuple[date, date], ...]


class MomentumRules(Strict):
    rule: Literal["momentum-improvement-v1"]
    windows: tuple[tuple[date, date], ...]


class PredictionRules(Strict):
    cohort_seed: str = "quant-bench-stock-transfer-1207"
    cohort_splits: tuple[int, int] = (70, 80)
    rolling_window: int = Field(default=60, gt=0)

    @model_validator(mode="after")
    def check_splits(self):
        a, b = self.cohort_splits
        if not (0 < a < b < 100):
            raise ValueError("cohort_splits must satisfy 0 < train_end < val_end < 100")
        return self


class EndToEndRules(Strict):
    risk_aversion: float = Field(default=2.0, ge=0)
    reference_signal_model: Literal["ridge", "lightgbm"] = "ridge"


class AllocationRules(Strict):
    rule: Literal["allocation-utility-v1", "allocation-utility-v2"]
    risk_aversion: float = Field(default=2.0, ge=0)
    enforce_risk_limit: bool = False
    tracking_limit_pp: float | None = Field(default=None, gt=0)
    quarterly_allowance: float | None = Field(default=None, ge=0)

    @property
    def risk_limit_enabled(self) -> bool:
        return self.enforce_risk_limit

    @model_validator(mode="after")
    def check_risk_limits(self):
        required = self.risk_limit_enabled
        if any((v is not None) != required for v in (self.tracking_limit_pp, self.quarterly_allowance)):
            raise ValueError("both risk limits are required exclusively on hard allocation tasks")
        return self


class MembershipList(Strict):
    method: Literal["symbol_order", "fixed"]
    count: int = Field(gt=0)
    minimum_weight: float = Field(gt=0, le=1)


class Ranking(Strict):
    method: Literal["momentum"]
    lookback_sessions: int = Field(gt=0)
    benchmark_count: int = Field(gt=0)


class Task(Strict):
    difficulty: Literal["easy", "medium", "hard"] | None = None
    holding_list: MembershipList | None = None
    ranking: Ranking | None = None
    rebalance_sessions: int = Field(default=1, gt=0)
    version: Literal[1, 2]
    market: Literal["cn", "us"] = "cn"
    diagnosis_rules: AuditRules | FractionRules | MomentumRules | None = None
    baseline_features: str | None = None
    diagnosis_trials: tuple[Literal["factor", "prediction", "portfolio"], ...] | None = None
    baseline: str | None = None
    public_log: str | None = None
    model_step_seconds: int = Field(default=30, gt=0)
    strategy_step_seconds: int = Field(default=15, gt=0)
    grading_seconds: int = Field(default=600, gt=0)
    id: str
    kind: Literal["factor", "prediction", "portfolio", "diagnosis", "strategy_improvement", "end_to_end"]
    prediction_rules: PredictionRules | None = None
    end_to_end_rules: EndToEndRules | None = None
    allocation_rules: AllocationRules | None = None
    prediction_inputs: Literal["bars", "alpha158", "mixed"] = "bars"
    factor_library_path: Path | None = None
    _feature_library = PrivateAttr(default=None)
    objective: str
    universe: list[str] | str
    train: tuple[date, date]
    validation: tuple[date, date]
    admission: tuple[date, date] | None = None
    factor_library_rules: FactorLibraryRules | None = None
    factor_library_scope: Literal["research", "smoke"] | None = None
    test: tuple[date, date]
    signal_time: Literal["after_close_Asia/Shanghai", "after_close_America/New_York"]
    horizon: Literal[1, 5]
    walk_forward_fold: int | None = Field(default=None, strict=True, ge=1, le=3)
    mining_rules: MiningRules | None = None
    adjustment: Literal["none"] | PriceAdjustment
    max_trials: int = Field(ge=0)
    max_python_calls: int | None = Field(default=None, strict=True, ge=1)
    timeout_seconds: int = Field(gt=0)
    python_call_timeout_seconds: int | None = Field(default=None, strict=True, gt=0)
    portfolio: VolumeLimitedTrading | Trading | None = None

    research_sources: tuple[Literal["arxiv", "openreview", "github",
                                    "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv", "financial_statements"], ...] = ()
    research_cutoff: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def defaults(cls, values):
        if not isinstance(values, dict) or values.get("version") != 2:
            return values
        data = values.copy()
        full = data.get("kind") == "end_to_end"
        audit = data.get("kind") == "diagnosis"
        data.setdefault("timeout_seconds", 10000 if full else 5000 if audit else 8000)
        data.setdefault("python_call_timeout_seconds", 300)
        data.setdefault("grading_seconds", 1200 if full else 600)
        data.setdefault("max_trials", 10 if full else 5)
        data.setdefault("max_python_calls", 60 if full else 30)
        return data

    @property
    def diagnosis(self):
        if self.kind == "strategy_improvement":
            return "momentum" if isinstance(self.diagnosis_rules, MomentumRules) else "fraction"
        return "audit" if self.kind == "diagnosis" else None

    @property
    def prediction_level(self):
        return self.difficulty if self.kind == "prediction" else None

    @property
    def end_to_end_level(self):
        return self.difficulty if self.kind == "end_to_end" else None

    @property
    def timezone(self):
        return ZoneInfo("America/New_York" if self.market == "us" else "Asia/Shanghai")

    @property
    def snapshot_indices(self) -> tuple[str, ...] | None:
        return tuple(self.universe.split("+")) if self.dynamic_universe else None

    @property
    def fixed_holdings(self):
        return self.holding_list is not None and self.holding_list.method == "fixed"

    @property
    def dynamic_universe(self):
        return isinstance(self.universe, str)

    @property
    def bundled(self):
        return self.kind == "prediction" or (self.version == 2 and self.kind != "factor")

    @property
    def primary_metric(self):
        if self.allocation_rules or self.end_to_end_level:
            return "portfolio_utility"
        if self.mining_rules:
            return {"easy": "rank_ic", "medium": "incremental_ic",
                    "hard": "robust_incremental_ic"}[self.difficulty]
        if self.diagnosis == "audit":
            return "audit_score"
        if self.diagnosis in ("fraction", "momentum"):
            return "median_delta_sr"
        return "sr" if self.portfolio else "rank_ic"

    @property
    def research_price(self):
        return "none" if self.adjustment == "none" else self.adjustment.research

    @property
    def evaluator_version(self):
        if self.end_to_end_level:
            return "end-to-end-utility-v1"
        if self.allocation_rules:
            return self.allocation_rules.rule
        if self.prediction_level:
            return "prediction-transfer-v1"
        if self.mining_rules:
            return self.mining_rules.rule
        if self.diagnosis == "audit" and self.diagnosis_rules.difficulty != "easy":
            return "diagnosis-audit-2"
        if self.diagnosis == "momentum":
            return self.diagnosis_rules.rule
        if self.diagnosis in ("audit", "fraction"):
            return f"diagnosis-{self.diagnosis}-1"
        if self.version == 2 and self.bundled:
            return f"{self.kind}-daily-3-hfq"
        if self.kind == "portfolio":
            return "portfolio-weights-1-hfq"
        versions = {"prediction": ("prediction-rankic-2-raw", "prediction-rankic-2-hfq"),
                    "factor": FACTOR_VERSIONS}
        if self.reference_library:
            return LIBRARY_FACTOR_VERSIONS[int(self.research_price == "hfq")]
        return versions[self.kind][int(self.research_price == "hfq")]

    def public_config(self):
        private = {"walk_forward_fold", "mining_rules", "test", "admission", "factor_library_scope", "factor_library_path",
                   "diagnosis_rules", "baseline_features"}
        if self.diagnosis == "audit":
            private.update({"baseline", "public_log"})
        if self.diagnosis_trials is None:
            private.add("diagnosis_trials")
        if not self.end_to_end_level:
            private.add("end_to_end_level")
        if not self.prediction_level:
            private.add("prediction_level")
        if not self.allocation_rules:
            private.add("allocation_rules")
        if self.python_call_timeout_seconds is None:
            private.add("python_call_timeout_seconds")
        if not self.reference_library or self.mining_rules:
            private.add("factor_library_rules")
        if self.version == 1 and self.kind != "prediction":
            private.add("max_python_calls")
        if self.version == 1:
            private.update({"market", "diagnosis", "baseline", "public_log", "model_step_seconds", "strategy_step_seconds", "grading_seconds"})
        private.update({"diagnosis", "prediction_level", "end_to_end_level"})
        public = self.model_dump(mode="json", exclude=private)
        if self.allocation_rules:
            public["allocation_rules"].pop("rule", None)
        if self.mining_rules:
            public["mining_rules"] = self.mining_rules.model_dump(mode="json", exclude={"windows", "rule"})
        if self.version == 2:
            public["primary_metric"] = self.primary_metric
        elif self.kind == "prediction":
            public["primary_metric"] = PREDICTION_PRIMARY_METRIC
        if self.feature_library:
            public["prediction_inputs"] = "mixed" if self.prediction_inputs == "mixed" else ("alpha158" if self.feature_library.standard else "factor_library")
        return public

    @property
    def reference_library(self):
        return self._feature_library if self.kind == "factor" else None

    @property
    def feature_library(self):
        if self.kind not in ("prediction", "end_to_end", "diagnosis"):
            return None
        if self._feature_library is None and self.prediction_inputs == "alpha158":
            from .evaluation.factor.library import FeatureLibrary
            self._feature_library = FeatureLibrary.load(None, self.train[1])
        return self._feature_library

    @property
    def periods(self):
        if self.admission:
            return ("train", "validation", "admission", "test")
        return ("train", "validation", "test")

    @property
    def research_deadline(self):
        return self.research_cutoff or datetime.combine(self.train[1], time.max, self.timezone)

    @model_validator(mode="after")
    def consistent(self):
        rules = self.mining_rules
        if self.difficulty and self.kind == "portfolio":
            if bool(self.holding_list) != (self.difficulty == "easy") or bool(self.ranking) != (self.difficulty == "medium"):
                raise ValueError(f"{self.id}: easy requires holding_list, medium requires ranking, hard requires neither")
            if self.holding_list:
                names = self.holding_list
                if names.method == "fixed":
                    if self.dynamic_universe or len(self.universe) != names.count:
                        raise ValueError("fixed holding list requires exactly count explicit stock codes")
                elif not self.dynamic_universe:
                    raise ValueError("symbol_order requires an index universe")
                if names.minimum_weight > self.portfolio.max_weight or names.count * names.minimum_weight > min(1, self.portfolio.max_turnover):
                    raise ValueError(f"{self.id}: minimum holdings infeasible at initial allocation")
        elif self.ranking or self.holding_list:
            raise ValueError("ranking and holding_list require a portfolio task")
        volume_limited = bool(self.diagnosis == "momentum" or self.end_to_end_level or (self.allocation_rules and self.allocation_rules.rule == "allocation-utility-v2"))
        if volume_limited != isinstance(self.portfolio, VolumeLimitedTrading):
            raise ValueError("allocation-utility-v2 requires explicit slippage and volume limits")
        if self.python_call_timeout_seconds is not None and self.version == 1 and self.kind != "prediction":
            raise ValueError("python_call_timeout_seconds requires run_python")
        if self.walk_forward_fold:
            from .walk_forward import windows as fold_windows
            if (self.version != 2 or self.diagnosis or self.admission
                    or not self.id.endswith(f"_wf{self.walk_forward_fold}")
                    or any(getattr(self, k) != v for k, v in fold_windows(self.test[0]).items())):
                raise ValueError("invalid walk-forward contract")
        if self.prediction_level and (self.kind != "prediction" or self.version != 2 or
                not self.dynamic_universe or self.prediction_inputs != "mixed" or
                not self.factor_library_path or self.admission):
            raise ValueError("graded prediction requires a mixed v2 dynamic task")
        if self.allocation_rules and (self.kind != "portfolio" or self.version != 2 or
                (not self.dynamic_universe and not self.fixed_holdings) or self.admission):
            raise ValueError("graded allocation requires a v2 portfolio task with an index or fixed holdings")
        if self.end_to_end_level:
            mixed = self.end_to_end_level != "hard"
            if (self.kind != "end_to_end" or self.version != 2 or not self.dynamic_universe
                    or self.admission or bool(self.factor_library_path) != mixed
                    or self.prediction_inputs != ("mixed" if mixed else "bars")):
                raise ValueError("invalid graded end-to-end input contract")
        if self.horizon != 1 and not (rules or self.prediction_level or self.allocation_rules or self.end_to_end_level):
            raise ValueError("five-day labels require a versioned mining, prediction or allocation task")
        if rules:
            if self.kind != "factor" or self.version != 2 or self.admission or not self.dynamic_universe:
                raise ValueError("mining requires a dynamic v2 factor task without admission")
            if (rules.rule == "rank-mining-v1") != (self.difficulty == "easy"):
                raise ValueError("mining rule version must match difficulty")
            if bool(self.factor_library_path) != (self.difficulty != "easy"):
                raise ValueError("only medium and hard require a reference snapshot")
            if (rules.group_by is not None) != (self.difficulty == "hard"):
                raise ValueError("only hard requires group_by")
            if rules.group_by == "index" and len(self.universe.split("+")) != 2:
                raise ValueError("index grouping requires exactly two indices")
            windows = rules.windows
            wrong_count = len(windows) != 1 if self.walk_forward_fold else len(windows) < 2
            if (wrong_count
                    or (windows[0][0], windows[-1][1]) != self.test
                    or any(lo >= hi for lo, hi in windows)
                    or any(a[1] >= b[0] for a, b in zip(windows, windows[1:]))):
                raise ValueError("ordered disjoint mining windows must span test")
        if self.version == 1 and (self.kind not in TASK_KINDS[:3] or self.market != "cn"):
            raise ValueError("multi-market and composite tasks require version 2")
        if self.signal_time != f"after_close_{self.timezone.key}":
            raise ValueError("signal time and market disagree")
        if self.version == 2 and (not self.max_python_calls or self.research_price != "hfq"):
            raise ValueError("version 2 requires a Python budget and hfq prices")
        if self.kind not in ("diagnosis", "strategy_improvement") and (self.diagnosis_rules is not None or self.baseline_features is not None):
            raise ValueError("diagnostic rules require a diagnosis task")
        if self.kind in ("diagnosis", "strategy_improvement"):
            if not (self.diagnosis and self.baseline and self.public_log):
                raise ValueError("diagnosis needs mode, baseline and public_log")
            if self.diagnosis == "audit" and isinstance(self.diagnosis_rules, AuditRules) and self.difficulty != self.diagnosis_rules.difficulty:
                raise ValueError(f"{self.id}: hidden grading material does not match {self.difficulty}")
            expected = {"audit": AuditRules, "fraction": FractionRules, "momentum": MomentumRules}[self.diagnosis]
            if not isinstance(self.diagnosis_rules, expected):
                raise ValueError(f"{self.diagnosis} requires matching diagnosis_rules")
            if ((self.diagnosis == "audit") != (self.baseline_features is not None)
                    or (self.baseline_features is not None and not self.baseline_features.strip())):
                raise ValueError("only audit tasks require baseline_features")
            if self.diagnosis in ("audit", "fraction", "momentum") and (
                    self.diagnosis_trials is not None or self.factor_library_path or self.prediction_inputs == "alpha158"):
                raise ValueError("audit and fraction tasks use full submissions and raw OHLCV only")
            if self.diagnosis == "audit" and self.diagnosis_rules.difficulty != "easy":
                required_market = "cn" if self.diagnosis_rules.rule in ("winsor-v1", "filing-execution-v1") else "us"
                if self.market != required_market:
                    raise ValueError("audit rule does not match market")
            if self.diagnosis in ("fraction", "momentum"):
                windows = self.diagnosis_rules.windows
                if (len(windows) < 2 or (windows[0][0], windows[-1][1]) != self.test
                        or any(lo >= hi for lo, hi in windows)
                        or any(a[1] >= b[0] for a, b in zip(windows, windows[1:]))):
                    raise ValueError("ordered disjoint windows must span the test period")
        elif self.diagnosis_trials is not None or any((self.diagnosis, self.baseline, self.public_log)):
            raise ValueError("diagnostic inputs require a diagnosis task")
        if self.market == "us" and self.portfolio and self.portfolio.price_limits != "ignore":
            raise ValueError("US tasks do not use Chinese price limits")
        if self.kind in ("portfolio", "diagnosis", "strategy_improvement", "end_to_end"):
            # Normalize older YAML files that specified unadjusted settlement prices.
            self.adjustment = PriceAdjustment(research="hfq", execution="hfq")
        elif isinstance(self.adjustment, PriceAdjustment) and self.adjustment.execution is not None:
            raise ValueError("only portfolio tasks specify execution prices")
        if len(set(self.research_sources)) != len(self.research_sources):
            raise ValueError("duplicate research source")
        if self.research_cutoff is not None:
            end = datetime.combine(self.train[1], time.max, self.timezone)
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
        if self.dynamic_universe:
            indices = self.universe.split("+")
            if self.version != 2 or len(set(indices)) != len(indices) or not all(
                    re.fullmatch(r"[a-z][a-z0-9_]*", index) for index in indices):
                raise ValueError("use a v2 snapshot index or a '+' union of distinct indices")
            if (self.market == "us" and any(i.startswith("csi") for i in indices)
                    or self.market == "cn" and "sp500" in indices):
                raise ValueError("index and task market disagree")
        elif len(self.universe) < 3 or len(set(self.universe)) != len(self.universe) or not all(
                re.fullmatch(r"(sh|sz)[0-9]{6}" if self.market == "cn" else r"[A-Z][A-Z0-9.-]{0,14}", s) for s in self.universe):
            raise ValueError("expected distinct exchange-qualified stock codes")
        if self.prediction_inputs == "alpha158" and self.kind != "prediction":
            raise ValueError("Alpha158 inputs require a prediction task")
        if self.kind == "prediction" and self.max_python_calls is None:
            self.max_python_calls = MAX_PYTHON_CALLS
        if self.version == 1 and self.kind != "prediction" and self.max_python_calls is not None:
            raise ValueError("max_python_calls requires a prediction task")
        if (self.kind in ("portfolio", "diagnosis", "strategy_improvement", "end_to_end")) != (self.portfolio is not None):
            raise ValueError("portfolio tasks require trading parameters")
        if self.prediction_inputs == "mixed" and (not self.factor_library_path or self.kind not in ("prediction", "end_to_end", "diagnosis")):
            raise ValueError("mixed inputs require a feature library")
        if self.factor_library_path is not None and self.kind == "portfolio":
            raise ValueError("factor_library_path requires a factor or prediction task")
        if self.factor_library_path is not None and self.prediction_inputs == "alpha158":
            raise ValueError("choose factor_library_path or the legacy alpha158 setting")
        if self.factor_library_path is not None or self.prediction_inputs == "alpha158":
            from .evaluation.factor.library import FeatureLibrary
            self._feature_library = FeatureLibrary.load(self.factor_library_path, self.train[1])
            if (self.prediction_level or self.end_to_end_level) and not self._feature_library.standard:
                raise ValueError("graded prediction requires the complete ordered Alpha158 library")
            if self.mining_rules and self._feature_library.qlib_columns:
                raise ValueError("mining references must be supported mining expressions")
            if self.kind in ("end_to_end", "diagnosis"):
                self.prediction_inputs = "mixed"
            if self.prediction_inputs == "mixed" and set(self._feature_library.columns).intersection({"open","high","low","close","volume"}):
                raise ValueError("mixed input factor names must differ from OHLCV columns")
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

    def with_v1_allocation_execution(self):
        """Retain the published calibration and allow exact replay of the pre-slippage edition."""
        if not self.allocation_rules or self.allocation_rules.rule != "allocation-utility-v2":
            return self
        config = self.model_dump()
        config["allocation_rules"]["rule"] = "allocation-utility-v1"
        config["portfolio"] = self.portfolio.model_dump(include=set(Trading.model_fields))
        return type(self).model_validate(config)

    @classmethod
    def load(cls, path, *, frozen_library=None):
        path = Path(path)
        config = yaml.safe_load(path.read_text())
        packaged = path.name == "task.yaml"
        if packaged:
            if not isinstance(config, dict) or config.get("difficulty") not in ("easy", "medium", "hard"):
                raise ValueError(f"{path}: task package requires difficulty")
            for key in ("prediction_level", "end_to_end_level", "diagnosis", "verifier"):
                if key in config:
                    raise ValueError(f"{path}: remove redundant {key}")
            kind, level = config["kind"], config["difficulty"]
            if kind in ("factor", "portfolio"):
                key = "mining_rules" if kind == "factor" else "allocation_rules"
                if key not in config or not isinstance(config[key], dict) or {"rule", "difficulty"} & config[key].keys():
                    raise ValueError(f"{path}: expected {key} parameters; kind and difficulty select the grading rule")
                config[key]["rule"] = ("allocation-utility-v2" if kind == "portfolio" else
                                       "rank-mining-v1" if level == "easy" else "rank-mining-v3")
            if kind == "strategy_improvement":
                rules = config.get("diagnosis_rules") or {}
                if rules.get("rule") == "momentum-improvement-v1":
                    for field, file in (("baseline", "strategy.py"), ("public_log", "training.log")):
                        if field not in config:
                            config[field] = (path.parent / "baseline" / file).read_text()
                elif level != "medium":
                    raise ValueError(f"{path}: restricted fraction tasks require medium difficulty")
            if kind == "diagnosis":
                config["diagnosis_rules"] = yaml.safe_load((path.parent / "private/grading.yaml").read_text())
                for key, name in (("baseline_features", "features.py"), ("baseline", "strategy.py"), ("public_log", "training.log")):
                    config[key] = (path.parent / "baseline" / name).read_text()
        if isinstance(config, dict) and config.get("prediction_inputs") == "alpha158":
            raise ValueError("set factor_library_path to the Alpha158 JSON file in the task YAML")
        if isinstance(config, dict) and config.get("factor_library_path") is not None:
            if not isinstance(config["factor_library_path"], str) or not config["factor_library_path"].strip():
                raise ValueError("factor_library_path requires a JSON file path")
            if config.get("kind") == "prediction" and "prediction_inputs" in config and config["prediction_inputs"] != "mixed":
                raise ValueError("choose factor_library_path or prediction_inputs")
            config["factor_library_path"] = frozen_library or (path.parent / config["factor_library_path"]).resolve()
        task = cls.model_validate(config)
        if packaged:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task.id) or ".." in task.id:
                raise ValueError(f"{path}: invalid task ID")
        return task


class CandidateError(ValueError):
    pass


class DataUnavailable(RuntimeError):
    pass


class DataConflict(DataUnavailable):
    pass


class MissingCapability(DataUnavailable):
    """The configured Skill cannot certify required task semantics."""

def required_files(task, component="full"):
    if task.diagnosis == "audit":
        return ("diagnosis.json",)
    if task.kind == "prediction" or (task.diagnosis and component == "prediction"):
        return ("predict.py",)
    if task.kind != "end_to_end":
        return ("strategy.py",)
    return {"factor": ("factors.json",),
            "prediction": ("factors.json", "model/predict.py"),
            "portfolio": ("portfolio/strategy.py",),
            "full": ("factors.json", "model/predict.py", "portfolio/strategy.py")}[component]
