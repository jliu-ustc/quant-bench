from datetime import date, datetime, time
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Literal
import re
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


LEGACY_FACTOR_VERSIONS = ("factor-coverage-1-raw", "factor-coverage-1-hfq", "factor-coverage-2-raw", "factor-coverage-2-hfq")
FACTOR_VERSIONS = ("factor-coverage-2.1-raw", "factor-coverage-2.1-hfq")
LEGACY_LIBRARY_FACTOR_VERSIONS = ("factor-library-1-raw", "factor-library-1-hfq")
LIBRARY_FACTOR_VERSIONS = ("factor-library-1.1-raw", "factor-library-1.1-hfq")
FACTOR_PAIR_PERCENT = 100
FACTOR_VALID_DAY_PERCENT = 90
# Absolute tolerance in daily correlation units, shared by factor scoring and reporting.
FACTOR_IR_STD_ATOL = 1e-10


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Trading(Strict):
    price_limits: Literal["ignore", "directional"] = "ignore"
    initial_cash: float = Field(gt=0)
    max_weight: float = Field(gt=0, le=1)
    max_turnover: float = Field(gt=0, le=2)
    buy_fee: float = Field(ge=0, lt=1)
    sell_fee: float = Field(ge=0, lt=1)


class PriceAdjustment(Strict):
    research: Literal["hfq"]
    execution: Literal["none"] | None = None


class Task(Strict):
    version: Literal[1]
    id: str
    kind: Literal["factor", "prediction", "portfolio"]
    prediction_inputs: Literal["bars", "alpha158"] = "bars"
    objective: str
    universe: list[str] = Field(min_length=3)
    train: tuple[date, date]
    validation: tuple[date, date]
    admission: tuple[date, date] | None = None
    factor_library_scope: Literal["research", "smoke"] = "research"
    test: tuple[date, date]
    signal_time: Literal["after_close_Asia/Shanghai"]
    horizon: Literal[1]
    adjustment: Literal["none"] | PriceAdjustment
    max_trials: int = Field(ge=0, le=5)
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
        versions = {"prediction": ("prediction-bundle-1", "prediction-bundle-2"),
                    "factor": FACTOR_VERSIONS, "portfolio": ("portfolio-limits-1-raw", "portfolio-limits-1-hfq")}
        if self.admission:
            return LIBRARY_FACTOR_VERSIONS[int(self.research_price == "hfq")]
        return versions[self.kind][int(self.research_price == "hfq")]

    def public_config(self):
        return self.model_dump(mode="json", exclude={"test", "admission", "factor_library_scope"})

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
        if isinstance(self.adjustment, PriceAdjustment) and (self.adjustment.execution is not None) != (self.kind == "portfolio"):
            raise ValueError("only portfolio tasks must specify raw execution prices")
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
        if self.factor_library_scope == "smoke" and not self.admission:
            raise ValueError("smoke library scope requires admission")
        if len(set(self.universe)) != len(self.universe) or not all(
                re.fullmatch(r"(sh|sz)[0-9]{6}", s) for s in self.universe):
            raise ValueError("expected distinct exchange-qualified stock codes")
        if self.prediction_inputs == "alpha158" and self.kind != "prediction":
            raise ValueError("Alpha158 inputs require a prediction task")
        if self.kind == "prediction" and self.max_trials < 1:
            raise ValueError("prediction tasks need at least one trial to select a final bundle")
        if (self.kind == "portfolio") != (self.portfolio is not None):
            raise ValueError("portfolio tasks require trading parameters")
        return self

    @classmethod
    def load(cls, path):
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


class CandidateError(ValueError):
    pass


class DataUnavailable(RuntimeError):
    pass


class DataConflict(DataUnavailable):
    pass


class MissingCapability(DataUnavailable):
    """The configured Skill cannot certify required task semantics."""
