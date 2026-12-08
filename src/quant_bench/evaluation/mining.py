"""Public mining verifier. Keep the original v1 engine byte-identical for replay."""
from pathlib import Path

from ..report import fingerprint
from . import _mining_v1 as _v1
from ._mining_v1 import (aggregate, groups, mean, project, scenario, tail_return,
                         unit_ranks, validate_expression)


def rules_digest(task):
    # v1 hashed the entire original mining.py, now archived as _mining_v1.py.
    files = ["_mining_v1.py", "factor.py", "metrics.py", "qlib_data.py"]
    if task.mining_rules.rule == "rank-mining-v2":
        files.append("mining.py")
    return fingerprint(dict(
        rules=task.mining_rules.model_dump(mode="json"), horizon=task.horizon,
        library=task.reference_library.digest if task.reference_library else None,
        implementation=[Path(__file__).with_name(p).read_text() for p in files]))


def apply_eligibility(task, metrics):
    """Use the full-universe daily mean once per stage, before any group penalty."""
    rules = task.mining_rules
    if rules.rule == "rank-mining-v1":
        return metrics
    threshold = rules.min_residual_variance_ratio
    ratio = metrics["residual_variance_ratio"]
    if ratio is None or not ratio >= threshold:
        metrics["reasons"].append(
            f"redundant with reference library: residual_variance_ratio < {threshold:g}"
            if ratio is not None else "residual_variance_ratio unavailable")
        metrics["eligibility"] = "ineligible"
        metrics[task.primary_metric] = None
    return metrics


class MiningStage(_v1.MiningStage):
    """Offline experiments use the same gate as trial and hidden grading."""
    def score(self, frame):
        return apply_eligibility(self.task, super().score(frame))


def score(task, session, source, stage):
    return apply_eligibility(task, _v1.score(task, session, source, stage))
