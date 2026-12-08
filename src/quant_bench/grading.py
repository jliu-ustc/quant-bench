"""Grade the immutable answer of a single Harbor trial, including same-trial retries."""
import fcntl
import json
import os
import hashlib
import math
from pathlib import Path
import tempfile

from .contracts import CandidateError, DataConflict, DataUnavailable
from .data.session import Session
from .data.snapshot import LocalSnapshotStore
from .evaluation import allocation, diagnosis, end_to_end, forecast, mining
from .harbor import load_json, store_json
from .research.runtime import bundle_digest


class FrozenPredictionSession(Session):
    """Share immutable feature tables across trials while recomputing each submitted model's predictions."""

    def prediction_features(self, stage):
        folder = os.environ.get("QUANT_BENCH_PREDICTION_CACHE")
        if not folder or not self.task.prediction_level or stage in self.feature_panels:
            return super().prediction_features(stage)
        import pandas as pd
        from .report import fingerprint

        frame = self.history(stage)
        # Hash the actual authorized rows, including membership and symbol order.
        table_hash = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()
        key = fingerprint(dict(market=self.snapshot_store.snapshot_sha256, table=table_hash,
                               columns=list(zip(frame.columns, frame.dtypes.astype(str))),
                               inputs=self.task.prediction_inputs, library=self.task.feature_library.digest,
                               code=[hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                     for name in ("data/session.py","evaluation/alpha158.py","evaluation/feature_library.py",
                                                  "evaluation/factor.py","evaluation/qlib_data.py")],
                               pandas=pd.__version__))
        directory = Path(folder).resolve() / key
        directory.mkdir(parents=True,exist_ok=True)
        path = directory / "features.parquet"
        with (directory / ".build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                self.feature_panels[stage] = pd.read_parquet(path)
            else:
                data = super().prediction_features(stage)
                with tempfile.TemporaryDirectory(dir=directory) as scratch:
                    built = Path(scratch) / path.name
                    data.to_parquet(built)
                    built.replace(path)
        return self.feature_panels[stage]


def evaluator_digest(task):
    module = {"factor": mining, "diagnosis": diagnosis, "end_to_end": end_to_end,
              "prediction": forecast, "portfolio": allocation}[task.kind]
    return module.rules_digest(task)


def score(task, session, submission, image, output):
    if task.kind == "factor":
        answer = load_json(submission / "factor.json")
        return mining.score(task, session, answer["source"], "test")
    from .evaluation import score_submission
    return score_submission(task, session, submission, image, "test", output=output)


def grade_trial(trial, *, refresh_summary=True):
    from .harbor.matrix import inputs, BUDGET_FIELDS
    from .harbor.summary import refresh
    trial = Path(trial).resolve()
    if not (trial / "config.json").is_file():
        raise ValueError(f"unknown Harbor trial: {trial}")
    output = trial / "verifier"
    output.mkdir(exist_ok=True)
    with (output / ".grade.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            task, snapshot, group = inputs(trial)
        except (OSError, ValueError, KeyError, DataConflict) as exc:
            result = dict(status="infrastructure_failure", scoring_status="failed", failure_stage="grading_inputs",
                          submitted=(trial / "submission").is_dir(), error=f"{type(exc).__name__}: {exc}")
            store_json(output / "result.json", result)
            store_json(output / "reward.json", {"submitted": int(result["submitted"]), "scored": 0})
            if refresh_summary and (trial.parent.parent / "experiment.json").is_file():
                refresh(trial.parent.parent)
            return result
        answer = trial / "submission"
        result = dict(task_id=task.id, evaluator=task.evaluator_version, primary_metric=task.primary_metric,
                      rules_sha256=evaluator_digest(task), snapshot_sha256=snapshot["sha256"],
                      research_budget={field:getattr(task,field) for field in BUDGET_FIELDS},
                      budget_override=group["budget"], submitted=answer.is_dir())
        if task.diagnosis == "audit":
            result["difficulty"] = task.diagnosis_rules.difficulty
        if task.walk_forward_fold and task.mining_rules and task.mining_rules.group_by:
            result["wfo_penalty"] = task.mining_rules.penalty
        execution = trial / "quantbench/execution.json"
        if execution.exists():
            result["execution"] = load_json(execution)
        if not answer.is_dir():
            result.update(status="no_submission", scoring_status="not_started")
        else:
            try:
                with LocalSnapshotStore(snapshot["path"], indices=task.snapshot_indices) as store:
                    if store.snapshot_sha256 != snapshot["sha256"]:
                        raise DataConflict("frozen market snapshot changed")
                    result["snapshot_id"] = store.snapshot_id
                    result["sha256"] = bundle_digest(answer)
                    receipt = result["execution"]
                    if receipt["submission_sha256"] != result["sha256"]:
                        raise DataConflict("submitted answer changed")
                    session = FrozenPredictionSession(task, None, lambda *args, **kwargs: None, snapshot_store=store)
                    with tempfile.TemporaryDirectory(dir=output) as tmp:
                        metrics = score(task, session, answer, receipt.get("image"), Path(tmp))
                        for file in Path(tmp).iterdir():
                            if file.is_file():
                                file.replace(output / file.name)
                    status = "scored" if metrics.get(task.primary_metric) is not None else "no_valid_score"
                    result.update(status=status, scoring_status=status, metrics=metrics)
            except CandidateError as exc:
                result.update(status="invalid_candidate", scoring_status="failed", error=str(exc))
            except Exception as exc:
                result.update(status="infrastructure_failure", scoring_status="failed", failure_stage="hidden_scoring",
                              error=f"{type(exc).__name__}: {exc}")
        metrics=result.get("metrics", {})
        rewards = dict(submitted=int(result["submitted"]), scored=int(result["scoring_status"]=="scored"))
        if metrics.get(task.primary_metric) is not None:
            rewards["score"] = metrics[task.primary_metric]
        rewards.update({k:v for k,v in metrics.items() if k!="mse" and type(v) in (int,float) and math.isfinite(v)})
        store_json(output / "result.json", result)
        store_json(output / "reward.json", rewards)
    if refresh_summary:
        refresh(trial.parent.parent)
    return result
