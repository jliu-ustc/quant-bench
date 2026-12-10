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
from .evaluation import end_to_end, prediction as forecast
from .evaluation.diagnosis import audit as diagnosis
from .evaluation.factor import mining
from .evaluation.portfolio import FixedHoldingsSession, allocation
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
                                     for name in ("data/session.py","evaluation/factor/expressions.py","evaluation/factor/library.py",
                                                  "evaluation/factor/expressions.py","evaluation/factor/expressions.py")],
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
    if task.diagnosis == "momentum":
        from .evaluation.diagnosis.momentum import rules_digest
        return rules_digest(task)
    module = {"factor": mining, "diagnosis": diagnosis, "strategy_improvement": diagnosis, "end_to_end": end_to_end,
              "prediction": forecast, "portfolio": allocation}[task.kind]
    digest = module.rules_digest(task)
    if task.fixed_holdings:
        from .report import fingerprint
        source = Path(allocation.__file__).with_name("__init__.py").read_text()
        return fingerprint({"allocation": digest, "universe": task.universe, "session": source})
    return digest


def score(task, session, submission, image, output):
    if task.kind == "factor":
        answer = load_json(submission / "factor.json")
        return mining.score(task, session, answer["source"], "test")
    from .evaluation import score_submission
    return score_submission(task, session, submission, image, "test", output=output)


def archive_windows(scratch, output, count):
    """Publish all quarterly ledgers together; the official result selects the version."""
    staged = scratch / "windows"
    staged.mkdir()
    for i in range(1, count + 1):
        window = scratch / f"window-{i}"
        for name in ("nav.parquet", "trades.parquet"):
            if not (window / name).is_file():
                raise OSError(f"missing quarterly artifact: {window.name}/{name}")
        window.rename(staged / window.name)
    archive = output / "windows" / bundle_digest(staged)
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        staged.rename(archive)
    return archive.relative_to(output).as_posix()


def grade_trial(trial, *, refresh_summary=True):
    from .harbor.summary import refresh, refresh_completed_trial
    trial = Path(trial).resolve()
    if not (trial / "config.json").is_file():
        raise ValueError(f"unknown Harbor trial: {trial}")
    output = trial / "verifier"
    output.mkdir(exist_ok=True)
    with (output / ".grade.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, rewards = _grade(trial, output)
        official = output / "result.json"
        # A storage or verifier outage cannot establish a new score.
        if (result["status"] == "infrastructure_failure" and official.is_file()
                and load_json(official).get("status") == "scored" and (output / "reward.json").is_file()):
            result["previous_score_retained"] = True
            store_json(output / "last_failed_retry.json", result)
        else:
            store_json(output / "reward.json", rewards)
            store_json(official, result)
        if refresh_summary:
            refresh_completed_trial(trial)
            if (trial.parent.parent / "experiment.json").is_file():
                refresh(trial.parent.parent)
    return result


def _grade(trial, output):
    from .harbor.matrix import BUDGET_FIELDS, check_frozen_market, inputs
    answer = trial / "submission"
    try:
        task, snapshot, group = inputs(trial)
    except (OSError, ValueError, KeyError, DataUnavailable) as exc:
        result = dict(status="infrastructure_failure", scoring_status="failed", failure_stage="grading_inputs",
                      submitted=answer.is_dir(), error=f"{type(exc).__name__}: {exc}")
        return result, {"submitted": int(result["submitted"]), "scored": 0}
    result = dict(task_id=task.id, evaluator=task.evaluator_version, primary_metric=task.primary_metric,
                  rules_sha256=evaluator_digest(task), snapshot_sha256=snapshot["sha256"],
                  research_mode=(group.get("research") or {}).get("mode", "unrecorded"),
                  research_budget={field:getattr(task,field) for field in BUDGET_FIELDS},
                  budget_override=group["budget"], submitted=answer.is_dir())
    if task.diagnosis == "audit":
        result["difficulty"] = task.difficulty
    if task.walk_forward_fold and task.mining_rules and task.mining_rules.group_by:
        result["wfo_penalty"] = task.mining_rules.penalty
    execution = trial / "quantbench/execution.json"
    if execution.exists():
        result["execution"] = load_json(execution)
    if not answer.is_dir() and (result.get("execution") or {}).get("submission_sha256"):
        result.update(status="infrastructure_failure", submitted=True, scoring_status="failed",
                      failure_stage="submission_storage", error="frozen submission directory unavailable")
    elif not answer.is_dir():
        result.update(status="no_submission", scoring_status="not_started")
    else:
        try:
            with LocalSnapshotStore(snapshot["path"], indices=task.snapshot_indices) as store:
                check_frozen_market(store, snapshot)
                result["snapshot_cutoff_date"] = snapshot["cutoff_date"]
                result["snapshot_id"] = store.snapshot_id
                result["sha256"] = bundle_digest(answer)
                receipt = result["execution"]
                if receipt["submission_sha256"] != result["sha256"]:
                    raise DataConflict("submitted answer changed")
                session_type = FixedHoldingsSession if task.fixed_holdings else FrozenPredictionSession
                session = session_type(task, None, lambda *args, **kwargs: None, snapshot_store=store)
                with tempfile.TemporaryDirectory(dir=output) as tmp:
                    metrics = score(task, session, answer, receipt.get("image"), Path(tmp))
                    if task.kind == "strategy_improvement":
                        result["window_artifacts"] = archive_windows(Path(tmp), output, len(task.diagnosis_rules.windows))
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
    return result, rewards
