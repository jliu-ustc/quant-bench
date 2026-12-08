"""Independent grading of operator-owned run records. No client-supplied paths or images."""

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from .contracts import CandidateError, DataConflict, Task
from .report import encoded, fingerprint
from .research.runtime import bundle_digest
from .runner import Run


def read(path):
    return json.loads(path.read_text())


def load_grading_task(task_path, frozen):
    contract = read(frozen / "task.json")
    library_file = {
        "factor": "reference-library.json",
        "prediction": "feature-library.json",
        "end_to_end": "feature-library.json",
        "diagnosis": "feature-library.json",
    }.get(contract["kind"])
    archive = frozen / library_file if library_file else None
    task = Task.load(
        task_path, frozen_library=archive if archive and archive.is_file() else None
    )
    if contract.get("walk_forward_fold") and not task.walk_forward_fold:
        from .walk_forward import expand
        matches = [t for t in expand(task) if t.id == contract["id"]]
        if len(matches) != 1:
            raise ValueError("frozen walk-forward task does not match base task")
        task = matches[0]
    if (contract.get("allocation_rules") or {}).get("rule") == "allocation-utility-v1":
        task = task.with_v1_allocation_execution()
    # Restore historical research budgets only. Grading windows and rules are unchanged.
    if task.version == 2 and not task.prediction_level:
        if task.timeout_seconds == 8000 and contract.get("timeout_seconds") == 5000:
            task = task.model_copy(update={"timeout_seconds": 5000})
        if task.python_call_timeout_seconds == 300 and contract.get("python_call_timeout_seconds") is None:
            task = task.model_copy(update={"python_call_timeout_seconds": None})
    # Reverse only the published mining v1 -> v2 migration for pre-limit runs.
    # Keep operator-owned windows, penalties, horizon and library. grade_run
    # still compares the entire contract and the original implementation digest.
    if (task.mining_rules and "python_call_timeout_seconds" not in contract
            and (contract.get("mining_rules") or {}).get("rule") == "rank-mining-v1"):
        config = task.model_dump()
        config["python_call_timeout_seconds"] = None
        config["mining_rules"].pop("min_residual_variance_ratio", None)
        config["mining_rules"]["rule"] = "rank-mining-v1"
        task = Task.model_validate(config)
    return task


def _legacy_mining_digest(task, parser="_factor_v1.py"):
    """The pre-Alpha158 digest used the full parser text, not a file name."""
    directory = Path(__file__).parent / "evaluation"
    files = ["_mining_v1.py", parser, "metrics.py", "qlib_data.py"]
    if task.mining_rules.rule == "rank-mining-v2":
        files.append("mining.py")
    return fingerprint(dict(
        rules=task.mining_rules.model_dump(mode="json"), horizon=task.horizon,
        library=task.reference_library.digest if task.reference_library else None,
        implementation=[(directory / p).read_text() for p in files]))


def grade_run(task, frozen, output, market, *, snapshot_store=None):
    frozen, output = Path(frozen).resolve(), Path(output).resolve()
    if output == frozen or frozen in output.parents:
        raise ValueError("use a separate output directory for regrading")
    output.mkdir(parents=True, exist_ok=True)
    raw = read(frozen / "result.json")
    contract = read(frozen / "task.json")
    current = task.model_dump(mode="json")
    # Pre-audit records did not serialize these fields. Only the historical
    # repair evaluator ever had an implicit equal-weight specification.
    for field in ("end_to_end_level", "allocation_rules", "prediction_level", "walk_forward_fold", "mining_rules", "diagnosis_rules", "baseline_features", "python_call_timeout_seconds"):
        if field not in contract and (current.get(field) is None or
                (field == "diagnosis_rules" and task.diagnosis == "repair"
                 and raw.get("evaluator") == "diagnosis-daily-3-hfq")):
            current.pop(field, None)
    old_end_to_end = False
    if task.end_to_end_level:
        from .evaluation.end_to_end import rules_digest
        if raw.get("rules_sha256") != rules_digest(task):
            old_end_to_end = raw.get("rules_sha256") == rules_digest(task,archived=True)
            if not old_end_to_end:
                raise ValueError("end-to-end rules differ from frozen run")
    if task.allocation_rules:
        from .evaluation.allocation import rules_digest
        if raw.get("rules_sha256") != rules_digest(task):
            raise ValueError("allocation rules differ from frozen run")
    if task.prediction_level:
        from .evaluation.forecast import rules_digest
        if raw.get("rules_sha256") != rules_digest(task):
            raise ValueError("prediction rules differ from frozen run")
    old_parser = old_driver = False
    if task.mining_rules:
        from .evaluation.mining import rules_digest
        if raw.get("rules_sha256") != rules_digest(task):
            if raw.get("rules_sha256") == _legacy_mining_digest(task, "_factor_v2.py"):
                old_parser = "pre_vwap"
            elif raw.get("rules_sha256") == _legacy_mining_digest(task):
                old_parser = True
            else:
                raise ValueError("mining rules differ from frozen run")
    if task.diagnosis in ("audit", "fraction"):
        from .evaluation.diagnosis import replay_uses_legacy_driver
        old_driver = replay_uses_legacy_driver(task, raw.get("rules_sha256"))
    if "diagnosis_trials" not in contract and current.get("diagnosis_trials") is None:
        current.pop("diagnosis_trials", None)
    if contract["version"] == 1:
        current = {k: v for k, v in current.items() if k in contract}
    for doc in (current, contract):
        doc.pop("factor_library_path", None)  # installation paths can differ
    if contract != current or raw.get("evaluator") != task.evaluator_version:
        raise ValueError("frozen task or evaluator version does not match")
    if (
        raw.get("submitted")
        and task.feature_library
        and raw.get("feature_library_hash") != task.feature_library.digest
    ):
        raise ValueError("feature library differs from frozen run")
    result = {
        k: v
        for k, v in raw.items()
        if k
        not in (
            "metrics",
            "status",
            "scoring_status",
            "publication",
            "factor_screening",
        )
    }
    result["scoring_status"] = "not_started"
    if not raw.get("submitted"):
        result.update(status=raw["status"], submitted=False)
    else:
        started = time.monotonic()
        snap_ref_path = frozen / "snapshot-ref.json"
        if snap_ref_path.is_file():
            ref = read(snap_ref_path)
            if snapshot_store is None:
                raise ValueError(f"frozen run requires local snapshot {ref.get('snapshot_id')} ({ref.get('snapshot_sha256')})")
            if snapshot_store.snapshot_sha256 != ref.get("snapshot_sha256"):
                raise DataConflict(
                    f"snapshot digest differs from frozen run: expected {ref.get('snapshot_sha256')}, got {snapshot_store.snapshot_sha256}"
                )
        elif snapshot_store is None:
            snapshot = frozen / "market-snapshot"
            if snapshot.is_dir():
                from .data.market_snapshot import MarketSnapshot

                market = MarketSnapshot(market, snapshot)
        run = Run(task, market, output / "grading-runs", library_dir=output / "library", snapshot_store=snapshot_store)
        try:
            if run.library and raw.get("library_version") != run.library.version:
                raise ValueError("reference library differs from frozen run")
            record = read(frozen / "submissions/final.json")
            events = (
                json.loads(line)
                for line in (frozen / "events.jsonl").read_text().splitlines()
            )
            freeze = [event for event in events if event["event"] == "frozen"]
            if len(freeze) != 1 or freeze[0].get("sha256") != raw.get("sha256"):
                raise ValueError("missing or inconsistent freeze record")
            if task.bundled:
                index = record.get("candidate")
                if type(index) is not int or not 0 <= index <= task.max_trials:
                    raise CandidateError("invalid frozen candidate number")
                relative = f"submissions/{index}.bundle"
                if record.get("bundle") != relative or record.get("image") != freeze[
                    0
                ].get("image"):
                    raise ValueError("model bundle or image differs from freeze record")
                if not re.fullmatch(r"sha256:[0-9a-f]{64}", record["image"]):
                    raise ValueError("frozen model requires an immutable image digest")
                if (
                    record.get("sha256") != raw["sha256"]
                    or bundle_digest(frozen / relative) != raw["sha256"]
                ):
                    raise ValueError("frozen model bundle digest mismatch")
                run.final = record
            else:
                if fingerprint(record["source"]) != raw["sha256"]:
                    raise ValueError("frozen source digest mismatch")
                run.final = record["source"]
            result["final"] = os.path.relpath(frozen / "submissions/final.json", output)
            if task.bundled:
                result["bundle"] = os.path.relpath(frozen / relative, output)
            previous = {}
            for line in (frozen / "events.jsonl").read_text().splitlines():
                item = json.loads(line)
                if item["event"] == "source":
                    previous[(item["interface"], encoded(item["params"]))] = item[
                        "sha256"
                    ]
            checked = {}
            changed = set()
            record_event = run.session.event

            def check_market(name, **fields):
                record_event(name, **fields)
                if name == "source":
                    key = (fields["interface"], encoded(fields["params"]))
                    checked[key] = fields["sha256"]
                    if key in previous and previous[key] != checked[key]:
                        changed.add(key)
                        raise DataConflict(f"market data changed for {key[0]} {key[1]}")

            run.session.event = check_market
            from .evaluation.factor import legacy_parser
            from .evaluation.strategy import legacy_allocation
            parser_token = legacy_parser.set(old_parser)
            from .evaluation.end_to_end import strict_replays
            replay_token = strict_replays.set(old_end_to_end)
            driver_token = legacy_allocation.set(old_driver)
            try:
                run.grade_final(result, submission_root=frozen)
            finally:
                strict_replays.reset(replay_token)
                legacy_allocation.reset(driver_token)
                legacy_parser.reset(parser_token)
            for name in ("signals.parquet", "factors.parquet", "trades.parquet", "nav.parquet", "allocation-risk.parquet"):
                artifact = run.report.path / name
                if artifact.is_file():
                    artifact.replace(output / name)
            if task.diagnosis == "fraction":
                for folder in run.report.path.glob("window-*"):
                    if folder.is_dir():
                        shutil.copytree(folder, output / folder.name, dirs_exist_ok=True)
            result["market_data_checks"] = {
                "overlap": len(checked.keys() & previous.keys()),
                "changed": len(changed),
                "new": len(checked.keys() - previous.keys()),
            }
            if changed:
                result.pop("metrics", None)
                result.update(
                    status="data_inconsistent",
                    scoring_status="failed",
                    failure_stage="hidden_scoring",
                    error="market data differs from frozen run",
                    changed_sources=[
                        {"interface": name, "params": json.loads(params)}
                        for name, params in sorted(changed)
                    ],
                )
            if result.get("factor_screening"):
                shutil.copyfile(
                    run.report.path / "factor-screening.json",
                    output / "factor-screening.json",
                )
            result["grading_seconds"] = time.monotonic() - started
        finally:
            run.close()
    with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as stream:
        stream.write(encoded(result) + "\n")
    Path(stream.name).replace(output / "result.json")
    return result
