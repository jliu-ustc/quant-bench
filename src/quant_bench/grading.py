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
    }.get(contract["kind"])
    archive = frozen / library_file if library_file else None
    return Task.load(
        task_path, frozen_library=archive if archive and archive.is_file() else None
    )


def grade_run(task, frozen, output, market, *, snapshot_store=None):
    frozen, output = Path(frozen).resolve(), Path(output).resolve()
    if output == frozen or frozen in output.parents:
        raise ValueError("use a separate output directory for regrading")
    output.mkdir(parents=True, exist_ok=True)
    raw = read(frozen / "result.json")
    contract = read(frozen / "task.json")
    current = task.model_dump(mode="json")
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
            if run.research:
                index = record.get("candidate")
                if type(index) is not int or not 1 <= index <= task.max_trials:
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
            if run.research:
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
            run.grade_final(result, submission_root=frozen)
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
