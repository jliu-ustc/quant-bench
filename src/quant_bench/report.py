import hashlib
import json
import time
from pathlib import Path

from quant_bench.contracts import (FACTOR_VERSIONS, LEGACY_FACTOR_VERSIONS, LEGACY_LIBRARY_FACTOR_VERSIONS,
                                   LIBRARY_FACTOR_VERSIONS)

LIBRARY_SCORE_VERSIONS = LEGACY_LIBRARY_FACTOR_VERSIONS + LIBRARY_FACTOR_VERSIONS


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def fingerprint(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def summarize_usage(directory, *, include_scores=False):
    if not directory.is_dir():
        raise ValueError(f"Runs directory does not exist or is not a directory: {directory}")
    by_source = {}
    missing_usage = 0
    unknown_source = 0
    reports = 0
    scores = {}
    unversioned = 0
    paths = list(directory.glob("*/result.json"))
    rolling = []
    manifests = list(directory.glob("wfo-*/walk-forward.json"))
    if (directory / "walk-forward.json").is_file():
        manifests.append(directory / "walk-forward.json")
    for manifest in manifests:
        bundle = json.loads(manifest.read_text())
        if "trials" not in bundle:  # Harbor stores its own per-trial records.
            continue
        if manifest.parent != directory:
            paths.extend(manifest.parent.glob("*/result.json"))
        if include_scores:
            rolling.extend(dict(item, directory=manifest.parent.name)
                           for item in bundle["walk_forward"])
    for path in paths:
        result = json.loads(path.read_text())
        # Harbor job summaries share the runs directory with native results.
        if "n_total_trials" in result and "stats" in result and "task_id" not in result:
            continue
        reports += 1
        if include_scores and result.get("status") == "scored":
            # Old runs stored the task ID and evaluator in task.json and the start event.
            task, version = result.get("task_id"), result.get("evaluator")
            task_file, events = path.with_name("task.json"), path.with_name("events.jsonl")
            if not task and task_file.is_file():
                task = json.loads(task_file.read_text()).get("id")
            if not version and events.is_file():
                with events.open() as stream:
                    for line in stream:
                        item = json.loads(line)
                        if item.get("event") == "start":
                            version = item.get("evaluator")
                            break
            if task and version:
                versions = scores.setdefault(task, {})
                if version in LIBRARY_SCORE_VERSIONS:
                    versions = versions.setdefault(version, {}).setdefault("by_library_version", {})
                    group_key = result["library_version"]
                elif result.get("feature_library_hash"):
                    versions = versions.setdefault(version, {}).setdefault("by_feature_library", {})
                    group_key = result["feature_library_hash"]
                else:
                    group_key = version
                group = versions.setdefault(group_key, {})
                group.setdefault("metrics", {})
                group["runs"] = group.get("runs", 0) + 1
                metrics = result.get("metrics", {})
                if version in FACTOR_VERSIONS + LEGACY_FACTOR_VERSIONS + LIBRARY_SCORE_VERSIONS:
                    counts = group.setdefault("eligibility", {"eligible": 0, "ineligible": 0, "not_evaluable": 0})
                    status = metrics.get("eligibility")
                    if status not in ("eligible", "ineligible", "not_evaluable"):
                        status = "unknown"
                    counts[status] = counts.get(status, 0) + 1
                    names = ("ic", "icir", "rank_ic", "rank_icir", "factor_rank_turnover")
                    metrics = {key: metrics.get(key) for key in names} if status == "eligible" else {}
                for name, value in metrics.items():
                    if type(value) in (float, int):
                        metric = group["metrics"].setdefault(name, {"runs": 0, "sum": 0.0})
                        metric["runs"] += 1
                        metric["sum"] += value
            else:
                unversioned += 1
        usage = result.get("usage")
        source = result.get("usage_source")
        if usage is None:
            missing_usage += 1
            continue
        if type(usage) is not int or usage < 0:
            raise ValueError(f"{path}: usage must be a non-negative integer or null")
        if source is None:
            unknown_source += 1
            continue
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{path}: usage_source must be a non-empty string or null")
        group = by_source.setdefault(source, {"runs": 0, "total_tokens": 0})
        group["runs"] += 1
        group["total_tokens"] += usage

    for group in by_source.values():
        group["mean_tokens"] = group["total_tokens"] / group["runs"]
    summary = {"runs_with_result": reports, "usage_by_source": by_source,
            "runs_without_usage": missing_usage, "runs_with_unattributed_usage": unknown_source}

    if rolling:
        summary["walk_forward"] = rolling
    if include_scores:
        for versions in scores.values():
            for version_group in versions.values():
                groups = []
                if "metrics" in version_group:
                    groups.append(version_group)
                for key in ("by_library_version", "by_feature_library"):
                    groups.extend(version_group.get(key, {}).values())
                for group in groups:
                    for metric in group["metrics"].values():
                        metric["mean"] = metric.pop("sum") / metric["runs"]
        summary.update(scores_by_task_and_evaluator=scores, scored_runs_without_version_or_task=unversioned)
    return summary


class RunLogExists(FileExistsError):
    pass


def run_names(kind):
    while True:
        now = time.time()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        yield f"{kind}_{stamp}"
        # The caller requests another name only if this second was already claimed.
        time.sleep(max(0, int(now) + 1 - time.time()))


class Report:
    def __init__(self, directory, task, progress=None, *, name_in_use=None):
        self.progress = progress
        root = Path(directory).resolve()
        root.mkdir(parents=True, exist_ok=True)
        open_log = getattr(progress, "open_run_log", None)
        for name in run_names(task.kind):
            if name_in_use is not None and name_in_use(name):
                continue
            path = root / name
            try:
                path.mkdir(mode=0o700)
            except FileExistsError:
                continue
            try:
                self.log_path = open_log(path) if open_log else None
            except OSError as exc:
                path.rmdir()
                if isinstance(exc, RunLogExists):
                    continue
                raise
            self.path = path
            break
        (self.path / "submissions").mkdir()

    def write(self, name, value):
        path = self.path / name
        temp = path.with_suffix(".tmp")
        temp.write_text(encoded(value) + "\n")
        temp.replace(path)

    def event(self, event, *, operator_fields=None, **info):
        with (self.path / "events.jsonl").open("a") as stream:
            stream.write(encoded({"time": time.time(), "event": event, **info}) + "\n")
        # Raw exceptions and process output belong only in the private operator log.
        self.notify(event, **info, **(operator_fields or {}))

    def notify(self, event, **info):
        if self.progress is not None:
            self.progress(event, **info)


# === Credential redaction (from diagnostics.py) ===
"""Scrub credentials before persisting or displaying native diagnostics."""
import os
import re


def secret_values():
    return sorted((v for k, v in os.environ.items() if len(v) >= 5 and
                   re.search(r"(?:KEY|TOKEN|PASSWORD|SECRET|PASS)$", k, re.I)), key=len, reverse=True)


def redact(text, secrets=None):
    for secret in secret_values() if secrets is None else secrets:
        text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"(?i)\b(Bearer|Basic)\s+[^\s\"',}]+", r"\1 [REDACTED]", text)
    return re.sub(r"""(?ix)((?:api[_-]?key|password|access[_-]?token|refresh[_-]?token|client[_-]?secret)
                      ["' ]*[:=]["' ]*)[^\s"',}]+""", r"\1[REDACTED]", text)


def diagnostic_text(value):
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(value))
    return redact("".join(c for c in text if c.isprintable() or c in "\n\t")).strip()


# === Call metadata & safe error tracing (from trace.py) ===
"""Persist call metadata without copying free-form arguments or provider responses."""
import re
from .contracts import PYTHON_BUDGET_EXHAUSTED
from .report import fingerprint

TOOLS = {"submit_gpu_job", "get_gpu_job", "wait_gpu_job", "cancel_gpu_job", "list_reference_factors", "run_python", "trial", "submit_final", "search_papers", "search_news",
         "browse_code", "get_financial_statements", "read_document", "get_market_bars", "get_trading_calendar", "get_symbol_meta",
         "get_universe_members", "aggregate_result", "compute_result", "summarize_market_bars"}


def request_summary(args):
    FIELDS = ("open", "high", "low", "close", "volume")
    summary = {}
    for key, pattern in (("symbol", r"(sh|sz)[0-9]{6}"), ("start", r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
                         ("end", r"[0-9]{4}-[0-9]{2}-[0-9]{2}"), ("result_id", r"[0-9a-f]{32}")):
        if key in args:
            value = args[key]
            summary[key] = value if isinstance(value, str) and re.fullmatch(pattern, value) else "<invalid>"
    if "columns" in args and isinstance(args["columns"], list):
        summary["columns"] = [v if v in FIELDS else "<unknown>" for v in args["columns"][:16]]
    for k, allowed in (("column", FIELDS),
                       ("operation", ("mean","min","max","sum","std","count"))):
        if k in args:
            summary[k] = args[k] if args[k] in allowed else "<unknown>"
    return summary


def safe_error(exc):
    # Worker exceptions, bad dates and Python type errors can echo arbitrary input.
    if getattr(exc, "code", None) == "REJECT_INVALID_DATE":
        return "invalid ISO date"
    msg = str(exc)
    fixed = {PYTHON_BUDGET_EXHAUSTED, "use a task symbol followed by optional keywords", "versioned PDF unavailable", "unavailable research part", "research source disabled", "invalid research query", "invalid research offset",
             "invalid research cutoff", "unknown research result", "search from offset zero first", "Queries must use a task symbol and dates within training.", "unknown or empty field selection",
             "unknown interface", "unknown result or column", "unknown result", "unsupported aggregation",
             "invalid formula syntax", "unknown field, operator or unsupported syntax",
             "quantile must be a numeric literal in [0,1]",
             "window must be a positive literal in [1,252]", "no valid cross-sectional ranks",
             "budget or position cap exceeded", "turnover cap exceeded", "invalid weight map",
             "missing or oversized candidate", "invalid formula length or field",
             "unknown tool", "invalid computation", "summarize result within 8192 characters",
             "request id already used for different arguments", "run closed", "unknown candidate",
             "missing or oversized submission", "provide exactly one source or candidate",
             "trial budget exhausted; submit_final remains available", "missing required OHLCV fields",
             "duplicate or out-of-range bar", "invalid OHLCV", "non-finite OHLCV", "duplicate trading sessions",
             "invalid argument count", "expected series", "invalid formula arithmetic",
             "factor must return an instrument panel", "non-finite prediction",
             "predict(rows) must return one number per row in input order",
             "calendar missing or evaluation period too short", "worker output deadline",
             "incomplete worker reply", "worker terminated or output limit exceeded",
             "provide Python source up to 32 KiB", "invalid bundle directory", "invalid bundle path",
             "bundle_dir must be relative to /work", "select a scored candidate", "provide bundle_dir",
             "cannot snapshot bundle; check directory and 32 MiB size limit", "invalid or oversized bundle",
             "bundle must contain only regular files and directories", "bundle needs predict.py",
             "invalid predict.py", "invalid bundle archive", "invalid prediction output",
             "predict failed to load or return finite predictions for all requested symbols",
             "prediction process failed", "non-finite prediction metric", "prediction time limit exceeded",
             "research time exhausted", "quant-bench/total_tokens must be a non-negative integer"}
    fixed.update({"announcement PDF unavailable", "invalid announcement interval", "start_date requires cninfo_announcements"})
    if re.fullmatch(r"(sh|sz)\d{6} [\d-]{10}: (?:hfq change and ex-date disagree|ex-date outside trading calendar|unsupported stock distribution|"
                    r"missing preceding quote|incomplete implemented distribution|conflicting dividend records|"
                    r"distribution reference [\d.]+ disagrees with hfq [\d.eE+-]+ -> [\d.eE+-]+|"
                    r"raw close [\d.eE+-]+ x [\d.eE+-]+ differs from hfq [\d.eE+-]+)", msg):
        return msg
    if msg in fixed or re.fullmatch(r"AKTools [a-z_]+ unavailable \([A-Za-z]+\)", msg):
        return msg
    if re.fullmatch(r"(sh|sz)[0-9]{6} [0-9-]{10}: missing (valid execution open|decision close|valid daily price limits)", msg):
        return msg
    if re.fullmatch(r"(sh|sz)[0-9]{6} [0-9-]{10}: suspension report unavailable", msg):
        return msg
    if isinstance(exc, KeyError):
        return "missing required field"
    if msg.startswith("Invalid isoformat string"):
        return "invalid ISO date"
    if msg.startswith("candidate execution failed: "):
        match = re.match(r"candidate execution failed: (KeyError|IndexError|TypeError|SyntaxError|NameError|ValueError|ZeroDivisionError|OverflowError):", msg)
        return f"candidate execution failed ({match[1]})" if match else "candidate execution failed"
    if isinstance(exc, TypeError):
        return "invalid argument type or signature"
    return type(exc).__name__


def request_tag(request_id):
    return fingerprint(request_id)
