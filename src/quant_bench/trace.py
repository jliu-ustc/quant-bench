"""Persist call metadata without copying free-form arguments or provider responses."""
import re
from .contracts import PYTHON_BUDGET_EXHAUSTED
from .data.policy import FIELDS
from .report import fingerprint

TOOLS = {"submit_gpu_job", "get_gpu_job", "wait_gpu_job", "cancel_gpu_job", "list_reference_factors", "run_python", "trial", "submit_final", "search_papers", "search_news",
         "browse_code", "get_financial_statements", "read_document", "get_market_bars", "get_trading_calendar", "get_symbol_meta",
         "get_universe_members", "aggregate_result", "compute_result", "summarize_market_bars"}


def request_summary(args):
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
