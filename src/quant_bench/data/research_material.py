"""Isolated research source workers and public source descriptions."""
import json
import os
import subprocess
import sys

from quant_bench.data.market.akshare import data_proxy_env

RETRY_STATUSES = {"akshare_reports": {"timeout"}, "duckduckgo": {"blocked", "timeout"}}
RETRY_DELAYS = (1, 2, 4)


def child_env(source=None):
    env = os.environ.copy()
    if source != "openreview":
        for name in ("OPENREVIEW_USER", "OPENREVIEW_USERNAME", "OPENREVIEW_PASS", "OPENREVIEW_PASSWORD"):
            env.pop(name, None)
    return env


def retrieve(source, query, cutoff, seconds):
    # Upstream SDKs perform their own retries. Bound the complete source call,
    # including version verification, using the run's remaining wall time.
    try:
        result = subprocess.run([sys.executable, "-m", "quant_bench.data.research_sources"],
                                input=json.dumps([source, query, cutoff.isoformat()]),
                                env={**child_env(source), **data_proxy_env()},
                                capture_output=True, text=True, check=True, timeout=seconds)
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return [], "timeout"
    except (subprocess.CalledProcessError, ValueError):
        return [], "unavailable"


SOURCE_GUIDANCE = {
    "financial_statements": "Use get_financial_statements(symbol, as_of, report_period, statement_type) for archived statements. Omit report_period for the latest visible period. Items retain filing-specific units and scope. Follow next_offset for more items.",
    "arxiv": "Research papers on arXiv. Search first versions by keyword or ID. Frozen collections also search indexed full text and support legacy IDs. Use read_document with part='fulltext' to read available text.",
    "openreview": "Public paper submissions on OpenReview. Search by keywords.",
    "github": "Historical repository files on GitHub. Pass 'owner/repo' and the file path separately.",
    "cninfo_announcements": "Company announcements filed with CNINFO. Use a task stock symbol followed by optional keywords. You may set start_date (YYYY-MM-DD).",
    "akshare_news": "Stock news from AKShare. Use a task stock symbol followed by optional keywords.",
    "akshare_reports": "Equity research reports from AKShare. Use a task stock symbol followed by optional keywords.",
    "alternative_news_cctv": "CCTV evening news transcripts. Use the broadcast date (YYYY-MM-DD) followed by optional keywords.",
}


def research_guidance(sources, timezone="Asia/Shanghai"):
    lines = [
        ("Optional research sources. Use read_document(result_id=...) to read a returned version."
         if set(sources) - {"financial_statements"} else "Optional structured financial statements."),
        f"as_of is the decision date in {timezone}. Only material available by the end of the previous calendar day is visible. Omitting as_of uses the task's research cutoff.",
    ]
    if set(sources) & {"arxiv", "openreview"}:
        lines.append("Use search_papers(query, source='all') for papers.")
    if set(sources) - {"arxiv", "openreview", "github", "financial_statements"}:
        lines.append("Use search_news(query, source=...) for announcements, reports and news.")
    if "github" in sources:
        lines.append("Use browse_code(repo, path) for historical repository files.")
    lines.extend(f"- {source}: {SOURCE_GUIDANCE[source]}" for source in sources)
    return "\n".join(lines)
