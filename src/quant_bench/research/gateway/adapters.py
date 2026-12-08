"""Stage 3: Host-isolated upstream source adapters (Papers, News/Announcements, GitHub SWH)."""
from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Protocol
from urllib.parse import quote

import requests

from quant_bench.data.market.akshare import data_proxy_env
from quant_bench.data.research_material import RETRY_DELAYS, RETRY_STATUSES, child_env, retrieve


SWH_API = "https://archive.softwareheritage.org/api/1"
SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.ASCII)
MAX_CODE_BYTES = 256 * 1024
MAX_DIR_ENTRIES = 200


class UpstreamAdapter(Protocol):
    """Pluggable upstream interface (allows deterministic mock injection in tests)."""

    def fetch_search(self, source: str, query: Any, cutoff: datetime, timeout: float) -> tuple[list[dict], str]: ...

    def fetch_fulltext(self, source: str, metadata: dict, cutoff: datetime, timeout: float) -> tuple[str | None, str | None, str]: ...


def _swh_get(url: str, **params) -> requests.Response:
    resp = requests.get(url, params=params, timeout=(5, 12))
    resp.raise_for_status()
    return resp


def _resolve_swh_revision(repo: str, cutoff: datetime) -> tuple[str, dict] | None:
    """Resolve the latest Software Heritage full visit on or before cutoff to a 40-char git revision SHA."""
    origin = f"https://github.com/{repo}"
    before = None
    visit = None
    for _ in range(10):
        params: dict[str, Any] = {"per_page": 100}
        if before is not None:
            params["last_visit"] = before
        visits = _swh_get(f"{SWH_API}/origin/{origin}/visits/", **params).json()
        eligible = [
            v for v in visits
            if v.get("origin") == origin
            and v.get("status") == "full"
            and SHA_RE.fullmatch(v.get("snapshot") or "")
            and datetime.fromisoformat(v["date"]) <= cutoff
        ]
        if eligible:
            visit = max(eligible, key=lambda v: v["date"])
            break
        if len(visits) < 100 or before == visits[-1]["visit"]:
            return None
        before = visits[-1]["visit"]
    if visit is None:
        return None

    snap_url = f"{SWH_API}/snapshot/{visit['snapshot']}/"
    branch = "HEAD"
    for _ in range(4):
        branches = _swh_get(snap_url, branches_from=branch, branches_count=1).json().get("branches", {})
        entry = branches.get(branch)
        if not entry:
            return None
        target = entry.get("target", "")
        target_type = entry.get("target_type")
        if target_type == "revision" and SHA_RE.fullmatch(target):
            return target, visit
        if target_type != "alias":
            return None
        branch = target
    return None


def github_browse_swh(repo: str, path: str, cutoff: datetime) -> tuple[list[dict], str]:
    """Browse a GitHub directory or read a file strictly at the Software Heritage PIT-pinned revision SHA."""
    resolved = _resolve_swh_revision(repo, cutoff)
    if resolved is None:
        return [], "ok"
    rev_sha, visit = resolved

    clean_path = path.strip().strip("/")
    # Walk directory tree via SWH so we distinguish directories vs files without touching GitHub HEAD.
    rev_info = _swh_get(f"{SWH_API}/revision/{rev_sha}/").json()
    cur_dir_sha = rev_info.get("directory")
    if not cur_dir_sha or not SHA_RE.fullmatch(cur_dir_sha):
        return [], "ok"

    target_type = "dir"
    if clean_path:
        segments = clean_path.split("/")
        for idx, seg in enumerate(segments):
            entries = _swh_get(f"{SWH_API}/directory/{cur_dir_sha}/").json()
            match = next((e for e in entries if e.get("name") == seg), None)
            if match is None:
                return [], "ok"
            etype = match.get("type")
            if idx < len(segments) - 1:
                if etype != "dir":
                    return [], "ok"
                cur_dir_sha = match["target"]
            else:
                target_type = etype
                if etype == "dir":
                    cur_dir_sha = match["target"]

    if target_type == "dir":
        entries = _swh_get(f"{SWH_API}/directory/{cur_dir_sha}/").json()
        lines = []
        for e in sorted(entries, key=lambda x: (0 if x.get("type") == "dir" else 1, str(x.get("name") or "")))[:MAX_DIR_ENTRIES]:
            kind = "dir" if e.get("type") == "dir" else "file"
            size = e.get("length")
            suffix = "/" if kind == "dir" else (f" ({size} B)" if isinstance(size, int) else "")
            lines.append(f"{kind:4s}  {e.get('name', '')}{suffix}")
        truncated = len(entries) > MAX_DIR_ENTRIES
        title = f"{repo}/{clean_path}" if clean_path else repo
        return [
            {
                "title": title,
                "version": rev_sha,
                "available_at": visit["date"],
                "evidence": visit["snapshot"],
                "abstract": "\n".join(lines) if lines else "(empty directory)",
                "source": "github",
                "entry_kind": "directory",
                "truncated": truncated,
            }
        ], "ok"

    # File fetch at immutable revision SHA (never movable branch/tag).
    raw_url = f"https://raw.githubusercontent.com/{repo}/{rev_sha}/{quote(clean_path)}"
    with requests.get(raw_url, stream=True, timeout=(5, 12), allow_redirects=False) as resp:
        if resp.status_code == 404:
            return [], "ok"
        resp.raise_for_status()
        if resp.status_code != 200:
            raise ValueError(f"unexpected code response: {resp.status_code}")
        content = bytearray()
        for block in resp.iter_content(16384):
            content.extend(block)
            if len(content) > MAX_CODE_BYTES:
                raise ValueError("code file exceeds 256 KiB limit")
    return [
        {
            "title": f"{repo}/{clean_path}",
            "version": rev_sha,
            "available_at": visit["date"],
            "evidence": visit["snapshot"],
            "abstract": content.decode("utf-8", errors="replace"),
            "source": "github",
            "entry_kind": "file",
        }
    ], "ok"


def _run_github_subprocess(repo: str, path: str, cutoff: datetime, timeout: float) -> tuple[list[dict], str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "quant_bench.research.gateway.adapters"],
            input=json.dumps(["github_browse", repo, path, cutoff.isoformat()]),
            env={**child_env("github"), **data_proxy_env()},
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
        rows, status = json.loads(proc.stdout)
        return rows, status
    except subprocess.TimeoutExpired:
        return [], "timeout"
    except (subprocess.CalledProcessError, ValueError):
        return [], "unavailable"


class SubprocessUpstreamAdapter:
    """Default host-isolated adapter calling upstream sources via bounded subprocesses."""

    def __init__(self, *, event_cb=None):
        self.event_cb = event_cb

    def fetch_search(self, source: str, query: Any, cutoff: datetime, timeout: float) -> tuple[list[dict], str]:
        if source == "sec_edgar":
            # Placeholder slot for upcoming US market SEC EDGAR integration.
            return [], "not_configured"

        if source == "github":
            parts = str(query).strip().split(maxsplit=1)
            repo = parts[0]
            path = parts[1] if len(parts) > 1 else ""
            return _run_github_subprocess(repo, path, cutoff, timeout)

        rows, status = [], "timeout"
        deadline = time.monotonic() + max(1.0, timeout)
        for attempt, delay in enumerate((0, *RETRY_DELAYS), start=1):
            if delay:
                if deadline - time.monotonic() <= delay:
                    break
                time.sleep(delay)
            remaining = min(timeout, deadline - time.monotonic())
            if remaining <= 0:
                break
            rows, status = retrieve(source, query, cutoff, remaining)
            if status not in RETRY_STATUSES.get(source, ()):
                break
        return rows, status

    def fetch_fulltext(self, source: str, metadata: dict, cutoff: datetime, timeout: float) -> tuple[str | None, str | None, str]:
        if source == "arxiv":
            version = metadata.get("version")
            if not version:
                return None, None, "unavailable"
            content, status = retrieve("arxiv_pdf", version, cutoff, timeout)
            if status != "ok" or not isinstance(content, str):
                return None, None, status
            return content, None, "ok"

        if source == "cninfo_announcements":
            url = metadata.get("url")
            if not url:
                return None, None, "unavailable"
            content, status = retrieve("cninfo_pdf", url, cutoff, timeout)
            if status != "ok" or not isinstance(content, (list, tuple)) or len(content) != 2:
                return None, None, status
            return str(content[0]), str(content[1]), "ok"

        return None, None, "unavailable"


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
    cmd = json.load(sys.stdin)
    if cmd[0] == "github_browse":
        _, repo_arg, path_arg, cutoff_iso = cmd
        try:
            out = github_browse_swh(repo_arg, path_arg, datetime.fromisoformat(cutoff_iso))
        except (requests.RequestException, ValueError):
            out = ([], "unavailable")
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(json.dumps([[], "unavailable"]))
