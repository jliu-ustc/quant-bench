#!/usr/bin/env python3
"""Search public submissions indexed by OpenReview's v2 and legacy v1 APIs."""
import os
from datetime import datetime, timezone

from requests.adapters import HTTPAdapter

from ._http_runtime import configure_external_session

OPENREVIEW_DEFAULT_VENUES = [
    "ICLR.cc/2023/Conference", "ICLR.cc/2024/Conference", "ICLR.cc/2025/Conference", "ICLR.cc/2026/Conference",
    "NeurIPS.cc/2023/Conference", "NeurIPS.cc/2024/Conference", "NeurIPS.cc/2025/Conference",
    "ICML.cc/2023/Conference", "ICML.cc/2024/Conference", "ICML.cc/2025/Conference",
]


class OpenReviewAuthError(Exception):
    """A deliberately credential-free error for the research worker."""


def _no_interactive_mfa(_method):
    raise OpenReviewAuthError("interactive MFA is unavailable in a research worker")


def _openreview_clients():
    import openreview

    # This connector runs in a dedicated subprocess. Suppress the SDK's implicit
    # login so the timeout/redirect policy is installed before the first POST.
    sdk_env = {k: os.environ.pop(k) for k in ("OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD") if k in os.environ}
    try:
        v2 = openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net")
        v1 = openreview.Client(baseurl="https://api.openreview.net")
    finally:
        os.environ.update(sdk_env)
    for client in (v2, v1):
        configure_external_session(client.session, "openreview")
        client.session.max_redirects = 0

    user = os.getenv("OPENREVIEW_USER") or sdk_env.get("OPENREVIEW_USERNAME")
    password = os.getenv("OPENREVIEW_PASS") or sdk_env.get("OPENREVIEW_PASSWORD")
    if bool(user) != bool(password):
        raise OpenReviewAuthError("incomplete OpenReview credentials")
    if user:
        try:
            v2.session.mount(v2.login_url, HTTPAdapter(max_retries=0))
            v2.login_user(username=user, password=password, mfa_code_provider=_no_interactive_mfa)
            # Both official APIs accept the same bearer; do not send the password twice.
            v1.headers["Authorization"] = v2.headers["Authorization"]
        except Exception:
            raise OpenReviewAuthError("OpenReview authentication failed") from None
    return v2, v1


def _public_field(content, key, default):
    field = content.get(key, default)
    if isinstance(field, dict):
        if ("readers" in field and "everyone" not in (field["readers"] or [])) or field.get("nonreaders"):
            return default
        return field.get("value", default)
    return field


def _or_note_to_paper(note, venues):
    if ("everyone" not in (note.readers or []) or getattr(note, "nonreaders", None) or not note.id
            or note.forum != note.id or note.replyto or getattr(note, "ddate", None)):
        return None
    content = note.content or {}
    venue = _public_field(content, "venueid", "")
    if venue not in venues:
        # Legacy v1 submissions may have no venueid. Do not accept reviews or comments.
        invitation = getattr(note, "invitation", "") or ""
        venue, _, kind = invitation.partition("/-/")
        if venue not in venues or kind not in ("Blind_Submission", "Submission"):
            return None
    title = _public_field(content, "title", "")
    abstract = _public_field(content, "abstract", "")
    authors = _public_field(content, "authors", [])
    if not all(isinstance(v, str) and v.strip() for v in (title, abstract)):
        return None
    return dict(title=title.strip(), abstract=abstract.strip(), authors=[authors] if isinstance(authors, str) else authors,
                url=f"https://openreview.net/forum?id={note.id}", venue=venue, public=True,
                online_ms=note.odate, modified_ms=note.tmdate)


def _eligible(row, words, start_year, end_year, cutoff):
    if not row:
        return False
    online, modified = row["online_ms"], row["modified_ms"]
    if not all(type(t) is int and t > 0 for t in (online, modified)):
        return False
    published = datetime.fromtimestamp(online / 1000, timezone.utc)
    visible = datetime.fromtimestamp(max(online, modified) / 1000, timezone.utc)
    text = (row["title"] + " " + row["abstract"]).casefold()
    return (start_year <= published.year <= end_year and (cutoff is None or visible <= cutoff)
            and all(w in text for w in words))


def search_papers_by_openreview(query, start_year, end_year, max_results=10, venues=None, *, cutoff=None):
    """Use ranked candidates, not a full conference download per keyword query."""
    allowed = set(OPENREVIEW_DEFAULT_VENUES if venues is None else venues)
    words = query.casefold().split()
    v2, v1 = _openreview_clients()
    papers = {}
    failures = 0
    for client in (v2, v1):
        try:
            notes = client.search_notes(term=query, source="forum", limit=100)
        except Exception:
            failures += 1
            continue
        for note in notes:
            row = _or_note_to_paper(note, allowed)
            if not _eligible(row, words, start_year, end_year, cutoff) or row["url"] in papers:
                continue
            # An authenticated index hit is not proof that the current note or its
            # fields are public. Only return text verified on the canonical note.
            try:
                original = client.get_note(note.id)
            except Exception:
                failures += 1
                continue
            verified = _or_note_to_paper(original, allowed)
            if original.id == note.id and _eligible(verified, words, start_year, end_year, cutoff):
                papers[verified["url"]] = verified
                if len(papers) >= max_results:
                    return list(papers.values()), "partial" if failures else "ok"
    status = ("partial" if papers else "unavailable") if failures else "ok"
    return list(papers.values()), status
