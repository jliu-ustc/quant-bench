"""MinerU precision API. Never persist access tokens or signed URLs."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from time import sleep
from zipfile import BadZipFile, ZipFile

import requests

from quant_bench.data.papers.arxiv import RETRIES, retry_delay, write_file

BASE = "https://mineru.net/api/v4/"
BATCH_SIZE = 50
MAX_IN_FLIGHT_FILES = 200
POLL_SECONDS = 30
UPLOAD_WORKERS = 8


class AuthorizationError(Exception):
    pass


class MinerError(Exception):
    """Only sanitized diagnostics may reach logs or progress.sqlite."""


def _request(method, url, **kwargs):
    if not url.startswith("https://"):
        raise MinerError("expected HTTPS")
    for attempt in range(RETRIES + 1):
        response = None
        try:
            if hasattr(kwargs.get("data"), "seek"):
                kwargs["data"].seek(0)
            response = requests.request(method, url, timeout=(15, 120), allow_redirects=False, **kwargs)
            if response.status_code in (401, 403) and url.startswith(BASE):
                raise AuthorizationError("MinerU authorization failed")
            if 200 <= response.status_code < 300:
                return response
            if response.status_code not in (408, 429) and response.status_code < 500:
                raise MinerError(f"HTTP {response.status_code}")
        except requests.RequestException:
            pass
        if attempt < RETRIES:
            sleep(retry_delay(response, attempt))
    raise MinerError(f"{method} failed after retries")


def _api(key, endpoint, payload=None):
    response = _request(
        "GET" if payload is None else "POST",
        BASE + endpoint,
        headers={"Authorization": "Bearer " + key},
        json=payload,
    )
    try:
        body = response.json()
    except ValueError:
        raise MinerError("invalid response") from None
    code = body.get("code")
    if code in ("A0202", "A0211", 401, 403):
        raise AuthorizationError("MinerU token invalid or expired")
    if code != 0:
        raise MinerError(f"MinerU error {str(code)[:10]}")
    return body["data"]


def reserve(key, files):
    data = _api(
        key,
        "file-urls/batch",
        {
            "model_version": "vlm",
            "enable_formula": True,
            "enable_table": True,
            "language": "en",
            "files": [{"name": p.name, "data_id": p.stem} for p in files],
        },
    )
    if len(data["file_urls"]) != len(files):
        raise MinerError("upload URL count mismatch")
    return data["batch_id"], data["file_urls"]


def upload(files, urls):
    def send(path, url):
        try:
            with path.open("rb") as body:
                _request("PUT", url, data=body)
        except MinerError:
            # An interrupted PUT may already be accepted. Poll the existing batch first.
            return path.name

    with ThreadPoolExecutor(UPLOAD_WORKERS) as pool:
        return [name for name in pool.map(send, files, urls) if name]


def poll(key, batch):
    results = _api(key, "extract-results/batch/" + batch)["extract_result"]
    return {r.get("data_id") or r["file_name"].removesuffix(".pdf"): r for r in results}


def save_markdown(url, path):
    content = _request("GET", url).content
    try:
        with ZipFile(BytesIO(content)) as z:
            name = next(n for n in z.namelist() if n.split("/")[-1] == "full.md")
            text = z.read(name).decode("utf-8-sig").strip()
    except (StopIteration, BadZipFile, UnicodeDecodeError, KeyError):
        raise MinerError("missing or invalid full.md") from None
    if len(text) < 200 or "\x00" in text:
        raise MinerError("empty or garbled full.md")
    write_file(path, (text + "\n").encode())
