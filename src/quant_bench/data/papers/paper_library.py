"""Resumable arXiv collection. The coordinator owns all progress database writes."""

import fcntl
import gzip
import json
import logging
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path

import yaml

from quant_bench.data.market.akshare import data_proxy_env
from quant_bench.data.papers import mineru
from quant_bench.data.papers.arxiv import RETRIES, Archive, file_path, inventory, metadata, write_file

LOG = logging.getLogger("papers")
DOWNLOAD_WORKERS = 4


def prepare(db, root):
    rows = inventory(root / "inventory.csv")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS papers(
            id TEXT PRIMARY KEY, year INTEGER, category TEXT, pilot INTEGER,
            state TEXT DEFAULT 'pending', reason TEXT DEFAULT '', batch TEXT,
            attempts INTEGER DEFAULT 0, updated REAL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS stage ON papers(pilot, state);
        CREATE TABLE IF NOT EXISTS run(started REAL, finished REAL);
    """)
    if db.execute("SELECT count(*) FROM papers").fetchone()[0]:
        if db.execute("SELECT id, year, category, pilot FROM papers ORDER BY rowid").fetchall() != rows:
            raise ValueError("inventory changed; use a fresh research directory")
        return
    with db:
        db.executemany("INSERT INTO papers(id,year,category,pilot) VALUES(?,?,?,?)", rows)
        db.execute("INSERT INTO run VALUES(?,NULL)", (time.time(),))


def stats(db):
    counts = dict(db.execute("SELECT state,count(*) FROM papers GROUP BY state"))
    started, finished = db.execute("SELECT started,finished FROM run").fetchone()
    end = finished or time.time()
    seconds = max(1, end - started)
    done = counts.get("html", 0) + counts.get("mineru", 0)
    pending = sum(counts.get(k, 0) for k in ("pending", "pdf", "remote"))
    window = min(600, seconds)
    recent = db.execute(
        "SELECT count(*) FROM papers WHERE state IN ('html','mineru') AND updated>=?", (end - window,)
    ).fetchone()[0]
    rate = recent * 3600 / window
    pilot = db.execute("SELECT count(*) FROM papers WHERE pilot AND state IN ('html','mineru')").fetchone()[0]
    return dict(
        total=sum(counts.values()),
        pilot_done=pilot,
        html=counts.get("html", 0),
        mineru=counts.get("mineru", 0),
        pending=counts.get("pending", 0),
        waiting_pdf=counts.get("pdf", 0),
        remote=counts.get("remote", 0),
        failed=counts.get("failed", 0),
        elapsed_seconds=round(seconds),
        papers_per_hour=round(done * 3600 / seconds, 1),
        recent_papers_per_hour=round(rate, 1),
        eta_hours=round(pending / rate, 2) if rate else (None if pending else 0),
    )


def report(db, root):
    data = stats(db)
    years = {}
    for year, state, n in db.execute(
        "SELECT year,state,count(*) FROM papers GROUP BY year,state ORDER BY year"
    ):
        years.setdefault(year, {})[state] = n
    for row in years.values():
        row["total"] = sum(row.values())
        row["coverage"] = round((row.get("html", 0) + row.get("mineru", 0)) / row["total"], 6)
    data["years"] = years
    data["failures"] = dict(db.execute("SELECT id,reason FROM papers WHERE state='failed'"))
    data["failure_counts"] = dict(Counter(data["failures"].values()))
    data["fallbacks"] = dict(
        db.execute("SELECT reason,count(*) FROM papers WHERE state='mineru' GROUP BY reason")
    )
    data["bytes"] = {
        name: sum(p.stat().st_size for p in (root / name).glob("*/*") if p.is_file())
        for name in ("raw", "markdown")
    }
    write_file(root / "report.json", json.dumps(data, indent=2, ensure_ascii=False).encode())
    return data


def _save(db, key, state, reason, batch=None):
    db.execute(
        "UPDATE papers SET state=?,reason=?,batch=?,updated=? WHERE id=?",
        (state, reason, batch, time.time(), key),
    )
    LOG.info("%s %s %s", key, state, reason)


def _requeue(db, key, attempts, reason):
    _save(db, key, "pdf" if attempts <= RETRIES else "failed", reason)


def check_batch(db, root, token, batch):
    results = mineru.poll(token, batch)
    rows = db.execute(
        "SELECT id,year,attempts,updated,reason FROM papers WHERE batch=? AND state='remote'", (batch,)
    ).fetchall()
    for key, year, attempts, updated, reason in rows:
        path = file_path(root, key, year, ".md")
        result = results.get(path.stem, {})
        state = result.get("state")
        with db:
            if state == "done":
                try:
                    mineru.save_markdown(result["full_zip_url"], path)
                except mineru.MinerError as exc:
                    if str(exc).startswith(("GET failed", "HTTP 5")):
                        raise
                    _requeue(db, key, attempts, str(exc))
                else:
                    _save(db, key, "mineru", reason, batch)
            elif state == "failed":
                _requeue(
                    db,
                    key,
                    attempts,
                    "MinerU failed: " + str(result.get("err_msg", "")).split("http")[0][:120],
                )
            # A partial status response is not evidence that an upload failed.
            elif state == "waiting-file" and time.time() - updated > 900:
                _requeue(db, key, attempts, "upload not acknowledged")


def start_batch(db, root, token, rows):
    files = [file_path(root, key, year, ".pdf") for key, year in rows]
    batch, urls = mineru.reserve(token, files)
    # Save the batch before uploading. A restart polls outstanding tasks first.
    with db:
        db.executemany(
            """UPDATE papers SET state='remote',batch=?,attempts=attempts+1,
                       updated=? WHERE id=?""",
            [(batch, time.time(), k) for k, _ in rows],
        )
    uncertain = mineru.upload(files, urls)
    LOG.info("MinerU batch %s: %d files, %d pending confirmation", batch, len(files), len(uncertain))


def collect(db, root, pilot, token, arc=None):
    arc = arc or Archive(root)
    pending = iter(
        db.execute(
            "SELECT id,year FROM papers WHERE pilot=? AND state='pending' ORDER BY rowid", (pilot,)
        ).fetchall()
    )
    if not db.execute(
        "SELECT 1 FROM papers WHERE pilot=? AND state IN ('pending','pdf','remote') LIMIT 1", (pilot,)
    ).fetchone():
        return
    active, next_poll, last_log = {}, 0, 0
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        while True:
            while len(active) < DOWNLOAD_WORKERS:
                row = next(pending, None)
                if not row:
                    break
                active[pool.submit(arc.fetch, *row)] = row[0]
            if active:
                completed, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for job in completed:
                    key = active.pop(job)
                    try:
                        state, reason = job.result()
                    except (OSError, ValueError, EOFError) as exc:
                        state, reason = "failed", str(exc)[:140]
                    with db:
                        _save(db, key, state, reason)
            now = time.monotonic()
            if now >= last_log:
                LOG.info("progress %s", json.dumps(stats(db)))
                last_log = now + 60
            if now < next_poll and active:
                continue
            if now >= next_poll:
                batches = db.execute("SELECT DISTINCT batch FROM papers WHERE state='remote'").fetchall()
                for (batch,) in batches:
                    check_batch(db, root, token, batch)
                next_poll = time.monotonic() + mineru.POLL_SECONDS
            # Keep polling unfinished batches, but only their outstanding files occupy slots.
            in_flight = db.execute("SELECT count(*) FROM papers WHERE state='remote'").fetchone()[0]
            while in_flight < mineru.MAX_IN_FLIGHT_FILES:
                limit = min(mineru.BATCH_SIZE, mineru.MAX_IN_FLIGHT_FILES - in_flight)
                rows = db.execute(
                    "SELECT id,year FROM papers WHERE pilot=? AND state='pdf' ORDER BY rowid LIMIT ?",
                    (pilot, limit),
                ).fetchall()
                if not rows or (active and len(rows) < (min(5, limit) if pilot else limit)):
                    break
                if not token:
                    raise mineru.AuthorizationError("set MINERU_API_KEY to process cached PDFs")
                start_batch(db, root, token, rows)
                in_flight += len(rows)
            if not active:
                # A completed worker may have freed the last slot with more IDs in the iterator.
                row = next(pending, None)
                if row:
                    active[pool.submit(arc.fetch, *row)] = row[0]
                elif not db.execute(
                    "SELECT 1 FROM papers WHERE pilot=? AND state IN ('remote','pdf') LIMIT 1", (pilot,)
                ).fetchone():
                    return
                else:
                    time.sleep(max(0, next_poll - time.monotonic()))


def verify_pilot(db, root):
    summary = Counter()
    for key, year, state in db.execute("SELECT id,year,state FROM papers WHERE pilot"):
        summary[state] += 1
        if state not in {"html", "mineru"}:
            continue
        raw = file_path(root, key, year, ".abs.html.gz")
        metadata(gzip.decompress(raw.read_bytes()), key)
        text = file_path(root, key, year, ".md").read_text(encoding="utf-8")
        if len(text.strip()) < 200 or "\x00" in text:
            raise RuntimeError(f"invalid pilot text: {key}")
    LOG.info("pilot results %s", dict(summary))


def next_release(root):
    folder = root.parent / "papers"
    folder.mkdir(parents=True, exist_ok=True)
    minor = 0
    while (folder / f"v2.{minor}.sqlite").exists():
        minor += 1
    return folder / f"v2.{minor}.sqlite"


def freeze(db, root, base):
    from datetime import datetime, timedelta

    from quant_bench.data.snapshot.corpus import RESEARCH_SOURCES, CorpusWriter, LocalResearchStore

    target = next_release(root)
    stage = root / "candidate.sqlite"
    if base and stage.resolve() == base.resolve():
        raise ValueError("a work-in-progress candidate cannot be its own base")
    with CorpusWriter(stage, fresh=True) as writer:
        if base:
            writer.copy_sources(base, tuple(s for s in RESEARCH_SOURCES["papers"] if s != "arxiv"))
        before = dict(
            writer.conn.execute("SELECT source,count(*) FROM documents WHERE source!='arxiv' GROUP BY source")
        )
        examples = {}
        for key, year, parser in db.execute(
            "SELECT id,year,state FROM papers WHERE state IN ('html','mineru') ORDER BY id"
        ):
            info = metadata(gzip.decompress(file_path(root, key, year, ".abs.html.gz").read_bytes()), key)
            text = file_path(root, key, year, ".md").read_text(encoding="utf-8")
            kind = "html" if parser == "html" else "pdf"
            doc_id = writer.upsert_document(
                **info,
                fulltext=text,
                parser=parser,
                mime="text/html" if kind == "html" else "application/pdf",
                evidence=f"https://arxiv.org/{kind}/{key}v1",
            )
            examples.setdefault(parser, (key, info["available_at"], doc_id))
        counts = writer.finalize()
    expected = db.execute("SELECT count(*) FROM papers WHERE state IN ('html','mineru')").fetchone()[0]
    if not expected or counts != dict(before, arxiv=expected):
        raise RuntimeError("unexpected corpus counts")
    with closing(LocalResearchStore(stage)) as store:
        for key, at, doc_id in examples.values():
            visible = datetime.fromisoformat(at)
            before = visible - timedelta(seconds=1)
            if (
                store.search_source("arxiv", key, before)[0]
                or store.read_fulltext(doc_id, before)
                or not store.search_source("arxiv", key, visible)[0]
                or not store.read_fulltext(doc_id, visible)
            ):
                raise RuntimeError(f"publication boundary failed for {key}")
    LOG.info("candidate ready %s %s", stage, counts)
    return stage, target


def validate_release(root, stage):
    """Verify the finished SQLite file before making it the active corpus."""
    with closing(sqlite3.connect(stage.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        check, = db.execute("PRAGMA integrity_check").fetchone()
        if check != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError(f"invalid paper corpus at {stage}")
        if not db.execute("SELECT 1 FROM documents WHERE source='arxiv' LIMIT 1").fetchone():
            raise RuntimeError("paper corpus contains no arXiv articles")


def activate(config, base, target):
    """Edit only the papers scalar. Preserve unrelated comments, aliases and credentials."""
    import tempfile

    text = config.read_text()
    doc = yaml.compose(text, Loader=yaml.SafeLoader)
    keys = {key.value: value for key, value in doc.value}
    research = keys.get("research")
    if not isinstance(research, yaml.MappingNode):
        raise RuntimeError("set research.papers in the configuration before activating")
    papers = [v for k, v in research.value if k.value == "papers"]
    if len(papers) != 1 or not isinstance(papers[0], yaml.ScalarNode):
        raise RuntimeError("expected a single research.papers path")
    node = papers[0]
    start, end = node.start_mark.index, node.end_mark.index
    old = yaml.safe_load(text)["research"]["papers"]
    path = (config.parent / Path(old).expanduser()).resolve() if old else None
    if path != base or text[start:end].startswith("&") or start < research.start_mark.index:
        raise RuntimeError("research.papers changed while building; configuration left untouched")
    prefix = " " if start == end else ""
    updated = text[:start] + prefix + json.dumps(str(target), ensure_ascii=False) + text[end:]
    with tempfile.NamedTemporaryFile(mode="w", dir=config.parent, delete=False) as f:
        f.write(updated)
    os.replace(f.name, config)


def screen_metadata(path, root, keywords, categories, first=None, last=None):
    """Create an inventory from metadata without fetching or revising paper versions."""
    import csv
    from datetime import date, timezone
    from email.utils import parsedate_to_datetime
    from tempfile import NamedTemporaryFile
    from zipfile import ZipFile

    first = date.fromisoformat(first) if first else date.min
    last = date.fromisoformat(last) if last else date.max
    if last < first:
        raise ValueError("end precedes start")
    words = [word.casefold() for word in keywords]
    selected = set(categories)
    root.mkdir(parents=True, exist_ok=True)
    from contextlib import ExitStack
    with ExitStack() as read:
        if path.suffix.lower() == ".zip":
            archive = read.enter_context(ZipFile(path))
            members = [n for n in archive.namelist() if n.endswith((".json",".jsonl"))]
            if len(members) != 1:
                raise ValueError("metadata ZIP must contain one JSONL member")
            stream = read.enter_context(archive.open(members[0]))
        else:
            stream = read.enter_context(path.open("rb"))
        rows = []
        for line in stream:
            if not line.strip():
                continue
            paper = json.loads(line)
            tags = (paper.get("categories") or "").split()
            matches = [tag for tag in tags if tag in selected]
            if selected and not matches:
                continue
            text = (paper["title"] + " " + paper.get("abstract","")).casefold()
            if words and not any(word in text for word in words):
                continue
            stamp = next(v["created"] for v in paper["versions"] if v["version"] == "v1")
            day = parsedate_to_datetime(stamp).astimezone(timezone.utc).date()
            if first <= day <= last:
                rows.append((paper["id"],day.isoformat(),(matches or tags or ["other"])[0]))
    with NamedTemporaryFile("w",dir=root,encoding="utf-8-sig",newline="",delete=False) as out:
        writer = csv.writer(out)
        writer.writerow(["arXiv编号","初版提交日UTC","首个命中核心分类"])
        writer.writerows(sorted(rows,key=lambda row:(row[1],row[0])))
    Path(out.name).replace(root/"inventory.csv")
    return len(rows)


def run(args):
    if args.action == "screen":
        if args.metadata is None or args.root is None:
            raise ValueError("papers screen requires --metadata and --root")
        root = args.root / "arxiv"
        count = screen_metadata(args.metadata, root, args.keyword, args.category, args.start, args.end)
        print(json.dumps({"inventory":str(root/"inventory.csv"),"papers":count}))
        return
    config = (yaml.safe_load(args.config.read_text()) or {}) if args.config.is_file() else {}
    paths = config.get("research") or {}
    old = args.base or os.getenv("QUANT_BENCH_RESEARCH_CORPUS")
    if not old:
        value = paths.get("papers") if "research" in config else config.get("research_corpus")
        if value:
            old = args.config.parent / Path(value).expanduser()
    base = Path(old).expanduser().resolve() if old else None
    folder = base.parent if base else Path("research")
    if folder.name == "papers":
        folder = folder.parent
    root = (args.root or folder).resolve() / "arxiv"
    db_path = root / "progress.sqlite"
    if args.action == "status":
        if not db_path.exists():
            raise ValueError(f"no build at {root}")
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            print(json.dumps(stats(db), indent=2))
        return
    if base and not base.is_file():
        raise ValueError(f"paper source not found: {base}")
    if args.activate and "papers" not in paths:
        raise ValueError("set research.papers in the configuration before activating")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    LOG.addHandler(logging.FileHandler(root / "logs/build.log", encoding="utf-8"))
    LOG.handlers[-1].setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    proxy = data_proxy_env()
    previous = {k: os.getenv(k) for k in proxy}
    os.environ.update(proxy)
    token = os.environ.pop("MINERU_API_KEY", "")
    with (root / "build.lock").open("a") as guard, closing(sqlite3.connect(db_path, timeout=30)) as db:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("a paper build is already running") from None
        prepare(db, root)
        if db.execute("SELECT finished FROM run").fetchone()[0] and (
            args.action == "build"
            or not db.execute("SELECT 1 FROM papers WHERE state='failed' LIMIT 1").fetchone()
        ):
            print(json.dumps(stats(db), indent=2))
            return
        if args.action == "retry":
            with db:
                db.execute("UPDATE papers SET state='pending',attempts=0,batch=NULL WHERE state='failed'")
        with db:
            db.execute("UPDATE run SET finished=NULL")
        try:
            arc = Archive(root)
            LOG.info("resuming with %d download workers: %s", DOWNLOAD_WORKERS, json.dumps(stats(db)))
            collect(db, root, True, token, arc)
            verify_pilot(db, root)
            collect(db, root, False, token, arc)
        except (mineru.AuthorizationError, mineru.MinerError) as exc:
            raise RuntimeError(f"{exc}; progress saved, resume with papers build") from None
        finally:
            for k, old_value in previous.items():
                if old_value is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_value
            report(db, root)
        stage, target = freeze(db, root, base)
        if args.activate:
            validate_release(root, stage)
        os.replace(stage, target)
        if args.activate:
            activate(args.config, base, target)
        with db:
            db.execute("UPDATE run SET finished=?", (time.time(),))
        data = report(db, root)
        print(json.dumps({"output": str(target), "bytes": target.stat().st_size, **stats(db)}))
        LOG.info("published %s: %d documents failed", target, data["failed"])
