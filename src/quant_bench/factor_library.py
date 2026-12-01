"""Versioned reference libraries and serialized batch publication on a POSIX filesystem."""
import ast
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile

from .contracts import CandidateError, LEGACY_LIBRARY_FACTOR_VERSIONS, Task
from .data.session import Session
from .evaluation.factor import syntax_tree
from .evaluation.library_metrics import (FactorStage, HIGH_SIMILARITY, MIN_DAYS, MIN_GAIN,
                                         MIN_RANK_IC, RELATIVE_GAIN, nearest)
from .report import encoded, fingerprint


DEFAULT_ROOT = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share") / "quant-bench/factor-library"
POLICY = "rank-library-1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    """Durably replace a file in its own directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write((encoded(value) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def definition(source, *, name=None, run=None):
    key = fingerprint(ast.dump(syntax_tree(source), include_attributes=False))
    return {"id": key, "expression_hash": key, "name": name or "factor-" + key[:12],
            "source": source, "source_run": run}


def batch_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError("invalid factor batch name")
    return value


def quality(metrics):
    return (metrics["eligibility"] == "eligible" and metrics["valid_days"] >= MIN_DAYS
            and metrics["rank_ic"] is not None and metrics["rank_ic"] >= MIN_RANK_IC)


def admission_decision(rows):
    if any(row["correlation"] is None for row in rows):
        return "rejected", "insufficient_overlap", []
    replace = []
    for row in rows:
        rho = row["correlation"]
        if abs(rho) < HIGH_SIMILARITY:
            continue
        old, new = row["reference_rank_ic"], row["candidate_rank_ic"]
        if old is None or new is None:
            return "rejected", "insufficient_paired_labels", []
        aligned = old if rho >= 0 else -old
        if new + 1e-12 < aligned + max(MIN_GAIN, abs(aligned) * RELATIVE_GAIN):
            return "rejected", "insufficient_improvement", []
        replace.append(row["id"])
    return ("upgraded", "improved_related_factors", replace) if replace else ("added", "novel", [])


class FactorLibrary:
    def __init__(self, root=None):
        self.root = Path(root or os.getenv("QUANT_BENCH_FACTOR_LIBRARY") or DEFAULT_ROOT).resolve()

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        with (self.root / ".lock").open("a+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def _catalog(self):
        path = self.root / "catalog.json"
        return read(path) if path.exists() else {"heads": {}, "published": {}}

    def _snapshot(self, parent, ids, cutoff, added, removed):
        manifest = {"parent": parent, "members": sorted(ids), "selected_through": cutoff,
                    "policy": POLICY, "added": sorted(added), "removed": sorted(removed)}
        version = fingerprint(manifest)
        path = self.root / "versions" / (version + ".json")
        if not path.exists():
            save(path, manifest)
        return version

    def _store_factor(self, factor):
        path = self.root / "factors" / (factor["id"] + ".json")
        if not path.exists():
            save(path, factor)

    def _seed(self):
        ids = []
        for seed in read(Path(__file__).with_name("factor_seeds.json")):
            factor = definition(seed["source"], name=seed["name"])
            self._store_factor(factor)
            ids.append(factor["id"])
        return self._snapshot(None, ids, None, ids, [])

    def snapshot(self, version):
        if not re.fullmatch("[0-9a-f]{64}", version):
            raise ValueError("invalid library version")
        return read(self.root / "versions" / (version + ".json"))

    def members(self, version):
        return [read(self.root / "factors" / (key + ".json")) for key in self.snapshot(version)["members"]]

    def join(self, task, report, batch, requested=None):
        batch = batch_name(batch or report.path.name)
        directory = self.root / "batches" / batch
        namespace = task.factor_library_scope + "-" + task.research_price
        contract = task.model_dump(mode="json", include={"train", "validation", "admission", "test", "horizon",
                                                          "signal_time", "adjustment", "universe"})
        contract["universe"] = sorted(contract["universe"])
        contract.update(namespace=namespace, evaluator=task.evaluator_version, policy=POLICY)
        with self.locked():
            catalog = self._catalog()
            if batch in catalog["published"]:
                raise ValueError("factor batch has already been published")
            meta = directory / "batch.json"
            if meta.exists():
                conf = read(meta)
                if conf["contract"] != contract or requested and requested != conf["version"]:
                    raise ValueError("factor batch contract or library version mismatch")
                version = conf["version"]
            else:
                if namespace not in catalog["heads"]:
                    catalog["heads"][namespace] = self._seed()
                    save(self.root / "catalog.json", catalog)
                version = catalog["heads"][namespace]
                while version:
                    snap = self.snapshot(version)
                    allowed = snap["selected_through"] is None or snap["selected_through"] <= str(task.train[1])
                    if allowed and (not requested or version == requested):
                        break
                    version = snap["parent"]
                if not version:
                    raise ValueError("reference version unavailable for this scope or training cutoff")
                save(meta, {"version": version, "contract": contract, "task": task.model_dump(mode="json")})
            members = self.members(version)
            slot = directory / "runs" / report.path.name
            slot.mkdir(parents=True, exist_ok=False)
            lease = (slot / "lease").open("a+b")
            try:
                fcntl.flock(lease, fcntl.LOCK_EX)
                save(slot / "run.json", {"path": str(report.path.resolve())})
            except BaseException:
                lease.close()
                raise
        return LibraryRun(self, batch, version, members, slot, lease)

    def _submissions(self, directory):
        submissions = {}
        for slot in sorted((directory / "runs").iterdir()):
            with (slot / "lease").open("a+b") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(f"factor run is still active: {slot.name}") from exc
            path = slot / "frozen.json"
            if not path.exists() and (slot / "run.json").exists():
                # Recover a kill between the canonical freeze and its batch copy.
                path = Path(read(slot / "run.json")["path"]) / "submissions/final.json"
            submissions[slot.name] = read(path)["source"] if path.exists() else None
        return submissions

    def publish(self, batch, skill):
        batch = batch_name(batch)
        directory = self.root / "batches" / batch
        # One writer computes and commits from one common validation/admission panel.
        # The catalog replacement commits both HEAD and the publication receipt.
        with self.locked():
            catalog = self._catalog()
            receipt_path = directory / "publication.json"
            if batch in catalog["published"]:
                return read(receipt_path)
            if not (directory / "batch.json").exists():
                raise ValueError("unknown factor batch")
            conf = read(directory / "batch.json")
            namespace = conf["contract"]["namespace"]
            base = conf["version"]
            if conf["contract"]["policy"] != POLICY:
                raise ValueError("factor batch uses a different admission policy")
            if catalog["heads"][namespace] != base:
                raise ValueError("reference library advanced; batch retained on its original version")
            sources = self._submissions(directory)
            task = Task.model_validate(conf["task"])
            members = {m["id"]: m for m in self.members(base)}
            originals = set(members)
            # Publication recomputes evidence using the scoring contract pinned at batch creation.
            evaluator = conf["contract"]["evaluator"]
            if evaluator != task.evaluator_version and evaluator not in LEGACY_LIBRARY_FACTOR_VERSIONS:
                raise ValueError(f"unsupported batch evaluator: {evaluator}")
            evidence = self._select(task, sources, members, skill, legacy_ir=evaluator in LEGACY_LIBRARY_FACTOR_VERSIONS)
            added, removed = members.keys() - originals, originals - members.keys()
            version = base
            if added or removed:
                for key in sorted(added):
                    self._store_factor(members[key])
                version = self._snapshot(base, members, str(task.admission[1]), added, removed)
            receipt = {"batch": batch, "base": base, "version": version, "policy": POLICY, "decisions": evidence}
            save(receipt_path, receipt)
            catalog["heads"][namespace] = version
            catalog["published"][batch] = version
            save(self.root / "catalog.json", catalog)
            return receipt

    @staticmethod
    def _select(task, sources, members, skill, *, legacy_ir=False):
        evidence = {}
        groups = {}
        for run, source in sorted(sources.items()):
            if source is None:
                evidence[run] = {"status": "skipped", "reason": "no_frozen_factor"}
                continue
            try:
                factor = definition(source, run=run)
            except CandidateError as exc:
                evidence[run] = {"status": "rejected", "reason": str(exc)}
                continue
            group = groups.setdefault(factor["id"], (factor, []))
            group[1].append(run)
        if not groups:
            return evidence
        session = Session(task, skill, lambda *args, **kwargs: None)
        val = FactorStage(task, session, "validation")
        adm = FactorStage(task, session, "admission")
        ordered = []
        for key, (factor, runs) in groups.items():
            item = {"id": key, "source": factor["source"], "source_run": runs[0]}
            evidence[runs[0]] = item
            try:
                for name, stage in (("validation", val), ("admission", adm)):
                    values = stage.values(factor["source"])
                    item[name] = stage.score(values, members.values(), legacy_ir=legacy_ir)
            except CandidateError as exc:
                item.update(status="rejected", reason=str(exc))
                continue
            if not all(quality(item[stage]) for stage in ("validation", "admission")):
                item.update(status="rejected", reason="quality_gate")
                continue
            ordered.append((-item["admission"]["rank_ic"], key))
        for _, key in sorted(ordered):
            factor, runs = groups[key]
            item = evidence[runs[0]]
            if key in members:
                item.update(status="rejected", reason="existing_expression")
                continue
            values = adm.values(factor["source"])
            rows = adm.comparisons(values, members.values(), measure_gain=True)
            status, reason, removed = admission_decision(rows)
            item.update(status=status, reason=reason, replaced=removed, comparisons=rows,
                        publication_similarity=nearest(rows))
            if status in {"added", "upgraded"}:
                for old in removed:
                    del members[old]
                members[key] = factor
                adm.references[key] = values
        for _, runs in groups.values():
            for duplicate in runs[1:]:
                evidence[duplicate] = dict(evidence[runs[0]], status="duplicate", reason="same_expression",
                                           representative_run=runs[0])
        return evidence


class LibraryRun:
    def __init__(self, store, batch, version, members, slot, lease):
        self.store, self.batch, self.version = store, batch, version
        self.members, self.slot, self.lease = members, slot, lease
        self.stages = {}

    def listing(self, offset=0, limit=20):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise CandidateError("invalid reference pagination")
        page = [{k: m[k] for k in ("id", "name", "source")} for m in self.members[offset:offset + limit]]
        return {"version": self.version, "total": len(self.members), "factors": page}

    def score(self, task, session, source, stage):
        if stage not in self.stages:
            self.stages[stage] = FactorStage(task, session, stage)
        evaluation = self.stages[stage]
        return evaluation.score(evaluation.values(source), self.members)

    def freeze(self, source):
        save(self.slot / "frozen.json", {"source": source})

    def close(self):
        self.lease.close()
