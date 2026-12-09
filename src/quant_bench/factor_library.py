"""Versioned reference libraries and serialized batch publication on a POSIX filesystem."""
import ast
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile

from .contracts import CandidateError, DEFAULT_FACTOR_MIN_VALID_DAYS, FactorLibraryRules, LEGACY_LIBRARY_FACTOR_VERSIONS, Task
from .data.session import Session
from .evaluation.factor.expressions import syntax_tree
from .evaluation.factor.library import (FactorStage, HIGH_SIMILARITY, MIN_GAIN,
                                         MIN_RANK_IC, RELATIVE_GAIN, nearest)
from .report import Report, encoded, fingerprint


CHECKOUT_LIBRARY = Path(__file__).resolve().parents[2] / "factor-library"
USER_LIBRARY = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share") / "quant-bench/factor-library"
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


def quality(metrics, *, min_valid_days=DEFAULT_FACTOR_MIN_VALID_DAYS):
    return (metrics["eligibility"] == "eligible" and metrics["valid_days"] >= min_valid_days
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
        root = root or os.getenv("QUANT_BENCH_FACTOR_LIBRARY")
        if not root:
            checkout = (CHECKOUT_LIBRARY / "alpha158.json").is_file() and not (USER_LIBRARY / "catalog.json").exists()
            root = CHECKOUT_LIBRARY if checkout else USER_LIBRARY
        self.root = Path(root).resolve()

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        with (self.root / ".lock").open("a+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def _catalog(self):
        path = self.root / "catalog.json"
        return read(path) if path.exists() else {"heads": {}, "published": {}}

    def _write_snapshot(self, catalog, namespace, manifest, factors):
        # Run IDs belong to the batch evidence. They must not change a library's identity.
        rows = [{k: f[k] for k in ("id", "name", "source")} for f in factors]
        snapshot = {"schema_version": 1, "namespace": namespace, **manifest,
                    "factors": sorted(rows, key=lambda f: f["id"])}
        return self._store_snapshot(catalog, namespace, snapshot)

    def _store_snapshot(self, catalog, namespace, snapshot):
        version = fingerprint(snapshot)
        scope = namespace.rsplit("-", 1)[0]
        stamp = snapshot["selected_through"] or "seed"
        relative = f"{scope}/{stamp}_{version}.json"
        path = self.root / relative
        if path.exists():
            if read(path) != snapshot:
                raise ValueError(f"immutable library snapshot changed: {relative}")
        else:
            save(path, snapshot)
        catalog.setdefault("snapshots", {}).setdefault(namespace, {})[version] = relative
        return version

    def _migrate(self, catalog):
        changed = False
        for namespace, head in catalog["heads"].items():
            index = catalog.setdefault("snapshots", {}).setdefault(namespace, {})
            version = head
            while version and version not in index:
                manifest = read(self.root / "versions" / (version + ".json"))
                if fingerprint(manifest) != version:
                    raise ValueError(f"invalid legacy library manifest: {version}")
                factors = [read(self.root / "factors" / (key + ".json")) for key in manifest.pop("members")]
                new = self._write_snapshot(catalog, namespace, manifest, factors)
                index[version] = index[new]
                version = manifest["parent"]
                changed = True
        if changed:
            save(self.root / "catalog.json", catalog)

    def migrate(self):
        with self.locked():
            catalog = self._catalog()
            self._migrate(catalog)
            return catalog.get("snapshots", {})

    def snapshot(self, version):
        if not re.fullmatch("[0-9a-f]{64}", version):
            raise ValueError("invalid library version")
        for index in self._catalog().get("snapshots", {}).values():
            if version in index:
                path = self.root / index[version]
                snapshot = read(path)
                if fingerprint(snapshot) != path.stem.rsplit("_", 1)[1]:
                    raise ValueError(f"immutable library snapshot changed: {path.name}")
                return {**snapshot, "members": [f.get("id", f["name"]) for f in snapshot["factors"]]}
        return read(self.root / "versions" / (version + ".json"))

    def members(self, version):
        snapshot = self.snapshot(version)
        if "factors" in snapshot:
            return [{**row, "id": key} for key, row in zip(snapshot["members"], snapshot["factors"], strict=True)]
        return [read(self.root / "factors" / (key + ".json")) for key in snapshot["members"]]

    def start_run(self, task, runs_dir, progress, batch, version):
        if batch:
            batch_name(batch)

        def name_in_use(name):
            batches = self.root / "batches"
            if batch:
                return (batches / batch / "runs" / name).exists()
            return (batches / name).exists()

        with self.locked():
            report = Report(runs_dir, task, progress, name_in_use=name_in_use)
            return report, self._join_locked(task, report, batch, version)

    def join(self, task, report, batch, requested=None):
        with self.locked():
            return self._join_locked(task, report, batch, requested)

    def _join_locked(self, task, report, batch, requested):
        batch = batch_name(batch or report.path.name)
        directory = self.root / "batches" / batch
        namespace = task.factor_library_scope + "-" + task.research_price
        contract = task.model_dump(mode="json", include={"train", "validation", "admission", "test", "horizon",
                                                          "signal_time", "adjustment", "universe", "factor_library_rules"})
        if task.dynamic_universe:
            contract["market"] = task.market
            contract["universe"] = "+".join(sorted(task.universe.split("+")))
        else:
            contract["universe"] = sorted(contract["universe"])
        contract.update(namespace=namespace, evaluator=task.evaluator_version, policy=POLICY)
        catalog = self._catalog()
        self._migrate(catalog)
        if batch in catalog["published"]:
            raise ValueError("factor batch has already been published")
        meta = directory / "batch.json"
        version = task.reference_library.digest
        index = catalog.get("snapshots", {}).get(namespace, {})
        if requested and requested != version and (version not in index or index.get(requested) != index[version]):
            raise ValueError("requested version does not match the task snapshot")
        if meta.exists():
            conf = read(meta)
            conf["contract"].setdefault("factor_library_rules", FactorLibraryRules().model_dump())
            if conf["contract"] != contract or version not in index or index.get(conf["version"]) != index[version]:
                raise ValueError("factor batch contract or library version mismatch")
            version = conf["version"]
        else:
            # Archive this exact input even if it lives outside the writable publication store.
            self._store_snapshot(catalog, namespace, task.reference_library.document)
            catalog["heads"].setdefault(namespace, version)
            save(self.root / "catalog.json", catalog)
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
                path = Path(read(slot / "run.json")["path"]) / "submission/factor.json"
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
            self._migrate(catalog)
            if batch in catalog["published"]:
                return read(receipt_path)
            if not (directory / "batch.json").exists():
                raise ValueError("unknown factor batch")
            conf = read(directory / "batch.json")
            namespace = conf["contract"]["namespace"]
            base = conf["version"]
            if conf["contract"]["policy"] != POLICY:
                raise ValueError("factor batch uses a different admission policy")
            index = catalog["snapshots"][namespace]
            if index[catalog["heads"][namespace]] != index[base]:
                raise ValueError("reference library advanced; batch retained on its original version")
            sources = self._submissions(directory)
            # Older batches predate task-file paths. Their archived base is authoritative as well.
            task = Task.model_validate({**conf["task"], "factor_library_path": self.root / index[base]})
            pinned_rules = conf["contract"].get("factor_library_rules")
            rules = FactorLibraryRules.model_validate(pinned_rules) if pinned_rules is not None else FactorLibraryRules()
            if task.factor_library_rules != rules:
                raise ValueError("factor batch contract and task disagree on factor_library_rules")
            members = {m["id"]: m for m in self.members(base)}
            originals = set(members)
            # Publication recomputes evidence using the scoring contract pinned at batch creation.
            evaluator = conf["contract"]["evaluator"]
            if evaluator != task.evaluator_version and evaluator not in LEGACY_LIBRARY_FACTOR_VERSIONS:
                raise ValueError(f"unsupported batch evaluator: {evaluator}")
            evidence = self._select(task, sources, members, skill, evaluator=evaluator)
            added, removed = members.keys() - originals, originals - members.keys()
            version = base
            if added or removed:
                manifest = {"parent": base, "selected_through": str(task.admission[1]), "policy": POLICY,
                            "added": sorted(added), "removed": sorted(removed)}
                if pinned_rules is not None:
                    manifest["factor_library_rules"] = pinned_rules
                version = self._write_snapshot(catalog, namespace, manifest, members.values())
            receipt = {"batch": batch, "base": base, "version": version, "policy": POLICY,
                       "snapshot_path": catalog["snapshots"][namespace][version],
                       "factor_library_rules": rules.model_dump(), "decisions": evidence}
            save(receipt_path, receipt)
            catalog["heads"][namespace] = version
            catalog["published"][batch] = version
            save(self.root / "catalog.json", catalog)
            return receipt

    @staticmethod
    def _select(task, sources, members, skill, *, evaluator=None):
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
        session = Session(task, skill, lambda *args, **kwargs: None,
                          snapshot_store=skill.store if task.dynamic_universe and hasattr(skill, "store") else None)
        val = FactorStage(task, session, "validation", evaluator=evaluator)
        adm = FactorStage(task, session, "admission", evaluator=evaluator)
        ordered = []
        for key, (factor, runs) in groups.items():
            item = {"id": key, "source": factor["source"], "source_run": runs[0]}
            evidence[runs[0]] = item
            try:
                for name, stage in (("validation", val), ("admission", adm)):
                    values = stage.values(factor["source"])
                    item[name] = stage.score(values, members.values(), evaluator=evaluator)
            except CandidateError as exc:
                item.update(status="rejected", reason=str(exc))
                continue
            if not all(quality(item[stage], min_valid_days=task.factor_library_rules.min_valid_days)
                       for stage in ("validation", "admission")):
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


class FactorReference:
    def __init__(self, version, members):
        self.version, self.members = version, members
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


class LibraryRun(FactorReference):
    def __init__(self, store, batch, version, members, slot, lease):
        super().__init__(version, members)
        self.store, self.batch, self.slot, self.lease = store, batch, slot, lease

    def freeze(self, source):
        save(self.slot / "frozen.json", {"source": source})

    def close(self):
        self.lease.close()
