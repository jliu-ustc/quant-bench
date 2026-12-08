import importlib.metadata
import time
import hashlib
import tempfile
import threading
from pathlib import Path
from .diagnostics import diagnostic_text
from .contracts import CandidateError, DataConflict, DataUnavailable, MissingCapability, PREDICTION_PRIMARY_METRIC
from .data.policy import BARS, FIELDS
from .data.session import PartitionUnavailable, Session
from .data.research_material import Materials
from .evaluation import evaluate
from .evaluation.prediction import score_bundle
from .research.runtime import Research
from .trace import TOOLS, request_summary, safe_error, request_tag
from .report import Report, fingerprint
from .factor_library import FactorLibrary, FactorReference


class Run:
    def __init__(self, task, skill, directory, *, progress=None, factor_batch=None, library_dir=None, library_version=None, snapshot_store=None):
        if (factor_batch or library_version) and not (task.reference_library and task.admission):
            raise ValueError("factor batch/version requires factor_library_path and an admission period")
        self.task = task
        self.library_batch = None
        if task.reference_library and task.admission:
            store = FactorLibrary(library_dir)
            self.report, self.library_batch = store.start_run(task, directory, progress, factor_batch, library_version)
        else:
            self.report = Report(directory, task, progress)
        try:
            self._initialize(task, skill, snapshot_store=snapshot_store)
        except BaseException:
            if self.library_batch:
                self.library_batch.close()
            raise

    def _initialize(self, task, skill, *, snapshot_store=None):
        if task.feature_library:
            self.report.write("feature-library.json", task.feature_library.document)
        self.snapshot_store = snapshot_store
        self.data_mode = "snapshot" if snapshot_store is not None else "online"
        self.session = Session(task, skill, self.report.event, snapshot_store=snapshot_store)
        self.started = time.monotonic()
        if task.research_sources:
            if snapshot_store is not None:
                from .data.snapshot.corpus import LocalMaterials
                corpus = snapshot_store.research_store
                if corpus is None and snapshot_store.manifest.schema_version == 1:
                    raise DataUnavailable("snapshot is missing research/research_corpus.sqlite")
                self.materials = LocalMaterials(task, self.report.event, self.started + task.timeout_seconds, corpus)
            else:
                self.materials = Materials(task, self.report.event, self.started + task.timeout_seconds)
        else:
            self.materials = None
        self.research = Research(self) if task.kind == "prediction" else None
        self.lock = threading.Lock()
        self.result = None
        self.trials = []
        self.receipts = {}
        self.call_count = 0
        self.last_call = {}
        self.defer_grading = False
        self.final = None
        self.client_tokens = None
        self.conflict = None
        self.missing = None
        self.agent_error = None
        self.failure_stage = None
        self.pending_data = {}
        code_root = Path(__file__).parent
        hashes = {str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in code_root.rglob("*") if p.suffix in {".py",".ts",".mjs",".md"}}
        start_extra = {"data_mode": self.data_mode}
        if self.snapshot_store is not None:
            start_extra.update(snapshot_id=self.snapshot_store.snapshot_id, snapshot_sha256=self.snapshot_store.snapshot_sha256)
        self.report.event("start", evaluator=task.evaluator_version, adjustment=task.model_dump(mode="json")["adjustment"],
                          alphabench_commit="31bb94b", pyqlib=importlib.metadata.version("pyqlib"), code_sha256=fingerprint(hashes),
                          akshare=importlib.metadata.version("akshare"),
                          aktools=importlib.metadata.version("aktools"), **start_extra)

        self.library = self.library_batch
        if task.reference_library:
            reference = task.reference_library
            if self.library is None:
                self.library = FactorReference(reference.digest, reference.members)
            self.report.write("reference-library.json", reference.document)
            self.report.event("library_pinned", batch=self.library_batch.batch if self.library_batch else None,
                              version=self.library.version)

    def dispatch(self, name, args, request_id, *, client_tokens=None):
        with self.lock:
            return self._record_call(name, args, request_id, client_tokens)

    def _record_call(self, name, args, request_id, client_tokens):
        try:
            key = fingerprint([name, args])
            tag = request_tag(request_id)
        except (ValueError, RecursionError) as exc:
            self.report.event("transport_error", stage="decode", reason="invalid JSON argument value")
            raise CandidateError("invalid JSON argument value") from exc
        self.call_count += 1
        call = self.call_count
        previous = self.last_call.get(key)
        self.last_call[key] = call
        tool = name if name in TOOLS else "<unknown>"
        self.report.event("tool_call", call=call, tool=tool,
                          request_id=tag, query_hash=key, previous_same_query=previous,
                          request=request_summary(args))
        replay = request_id in self.receipts and self.receipts[request_id][0] == key
        try:
            if client_tokens is not None and (type(client_tokens) is not int or client_tokens < 0):
                raise CandidateError("quant-bench/total_tokens must be a non-negative integer")
            answer = self._dispatch(name, args, request_id, key)
            if name == "submit_final" and not replay and answer["status"] == "frozen":
                self.client_tokens = client_tokens
        except Exception as exc:
            if isinstance(exc, DataUnavailable):
                status = "data_unavailable"
            elif isinstance(exc, (ValueError, KeyError, TypeError)):
                status = "request_error"
            else:
                status = "internal_error"
            self.report.event("tool_result", call=call, status=status, replay=False,
                              error_type=type(exc).__name__, reason=safe_error(exc),
                              operator_fields={"tool": tool, "failure": exc, "frozen": self.final is not None})
            raise
        details = {"reason": safe_error(CandidateError(answer["error"]))} if "error" in answer else {}
        status = answer.get("status", "ok")
        failure = answer.get("error")
        if name == "run_python":
            details.update(exit_code=answer["exit_code"], truncated=answer["truncated"])
            if answer["exit_code"]:
                status = "execution_error"
                failure = answer["output"] or "[Python 进程未产生输出]"
        self.report.event("tool_result", call=call, status=status, replay=replay, **details,
                          operator_fields={"tool": tool, "failure": failure})
        return answer

    def _dispatch(self, name, args, request_id, key):
        if request_id in self.receipts:
            old, answer = self.receipts[request_id]
            if old != key:
                raise CandidateError("request id already used for different arguments")
            return answer
        if self.result is not None or self.final or self.conflict or self.missing:
            raise CandidateError("run closed")
        stage = "validation" if name == "trial" else "research"
        try:
            answer = self.action(name, args)
        except MissingCapability as exc:
            self.missing, self.failure_stage = str(exc), stage
            raise
        except DataConflict as exc:
            self.conflict, self.failure_stage = str(exc), stage
            raise
        except DataUnavailable as exc:
            # A failed optional document read must not determine the run outcome.
            if name in {"get_data", "run_python", "trial"}:
                dependency = ("partition", exc.period) if isinstance(exc, PartitionUnavailable) else ("tool", name)
                self.pending_data[dependency] = (self.call_count, name, stage, str(exc))
            raise
        if answer.get("status", "ok") == "ok":
            self.pending_data.pop(("tool", name), None)
        if name in {"get_data", "search_interfaces", "describe_interface", "aggregate_result", "compute_result"}:
            self.report.event("research", tool=name, request=request_summary(args),
                              query_hash=key, result_id=answer.get("result_id"), rows=answer.get("row_count"))
        if self.research and name in {"run_python", "trial"}:
            deadline = self.started + self.task.timeout_seconds
            answer["remaining_seconds"] = max(0, int(deadline - time.monotonic()))
            answer["remaining_python_calls"] = self.task.max_python_calls - self.research.python_calls
        self.receipts[request_id] = key, answer
        return answer

    def action(self, name, args):
        if name == "list_reference_factors" and self.library:
            return self.library.listing(**args)
        if name in {"search_research", "read_research"}:
            if not self.materials:
                raise CandidateError("research source disabled")
            self.report.notify("research_start", tool=name)
            if name == "search_research":
                return self.materials.search(**args)
            return self.materials.read(**args)
        if self.research and name in {"run_python", "trial", "submit_final"}:
            return self.prediction_action(name, args)
        if name == "search_interfaces":
            return {"interfaces": [BARS] if args["keyword"].lower() in (BARS + " A股 股票 行情 日线 stock daily").lower() else []}
        if name == "describe_interface":
            if args["interface"] != BARS:
                raise CandidateError("unknown interface")
            return {"interface": BARS, "fields": FIELDS, "adjustment": self.task.research_price,
                    "universe": self.task.universe, "period": list(map(str,self.task.train))}
        if name in {"get_data", "compute_result", "aggregate_result"}:
            self.report.notify("research_start", tool=name)
        if name == "get_data":
            return self.session.query(**args)
        if name == "compute_result":
            return self.session.compute(**args)
        if name == "aggregate_result":
            return self.session.aggregate(**args)
        if name not in {"trial","submit_final"}:
            raise CandidateError("unknown tool")
        if name == "trial" and len(self.trials) >= self.task.max_trials:
            raise CandidateError("trial budget exhausted; submit_final remains available")
        source = args.get("source")
        if name == "submit_final" and "candidate" in args:
            if source is not None:
                raise CandidateError("provide exactly one source or candidate")
            index = args["candidate"]
            if type(index) is not int or not 1 <= index <= len(self.trials):
                raise CandidateError("unknown candidate")
            source = self.trials[index-1]
        valid = isinstance(source, str) and 0 < len(source.strip()) <= 16384
        if name == "submit_final":
            if not valid:
                raise CandidateError("missing or oversized submission")
            self.report.write("submissions/final.json", {"source": source})
            if self.library_batch:
                self.library_batch.freeze(source)
            self.final = source
            self.report.event("frozen", sha256=fingerprint(source))
            return {"status": "frozen"}
        index = len(self.trials)+1
        try:
            if not valid:
                raise CandidateError("missing or oversized candidate")
            self.report.notify("validating", candidate=index)
            metrics = self.score(source, "validation")
            answer = {"status": "ok", "metrics": metrics}
        except CandidateError as exc:
            answer = {"status": "invalid_candidate", "error": str(exc)}
        self.trials.append(source if valid else None)
        self.report.write(f"submissions/{index}.json", {"source": source if valid else None})
        answer.update(candidate=index, remaining=self.task.max_trials-index)
        logged = dict(answer)
        if "error" in logged:
            logged["error"] = safe_error(CandidateError(logged["error"]))
        self.report.event("trial", **logged)
        return answer

    def prediction_action(self, name, args):
        self.research.remaining()
        if name == "run_python":
            return self.research.execute(**args)
        if name == "submit_final":
            index = args.get("candidate")
            if set(args) != {"candidate"} or type(index) is not int or not 1 <= index <= len(self.trials):
                raise CandidateError("select a scored candidate")
            chosen = self.trials[index-1]
            if chosen is None:
                raise CandidateError("select a scored candidate")
            self.report.write("submissions/final.json", chosen)
            self.final = chosen
            self.report.event("frozen", **chosen)
            return {"status":"frozen", **chosen}
        if len(self.trials) >= self.task.max_trials:
            raise CandidateError("trial budget exhausted; submit_final remains available")
        if set(args) != {"bundle_dir"}:
            raise CandidateError("provide bundle_dir")
        root = self.report.path / "submissions"
        index = len(self.trials) + 1
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            snapshot = Path(tmp) / "bundle"
            snapshot.mkdir(mode=0o755)
            snapshot.chmod(0o755)
            digest = self.research.snapshot(args["bundle_dir"], snapshot)
            try:
                self.report.notify("validating", candidate=index)
                metrics = score_bundle(self.task, self.session, snapshot, self.research.image, "validation",
                                       120, deadline=self.started + self.task.timeout_seconds)
                answer = {"status": "ok", "primary_metric": PREDICTION_PRIMARY_METRIC, "metrics": metrics}
                if metrics.get("valid_days") == 0:
                    answer["feedback"] = "RankIC is undefined on every validation day. This candidate has no primary score."
            except CandidateError as exc:
                answer = {"status":"invalid_candidate", "error":str(exc)}
            bundle = f"submissions/{index}.bundle"
            snapshot.rename(self.report.path / bundle)
        record = {"candidate":index, "bundle":bundle, "sha256":digest, "image":self.research.image}
        self.trials.append(record if answer["status"] == "ok" else None)
        answer.update(candidate=index, remaining=self.task.max_trials-index)
        self.report.write(f"submissions/{index}.json", {**record, **answer})
        self.report.event("trial", **answer, sha256=digest)
        return answer

    def score(self, source, stage):
        if self.library:
            return self.library.score(self.task, self.session, source, stage)
        return evaluate(self.task, self.session, source, stage)

    def close(self):
        if self.library_batch:
            self.library_batch.close()
        if self.research:
            self.research.close()

    def record_agent_error(self, reason):
        detail = diagnostic_text(reason)
        self.report.notify("agent_io", kind="interrupted", text=detail)
        self.agent_error = detail
        self.report.event("agent_error", error=self.agent_error)

    def finish(self, agent_status, usage=None, *, usage_source=None):
        with self.lock:
            if self.result is None:
                try:
                    self.result = self._finish(agent_status, usage, usage_source)
                finally:
                    if self.library_batch:
                        self.library_batch.close()
            return self.result

    def _finish(self, agent_status, usage, usage_source):
        if self.research:
            self.research.close()
        if self.client_tokens is not None:
            usage, usage_source = self.client_tokens, "mcp_client"
        result = {"evaluator": self.task.evaluator_version, "task_id": self.task.id,
                  "adjustment": self.task.model_dump(mode="json")["adjustment"], "agent": agent_status, "trial_count": len(self.trials), "usage": usage,
                  "usage_source": (usage_source or "caller") if usage is not None else None,
                  "submitted": self.final is not None, "scoring_status": "not_started",
                  "data_mode": self.data_mode}
        if self.snapshot_store is not None:
            result.update(snapshot_id=self.snapshot_store.snapshot_id, snapshot_sha256=self.snapshot_store.snapshot_sha256)
        if self.research:
            result.update(primary_metric=PREDICTION_PRIMARY_METRIC, python_calls=self.research.python_calls,
                          max_python_calls=self.task.max_python_calls)
        if self.task.feature_library:
            result["feature_library_hash"] = self.task.feature_library.digest
        if getattr(self, "harness", None):
            result["harness"] = self.harness
        if self.library:
            result.update(library_version=self.library.version, factor_library_rules=self.task.factor_library_rules.model_dump())
        if self.library_batch:
            result.update(factor_batch=self.library_batch.batch,
                          publication=str(self.library_batch.slot.parent.parent / "publication.json"))
        if self.final is not None:
            result["final"] = "submissions/final.json"
            if self.research:
                result.update(self.final)
            else:
                result["sha256"] = fingerprint(self.final)
        if self.conflict:
            result.update(status="data_inconsistent", error=self.conflict, failure_stage=self.failure_stage)
        elif self.missing:
            result.update(status="data_unavailable", error=self.missing, failure_stage=self.failure_stage)
        elif self.final is not None:
            if self.defer_grading:
                result["status"] = "frozen"
            else:
                self.grade_final(result)
        else:
            # Partitions contain the whole task universe: a different successful
            # tool can prove that the previously unavailable partition recovered.
            unresolved = [issue for (kind, key), issue in self.pending_data.items()
                          if kind != "partition" or key not in self.session.partitions]
            if unresolved:
                call, tool, stage, error = max(unresolved)
                result.update(status="data_unavailable", error=error, failure_stage=stage, failure_tool=tool, failure_call=call)
            else:
                result["status"] = "no_submission" if agent_status == "completed" else agent_status
        if self.agent_error:
            if result["status"] in {agent_status, "no_submission"} and not result.get("error"):
                result.update(error=self.agent_error, failure_stage="research")
            else:
                result["agent_error"] = self.agent_error
        if result.get("error"):
            result["error"] = diagnostic_text(result["error"])
        result["seconds"] = round(time.monotonic()-self.started, 3)
        self.report.write("result.json",result)
        return result

    def pin_market(self):
        if self.snapshot_store is not None:
            self.report.write("snapshot-ref.json", {
                "snapshot_id": self.snapshot_store.snapshot_id,
                "snapshot_sha256": self.snapshot_store.snapshot_sha256,
                "snapshot_path": str(self.snapshot_store.root),
            })
            return
        from .data.market_snapshot import MarketSnapshot
        self.session.skill = MarketSnapshot(self.session.skill, self.report.path / "market-snapshot")

    def grade_final(self, result, *, submission_root=None):
        """Score a frozen candidate using this run's trusted task, data and reference library."""
        if self.library_batch:
            # Private post-freeze evidence. Publication rechecks the entire batch on one sample.
            screening = {}
            for stage in ("validation", "admission"):
                self.report.notify("screening", stage=stage)
                try:
                    screening[stage] = self.score(self.final, stage)
                except (CandidateError, DataUnavailable) as exc:
                    screening[stage] = {"status": "unavailable", "error": str(exc)}
                    self.report.notify("screening_error", stage=stage, failure=exc)
                except Exception as exc:
                    screening[stage] = {"status": "infrastructure_failure", "error": type(exc).__name__}
                    self.report.event("screening_error", stage=stage, error_type=type(exc).__name__,
                                      operator_fields={"failure": exc})
            self.report.write("factor-screening.json", screening)
            result["factor_screening"] = "factor-screening.json"
        self.report.notify("hidden")
        try:
            if self.research:
                record = self.final
                metrics = score_bundle(self.task, self.session, (submission_root or self.report.path) / record["bundle"],
                                       record["image"], "test", 120)
            else:
                metrics = self.score(self.final, "test")
            result.update(status="scored", metrics=metrics, scoring_status="scored")
        except (CandidateError, DataUnavailable) as exc:
            status = "invalid_candidate" if isinstance(exc, CandidateError) else "data_unavailable"
            if isinstance(exc, DataConflict):
                status = "data_inconsistent"
            result.update(status=status, error=str(exc), scoring_status="failed", failure_stage="hidden_scoring")
            self.report.event("scoring_error", status=status, error_type=type(exc).__name__, operator_fields={"failure":exc})
        except Exception as exc:
            result.update(status="infrastructure_failure", error=f"{type(exc).__name__}: {exc}", scoring_status="failed",
                          failure_stage="hidden_scoring")
            self.report.event("scoring_error", status="infrastructure_failure", error_type=type(exc).__name__, operator_fields={"failure":exc})
