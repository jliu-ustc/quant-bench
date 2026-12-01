import http.server
import json
import os
import shlex
import signal
import socketserver
import subprocess
import tempfile
import time
import re
import threading
from pathlib import Path
from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.data.policy import FIELDS
from quant_bench.report import fingerprint
from quant_bench.trace import TOOLS, request_summary, request_tag, safe_error

from quant_bench.research.protocol import instructions
from quant_bench.data.research_material import child_env, research_guidance

def tool_handler(run):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass

        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                if not 1 <= size <= 40000:
                    raise ValueError("bad request size")
                call = json.loads(self.rfile.read(size))
                if not (isinstance(call, dict) and isinstance(call.get("args"), dict)
                        and isinstance(call.get("name"), str) and isinstance(call.get("id"), str)):
                    raise ValueError("bad tool envelope")
            except (KeyError, TypeError, ValueError, RecursionError):
                run.report.event("transport_error", stage="decode", reason="invalid tool envelope")
                self.reply({"status":"request_error","error":"invalid tool envelope"})
                return
            try:
                answer = run.dispatch(call["name"], call["args"], call["id"])
            except DataUnavailable as exc:
                answer = {"status":"data_unavailable","error":str(exc)}
                run.report.event("data_error", error=safe_error(exc))
            except (KeyError, TypeError, ValueError, CandidateError) as exc:
                answer = {"status":"request_error","error":str(exc)}
            except Exception:
                answer = {"status":"internal_error","error":"tool execution failed"}
            self.reply(answer)

        def reply(self, answer):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answer,allow_nan=False).encode())

    return Handler


def read_pi_log(path, report):
    totals = []
    pending = {}
    with path.open(encoding="utf-8", errors="replace") as lines:
        for index, line in enumerate(lines, start=1):
            try:
                event = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "message_end":
                msg = event.get("message", {})
                if msg.get("role") == "assistant":
                    usage = msg.get("usage")
                    totals.append(usage.get("totalTokens") if isinstance(usage, dict) else None)
                continue
            tool = event.get("toolName")
            call_id = event.get("toolCallId")
            if not isinstance(tool, str) or not isinstance(call_id, str):
                continue
            if kind == "tool_execution_start":
                pending[call_id] = event.get("args")
            elif kind == "tool_execution_end":
                args = pending.pop(call_id, None)
                if not event.get("isError"):
                    continue
                content = event.get("result", {}).get("content", [])
                message = next((item["text"] for item in content if isinstance(item, dict)
                                and isinstance(item.get("text"), str)), "")
                if message.startswith("Validation failed for tool"):
                    reason = "invalid tool arguments"
                elif message == f"Tool {tool} not found":
                    reason = "unknown tool"
                elif message == "Operation aborted":
                    reason = "operation aborted"
                else:
                    reason = "Pi tool execution failed"
                details = {}
                if isinstance(args, dict):
                    details["request"] = request_summary(args)
                    try:
                        details["query_hash"] = fingerprint([tool, args])
                    except (ValueError, RecursionError):
                        pass
                report.event("pi_tool_error", tool=tool if tool in TOOLS else "<unknown>",
                             request_id=request_tag(call_id), pi_event_index=index, reason=reason, **details)
    return totals


def pi_tools(task):
    names = []
    if task.prediction_inputs != "alpha158":
        names.extend(("search_interfaces", "describe_interface", "get_data", "compute_result", "aggregate_result"))
    if task.research_sources:
        names.extend(("search_research", "read_research"))
    if task.kind == "prediction":
        names.append("run_python")
    return [*names, "trial", "submit_final"]


def execute(run, cli, skill_file):
    if run.task.prediction_inputs != "alpha158":
        skill_file = Path(skill_file).resolve(strict=True)
        run.report.event("skill", content_sha256=fingerprint(skill_file.read_text()))
    # DataElf logs may contain tool responses. Keep the entire job on tmpfs.
    mount = next((row.split()[2] for row in Path("/proc/mounts").read_text().splitlines()
                  if row.split()[1] == "/dev/shm"), None)
    if mount != "tmpfs":
        raise RuntimeError("a tmpfs mounted at /dev/shm is required")
    with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="quant-bench-") as temp:
        root = Path(temp)
        endpoint = str(root/"bench.sock")
        ext = root/"quant-tools.ts"
        template = Path(__file__).with_name("tools.ts").read_text()
        template = template.replace("__BAR_FIELDS__", json.dumps(FIELDS))
        tools = json.dumps(pi_tools(run.task))
        template = template.replace("__ACTIVE_TOOLS__", tools)
        ext.write_text(template.replace("__QUANT_SOCKET__", json.dumps(endpoint)).replace("__PREDICTION__", json.dumps(run.task.kind == "prediction")))
        skill_args = ["--skill", str(skill_file)] if run.task.prediction_inputs != "alpha158" else []
        env = child_env()
        env.update(DATAELF_WORKSPACE=str(root/"runtime"), DATAELF_WORKSPACES_DIR=str(root/"jobs"),
                   DATAELF_SQLITE_PATH=str(root/"runtime.sqlite"), DATAELF_ENABLE_SQLITE="0",
                   DATAELF_PI_LOG_MODE="summary",
                   DATAELF_PI_EXTRA_ARGS=shlex.join(["--no-builtin-tools","--extension",str(ext),
                                                    *skill_args]))
        public = run.task.model_dump(mode="json",exclude={"test"})
        prompt = ("Solve this benchmark task independently.\n\nPublic task configuration\n" + json.dumps(public, ensure_ascii=False)
                  + "\n\n" + instructions(run.task))
        if run.task.research_sources:
            prompt += "\n\n" + research_guidance(run.task.research_sources)
        prompt += "\n\nWhen the answer is frozen, submit_final automatically writes the results.json and final_brief.md files required by DataElf."
        cmd = [cli,"run","--domain","finance","--param",
               'finance_tools={"sql":false,"python":false,"web":false,"prices":false,"edgar":false}',
               "--param", "finance_extra_tools=" + tools, prompt]
        with socketserver.UnixStreamServer(endpoint, tool_handler(run)) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                with (root/"agent.log").open("wb") as log:
                    proc = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL,start_new_session=True)
                    try:
                        run.report.notify("started")
                        deadline = run.started + run.task.timeout_seconds
                        while proc.poll() is None and not (run.conflict or run.missing):
                            if time.monotonic() >= deadline:
                                raise subprocess.TimeoutExpired(cmd, run.task.timeout_seconds)
                            time.sleep(0.25)
                        status = ("data_unavailable" if run.missing or run.conflict else
                                  "completed" if proc.returncode == 0 else f"agent_exit_{proc.returncode}")
                    except subprocess.TimeoutExpired:
                        status="timeout"
                    finally:
                        if proc.poll() is None:
                            os.killpg(proc.pid,signal.SIGKILL)
                            proc.wait()
                run.report.notify("exited", code=proc.returncode)
                if status!="completed":
                    # Persist only stable diagnostic codes, never event content or provider keys.
                    text=(root/"agent.log").read_text(errors="replace")
                    run.report.event("agent_error",codes=sorted(set(re.findall(r"\b(?:PI|FINANCE|EXPLORER)_[A-Z_]{3,40}\b",text)))[:20])
                totals=[]
                for log in (root/"jobs").rglob("pi_events.jsonl"):
                    totals.extend(read_pi_log(log, run.report))
                usage=sum(totals) if totals and all(type(n) is int and n >= 0 for n in totals) else None
                return status,usage
            finally:
                server.shutdown()
                thread.join()
