"""Run Harbor's actual native agents against deterministic local model endpoints."""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import tempfile
import threading

import yaml

from test_harnesses import chat_reply, messages_reply

ROOT = Path(__file__).resolve().parents[1]
FACTOR = "-($close/Ref($close, 5)-1)"
PREDICT = """def predict(history, as_of, symbols):
    today = history[history.date == as_of].set_index('symbol')
    values = today.open.astype("float32") / today.close.astype("float32") - 1
    return {s: float(values[s]) for s in symbols}
"""
STRATEGY = """def compute_weights(as_of_date, history, portfolio, constraints, signals=None):
    w = portfolio['weights']
    goal = min(1 / len(w), constraints['max_weight'])
    change = sum(abs(goal-v) for v in w.values())
    fraction = min(1., constraints['max_turnover']/change) if change else 1.
    return {s:v+fraction*(goal-v) for s,v in w.items()}
"""
RANKED = """def compute_weights(as_of_date, history, portfolio, constraints, signals=None):
    w = portfolio['weights']
    if signals is None:
        latest = history.loc[history.date == as_of_date].set_index("symbol")
        scores = latest.open.astype("float32") / latest.close.astype("float32") - 1
        signals = scores.dropna().to_dict()
    picks = sorted(signals, key=signals.get, reverse=True)[:8]
    goal = {s:(.075 if s in picks else 0.) for s in w}
    delta = sum(abs(goal[s]-v) for s,v in w.items())
    f = min(1., constraints['max_turnover']/delta) if delta else 1.
    return {s:v+f*(goal[s]-v) for s,v in w.items()}
"""


def source(kind, market):
    files = {}
    if kind == "end_to_end":
        files["factors.json"] = json.dumps({"factors":[{"name":"rev5","source":FACTOR},
                                                       {"name":"intraday","source":"$open/$close-1"}]})
        files["model/predict.py"] = PREDICT.replace('today.open.astype("float32") / today.close.astype("float32") - 1', "today.intraday")
        files["portfolio/strategy.py"] = RANKED
    elif kind == "prediction":
        files["predict.py"] = PREDICT
    else:
        files["strategy.py"] = STRATEGY if kind == "diagnosis" and market == "cn" else RANKED
    return ("from pathlib import Path\n" + f"for name, text in {files!r}.items():\n"
            "    p=Path('submission')/name\n    p.parent.mkdir(parents=True,exist_ok=True)\n    p.write_text(text)\n")


def calls(kind, market, direct):
    result = [("get_market_bars", dict(symbol="AAPL" if market == "us" else "sh600000",
              start="2024-10-08", end="2024-10-18", columns=["close"]))]
    if kind == "factor":
        args = {"source": FACTOR}
    else:
        result.append(("run_python", {"source": source(kind, market)}))
        args = {"bundle_dir":"submission"}
    if not direct:
        result.append(("trial", args))
    result.append(("submit_final", args if direct else {"candidate":1}))
    return result


def diagnosis_fixture(task):
    """Offline answer key confined to the simulated provider, never the task package."""
    from quant_bench.evaluation.diagnosis.scenarios import public_case, reference_sources
    if task.diagnosis == "audit" and task.diagnosis_rules.difficulty != "easy":
        from audit_acceptance import fixture, tasks
        files = fixture(task, tasks())
    elif task.diagnosis == "fraction":
        files = {"strategy.py": task.baseline}
    else:
        rules = task.diagnosis_rules
        files = {"diagnosis.json": json.dumps({"verdict": rules.truth})}
        if rules.truth != "clean":
            files.update(reference_sources(rules.rule))
            files["witness.json"] = json.dumps(public_case())
    return ("from pathlib import Path\n"
            "p = Path('submission')\np.mkdir(exist_ok=True)\n"
            + ("assert {f.name for f in Path('/data/baseline').iterdir()} == "
               "{'strategy.py','features.py','training.log'}\n" if task.diagnosis == "audit" else "")
            + f"for name, body in {files!r}.items():\n    (p/name).write_text(body)\n")


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.respond(json.dumps({"data":[{"id":"deepseek-v4-flash","object":"model"}]}),"application/json")

    def respond(self, content, mime):
        body = content.encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = json.dumps(data)
        task = next((task for key, task in self.server.bank.items() if key in text), None)
        if task is None:
            return self.send_error(422, "missing public task id")
        kind, market = task.kind, task.market
        example = self.server.diagnosis_examples.get(task.id)
        model = data.get("model","")
        index = sum(m.get("role")=="tool" or (isinstance(m.get("content"), list)
                    and any(isinstance(c,dict) and c.get("type")=="tool_result" for c in m["content"]))
                    for m in data["messages"])
        direct = "glm" in model.lower()
        if example:
            args = {"bundle_dir": "submission"}
            seq = [("run_python", {"source": example[1]})]
            if not direct:
                seq.append(("trial", args))
            seq.append(("submit_final", args if direct else {"candidate": 1}))
        else:
            seq = calls(kind, market, direct)
            seq[0] = ("get_trading_calendar", {"start":str(task.train[0]), "end":str(task.train[0])})
        call = seq[index] if index < len(seq) else None
        print(kind,market,model,index,call and call[0],flush=True)
        if self.path.endswith("/messages"):
            reply = messages_reply(("mcp__bench__"+call[0],call[1]) if call else None,index)
        else:
            reply = chat_reply(call,index)
        self.respond(reply, "text/event-stream")


def verify_job(directory, job):
    """Check distinct cells, successful MCP calls, full submissions and deterministic scores."""
    from collections import defaultdict, Counter
    from hashlib import sha256
    expected = {(Path(t["path"]).name, a["kwargs"]["profile"], a["model_name"])
                for a in job["agents"] for t in job["tasks"]}
    seen, scores, submitted = set(), defaultdict(set), Counter()
    examples = {}
    for path in sorted(directory.glob("*/verifier/result.json")):
        result = json.loads(path.read_text())
        if result.get("scoring_status") != "scored":
            raise RuntimeError(f"failed trial {path.parent.parent.name}: {result.get('status')}")
        details = result["execution"]
        cell = (result["task_id"], details["harness"], details["model"])
        if cell in seen or cell not in expected:
            raise RuntimeError(f"unexpected cell {cell}")
        seen.add(cell)
        examples[cell[0]] = (path.parent, result["metrics"])
        direct = "glm" in cell[2].lower()
        submitted["direct" if direct else "validated"] += 1
        if details["trial_count"] != int(not direct) or details["tool_counts"].get("submit_final") != 1:
            raise RuntimeError(f"incorrect submission route {cell}")
        run, = (path.parent.parent/"quantbench/runs").glob("*/events.jsonl")
        for event in map(json.loads,run.read_text().splitlines()):
            if event["event"] == "tool_result" and event["status"] not in ("ok","frozen"):
                raise RuntimeError(f"failed tool call {cell}: {event['status']}")
        reward = json.loads((path.parent/"reward.json").read_text())
        if reward.get("score") is None or reward["score"] != result["metrics"][result["primary_metric"]]:
            raise RuntimeError(f"missing primary reward {cell}")
        if result["primary_metric"] == "audit_score" and reward["score"] != 100:
            raise RuntimeError(f"expected full credit for {cell}")
        if result["primary_metric"] == "median_delta_sr":
            pairs = result["metrics"]["windows"]
            if len(pairs) != 3 or any(row["delta_sr"] != 0 for row in pairs):
                raise RuntimeError(f"reference should reproduce exactly in {cell}")
        scores[cell[0]].add(json.dumps(result["metrics"], sort_keys=True))
        if cell[0].startswith("end_to_end"):
            for name in ["signals", "trades", "nav", "factors"]:
                artifact = path.parent/(name+".parquet")
                scores[(cell[0],name)].add(sha256(artifact.read_bytes()).hexdigest())
    if seen != expected:
        raise RuntimeError(f"missing matrix cells: {expected-seen}")
    different = [key for key, values in scores.items() if len(values) != 1]
    if different:
        raise RuntimeError(f"cross-harness mismatch: {different}")
    return seen


def exercise(config, output, tasks, methods):
    from quant_bench.contracts import Task
    from quant_bench.harbor.matrix import launch, task_path
    from quant_bench.walk_forward import expand
    config = config.resolve()
    output.mkdir(parents=True, exist_ok=True)
    original = yaml.safe_load(config.read_text())
    local = {k: dict(v) for k,v in original.items() if k in ("snapshots","runtime")}
    local["snapshots"] = {k:str((config.parent/v).resolve()) for k,v in local["snapshots"].items()}
    for k,v in local.get("runtime", {}).items():
        if isinstance(v, str) and "/" in v:
            local["runtime"][k] = str((config.parent/v).resolve())
    with ThreadingHTTPServer(("127.0.0.1",0),Provider) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        server.bank = {}
        server.diagnosis_examples = {}
        for item in tasks:
            task = expand(Task.load(task_path(item,config.parent)))[0]
            server.bank[task.id] = task
            if task.diagnosis:
                server.diagnosis_examples[task.id] = (task.market,diagnosis_fixture(task))
        local["harnesses"] = {m:dict(type=m, model="deepseek-v4-flash" if m=="deepseekharness" else "fixture/bench-smoke",
                                api_key="local-fixture",base_url=url if m=="deepseekharness" else url+"/v1") for m in methods}
        local["matrix"] = [dict(tasks=tasks, methods=methods, windows=[1])]
        local["runs_dir"] = str(output.resolve())
        path = output/"fixture.yaml"
        path.write_text(yaml.safe_dump(local))
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            experiment = launch(path)
        finally:
            server.shutdown()
            thread.join()
    job = json.loads((experiment/"group-001.json").read_text())
    verify_job(experiment/"group-001",job)
    return experiment


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["factor_large_cap_daily"])
    p.add_argument("--methods", nargs="+", choices=("pi","dataelf","deepseekharness"), default=["pi","dataelf","deepseekharness"])
    args=p.parse_args()
    exercise(args.config,args.output,args.tasks,args.methods)
