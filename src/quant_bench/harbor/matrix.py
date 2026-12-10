"""Freeze operator inputs once and schedule the Cartesian product of each Harbor group."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp

import yaml

from . import adapter_environment, load_json, store_json
from ..agent.runtime import ADAPTERS
from ..contracts import DataConflict, Task
from ..data.snapshot import LocalSnapshotStore
from ..evaluation.diagnosis import validate_fraction
from ..research.protocol import instructions
from ..research.gpu import configure as configure_gpu, eligible

HERE = Path(__file__).resolve().parent
from ..grading import evaluator_digest
from ..research.runtime import bundle_digest
from ..run_config import resource_root
from ..run_config import freeze_research, binary, config_path, section, select_profile, setting, task_snapshot, read_config
from ..walk_forward import expand

BUDGET_FIELDS = ("max_trials", "max_python_calls", "python_call_timeout_seconds", "timeout_seconds")


def sequence(value, label):
    if not isinstance(value, list) or not value or len(set(value)) != len(value):
        raise ValueError(f"{label}: expected a nonempty list of distinct values")
    return value


def freeze(task, folder):
    folder.mkdir(parents=True)
    config = task.model_dump(mode="json", exclude_none=True)
    for key in ("mining_rules", "allocation_rules"):
        if key in config:
            config[key].pop("rule")
    if task.factor_library_path:
        shutil.copyfile(task.factor_library_path, folder / "library.json")
        config["factor_library_path"] = "library.json"
        if task.prediction_inputs == "bars":
            config.pop("prediction_inputs", None)
    if task.diagnosis == "audit":
        (folder / "private").mkdir()
        (folder / "private/grading.yaml").write_text(yaml.safe_dump(config.pop("diagnosis_rules")))
        (folder / "baseline").mkdir()
        for field, name in (("baseline_features", "features.py"), ("baseline", "strategy.py"), ("public_log", "training.log")):
            (folder / "baseline" / name).write_text(config.pop(field))
    (folder / "task.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def task_path(value, config_dir):
    if not isinstance(value, str):
        raise ValueError("task must be an ID or a relative task.yaml path")
    if value.endswith(".yaml"):
        path = Path(value)
        if path.is_absolute() or path.name != "task.yaml":
            raise ValueError("external task must be a relative path to task.yaml")
        return (config_dir / path).resolve(strict=True)
    if not re.fullmatch(r"[\w.-]+", value) or ".." in value:
        raise ValueError(f"invalid task ID: {value}")
    candidates = list((resource_root() / "tasks").glob(f"*/{value}/task.yaml"))
    if len(candidates) != 1:
        raise ValueError(f"expected one built-in task named {value}")
    return candidates[0]


def apply_budget(task, overrides):
    if not overrides:
        return task
    section(overrides, "budget", BUDGET_FIELDS)
    if any(type(n) is not int or n <= 0 for n in overrides.values()):
        raise ValueError("budget overrides must be positive integers")
    return Task.model_validate(task.model_dump() | overrides)


def market_identity(store):
    cutoff = store.max_cutoff_date
    return {"sha256": store.snapshot_sha256, "cutoff_date": cutoff.isoformat() if cutoff else None}


def check_frozen_market(store, snapshot):
    if "cutoff_date" not in snapshot:
        raise DataConflict("experiment has no frozen market cutoff; cannot verify historical inputs")
    current = market_identity(store)
    if current["sha256"] != snapshot["sha256"]:
        raise DataConflict("frozen market snapshot changed")
    if current["cutoff_date"] != snapshot["cutoff_date"]:
        raise DataConflict(f"frozen market cutoff changed: expected {snapshot['cutoff_date']}, got {current['cutoff_date']}")


def prepare(config_pathname, experiment, *, cfg=None):
    if cfg is None:
        cfg = read_config(config_pathname)
    concurrency = cfg.get("concurrency", 1)
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    directory = config_pathname.parent
    groups = cfg.get("matrix")
    if not isinstance(groups, list) or not groups:
        raise ValueError("matrix must contain at least one group")
    sources = set()
    record = { "tasks": {}, "snapshots": {}, "groups": {}, "methods": {}, "concurrency": concurrency}
    effective = configure_gpu(cfg.get("gpu"), directory)
    if effective:
        record["gpu"] = {"backend": effective["name"], "limits": effective["limits"]}
    else:
        record["gpu"] = {"enabled":False}
    origins = {}
    jobs = []
    for i, group in enumerate(groups, 1):
        section(group, "matrix group", ("tasks", "windows", "methods", "repeats", "budget"))
        name = f"group-{i:03}"
        repeats = group.get("repeats", 1)
        if type(repeats) is not int or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        methods = sequence(group["methods"], "methods")
        agents = []
        for method in methods:
            _, adapter, profile = select_profile(cfg, method, ADAPTERS)
            model = setting(profile, "model", required=adapter != "external")
            record["methods"][method] = dict(adapter=adapter, model=model or None,
                                             max_tokens=profile.get("max_tokens"), context_window=profile.get("context_window"))
            agents.append(dict(import_path="quant_bench.harbor.agents:Configured", model_name=model or None,
                               skip_model_parsing=True, kwargs={"profile": method}))
        entries = []
        selected = []
        for item in sequence(group["tasks"], "tasks"):
            source = task_path(item, directory)
            task = Task.load(source)
            sources.update(task.research_sources)
            folds = expand(task)
            windows = sequence(group.get("windows", list(range(1, len(folds)+1))), "windows")
            for number in windows:
                if type(number) is not int or not 1 <= number <= len(folds):
                    raise ValueError(f"{task.id}: invalid window {number}")
                fold = folds[number-1]
                if origins.setdefault(fold.id, source) != source or fold.id in selected:
                    raise ValueError(f"conflicting task ID {fold.id}")
                selected.append(fold.id)
                snapshot = task_snapshot(cfg, directory, fold)
                if snapshot is None:
                    raise ValueError(f"missing snapshots.{fold.market}")
                key = str(snapshot.resolve()) + ":" + ",".join(fold.snapshot_indices or ())
                if key not in record["snapshots"]:
                    with LocalSnapshotStore(snapshot, indices=fold.snapshot_indices) as store:
                        record["snapshots"][key] = dict(path=str(snapshot.resolve()), **market_identity(store))
                if fold.id not in record["tasks"]:
                    folder = experiment / "tasks" / fold.id
                    if fold.diagnosis == "fraction":
                        check_fraction(fold, snapshot)
                    freeze(fold, folder)
                    record["tasks"][fold.id] = dict(sha256=bundle_digest(folder), rules=evaluator_digest(fold), snapshot=key)
                public = experiment / "packages" / name / fold.id
                public_package(apply_budget(fold, group.get("budget", {})), public,
                               gpu=effective if eligible(fold) else None,
                               image=cfg.get(f"research_image_v{fold.version}") or f"quant-bench-research:{fold.version}")
                entries.append({"path": str(public)})
        record["groups"][name] = dict(tasks=selected, methods=methods, repeats=repeats, budget=group.get("budget", {}),
                                      models={a["kwargs"]["profile"]: a["model_name"] for a in agents})
        jobs.append(dict(job_name=name, jobs_dir=str(experiment), tasks=entries, agents=agents, n_attempts=repeats,
                         n_concurrent_trials=cfg.get("concurrency", 1), environment={"type":"docker","force_build":False},
                         verifier={"import_path":"quant_bench.harbor.verifier:QuantBenchVerifier"}))
    record["research"] = freeze_research(cfg, directory, sources, digest_cache=experiment.parent / ".research-digests.json")
    store_json(experiment / "experiment.json", record)
    return jobs


def launch(config):
    config = config.resolve()
    cfg = read_config(config)
    launcher = binary((cfg.get("runtime") or {}).get("harbor_bin","harbor"),config.parent,"runtime.harbor_bin")
    parent = config_path(config.parent, cfg.get("runs_dir", "runs"))
    parent.mkdir(exist_ok=True, parents=True)
    experiment = Path(mkdtemp(prefix="experiment-", dir=parent))
    jobs = prepare(config, experiment, cfg=cfg)
    print(f"QuantBench experiment: {experiment}", flush=True)
    profiles = {a["kwargs"]["profile"] for job in jobs for a in job["agents"]}
    # Only the selected operator profiles belong in the batch. A profile may contain
    # inline credentials, so keep this private copy outside the experiment artifacts.
    settings = {**cfg, "harnesses": {name: cfg["harnesses"][name] for name in sorted(profiles)}}
    with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".yaml",
                            dir="/dev/shm" if Path("/dev/shm").is_dir() else None) as frozen:
        yaml.safe_dump(settings, frozen)
        frozen.flush()
        env = dict(adapter_environment(), QUANT_BENCH_CONFIG=frozen.name,
                   QB_HARBOR_CONFIG_DIR=str(config.parent), QB_PYTHON=sys.executable)
        for job in jobs:
            path = experiment / (job["job_name"] + ".json")
            store_json(path, job)
            subprocess.run([launcher, "run", "-c", str(path)], env=env, check=True)
    from .summary import print_job_scores, refresh
    refresh(experiment)
    for job in jobs:
        print_job_scores(experiment / job["job_name"], sys.stdout)
    return experiment


def inputs(trial):
    experiment = trial.parent.parent
    record = load_json(experiment / "experiment.json")
    group = dict(record["groups"][trial.parent.name], research=record.get("research"))
    task_id = Path(load_json(trial / "config.json")["task"]["path"]).name
    if task_id not in group["tasks"]:
        raise ValueError("trial is outside its configured matrix group")
    folder = experiment / "tasks" / task_id
    identity = record["tasks"][task_id]
    if bundle_digest(folder) != identity["sha256"]:
        raise ValueError("fixed task package has changed")
    task = apply_budget(Task.load(folder / "task.yaml"), group["budget"])
    if evaluator_digest(task) != identity["rules"]:
        raise ValueError("fixed scoring rules have changed")
    return task,record["snapshots"][identity["snapshot"]],group


# === Preflight & public Harbor package helpers ===
def check_fraction(task, snapshot):
    with LocalSnapshotStore(snapshot, indices=task.snapshot_indices) as store:
        validate_fraction(task, store)


def public_package(task, folder, *, skill_file=None, image=None, gpu=None):
    env = folder / "environment"
    tests = folder / "tests"
    for d in (env, tests):
        d.mkdir(exist_ok=True, parents=True)
    (folder / "instruction.md").write_text(instructions(task, skill_file=skill_file, gpu=gpu), encoding="utf-8")
    (folder / "task.toml").write_text(f'''schema_version = "1.4"
[task]
name = "quantbench/{task.id}"
version = "1.0.0"
[metadata]
[agent]
timeout_sec = {task.timeout_seconds + 120 + (1800 if eligible(task) else 0)}
[environment]
docker_image = {json.dumps(image or f"quant-bench-research:{task.version}")}
[verifier]
timeout_sec = {task.grading_seconds + 120 if task.version == 2 else 1850}
    ''')
    (env / "docker-compose.yaml").write_text(
        "services:\n  main:\n    pull_policy: never\n    user: '0:0'\n    network_mode: none\n"
    )
    (tests / "test.sh").write_bytes((HERE / "test.sh").read_bytes())
    (tests / "test.sh").chmod(0o755)
