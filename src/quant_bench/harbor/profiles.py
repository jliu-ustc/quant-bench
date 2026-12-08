"""Build a reusable Harbor matrix from an operator-selected profile and task list."""
import json
import os
from argparse import Namespace
from pathlib import Path
import subprocess
import sys

from . import ROOT, load_json, package_id, store_json, task_source
from ..agent.adapters import ADAPTERS
from ..contracts import Task
from ..walk_forward import expand
from ..run_config import ConfigError, configure


def expand_matrix(entries):
    expanded = []
    for entry in entries:
        folder = ROOT / entry["path"]
        task = Task.load(task_source(package_id(folder)))
        for fold in expand(task):
            if fold.id == task.id:
                expanded.append(entry)
                continue
            path = ROOT / "harbor/tasks" / fold.id
            if (not (path / "task.toml").is_file() or package_id(path) != fold.id
                    or Task.load(task_source(fold.id)).model_dump() != fold.model_dump()):
                raise ConfigError(f"{fold.id} 题包缺失或已过期，请运行 quant-bench harbor prepare")
            expanded.append(dict(entry, path=str(path.relative_to(ROOT))))
    return expanded


def launch_profile(args):
    job = args.job_name
    if not job or Path(job).name != job or job in (".", ".."):
        raise ConfigError("请指定不含路径的新作业名")
    config = args.config.resolve()
    matrix = load_json(args.matrix or ROOT/"harbor/harbor-matrix.json")
    if not matrix.get("tasks"):
        raise ConfigError("Harbor 矩阵没有题目")
    # Resolve the launch settings in the controller for validation. Only the
    # identifier and model are serialized. Each session loads its own credentials.
    task = None
    if args.matrix:
        first = ROOT / matrix["tasks"][0]["path"]
        task = task_source(package_id(first))
    options = Namespace(config=config, target=args.profile, model=args.model, task=task,
                        runs_dir=None, library_dir=None, factor_batch=None, dataelf=None)
    configure(options, ADAPTERS)
    if not args.matrix:
        folder = ROOT / "harbor/tasks" / options.task_definition.id
        if not (folder/"task.toml").is_file() or task_source(package_id(folder)).resolve() != options.task.resolve():
            raise ConfigError("请先为所选任务生成对应的 Harbor 题包")
        matrix["tasks"] = [{"path": str(folder.relative_to(ROOT))}]
    if not (getattr(args, "fixed", False) or options.fixed):
        matrix["tasks"] = expand_matrix(matrix["tasks"])
    jobs = (args.jobs_dir or options.runs_dir).resolve()
    jobs.mkdir(parents=True, exist_ok=True)
    output = jobs / (job + ".json")
    if (jobs/job).exists() or output.exists():
        raise ConfigError("作业名已存在，请选择新名称")
    matrix.update(jobs_dir=str(jobs), agents=[{
        "import_path": "quant_bench.harbor.agents:Configured",
        "model_name": options.model, "skip_model_parsing": True,
        "kwargs": {"profile": options.agent},
    }])
    with output.open("x") as stream:
        json.dump(matrix, stream, indent=2)
    env = dict(os.environ, QUANT_BENCH_CONFIG=str(config))
    env.setdefault("QB_PYTHON", sys.executable)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT/"src"), env.get("PYTHONPATH")]))
    result = subprocess.run(["harbor", "run", "-c", str(output), "--job-name", job], cwd=ROOT, env=env)
    if (jobs / job).is_dir():
        from .summary import summarize
        rows = summarize(jobs / job).get("walk_forward", [])
        if rows:
            store_json(jobs / job / "walk-forward.json", {"walk_forward": rows})
            for row in rows:
                print(f"WFO · {row['task_id']} · {row['primary_metric']} · {row['quarters']} · 汇总分 {row['score']}")
    if result.returncode:
        raise SystemExit(result.returncode)
