"""Generate the public Harbor task package for a single research window."""
from pathlib import Path
import json

from quant_bench.research.protocol import instructions
from quant_bench.research.gpu import eligible

HERE = Path(__file__).resolve().parent


def public_package(task, folder, *, skill_file=None, image=None):
    env = folder / "environment"
    tests = folder / "tests"
    for d in (env, tests):
        d.mkdir(exist_ok=True, parents=True)
    (folder / "instruction.md").write_text(instructions(task, skill_file=skill_file), encoding="utf-8")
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
