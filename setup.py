"""Install the task packages with their original relative directory layout."""
from collections import defaultdict
from pathlib import Path

from setuptools import setup

resources = defaultdict(list)
resources["share/quant-bench"].extend(["run.example.yaml", "collect.example.yaml"])
for directory in ("tasks", "factor-library"):
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix in {".yaml", ".py", ".log", ".json"}:
            resources[str(Path("share/quant-bench") / path.parent)].append(str(path))
setup(data_files=list(resources.items()))
