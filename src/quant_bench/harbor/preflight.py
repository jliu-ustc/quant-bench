"""Offline publication gate for multi-window benchmark tasks."""
import os
from pathlib import Path

import yaml

from ..data.snapshot import LocalSnapshotStore
from ..evaluation.diagnosis import validate_fraction
from ..run_config import config_path, snapshot_setting


def check_fraction(task, root):
    path = Path(os.environ.get("QUANT_BENCH_CONFIG") or root / "run.yaml").resolve()
    config = yaml.safe_load(path.read_text()) if path.is_file() else {}
    env, configured = snapshot_setting(config, task.market)
    snapshot = env or (config_path(path.parent, configured) if configured else None)
    if not snapshot:
        raise ValueError(f"{task.id}: configure a snapshot before publishing paired tasks")
    with LocalSnapshotStore(snapshot) as store:
        validate_fraction(task, store)
