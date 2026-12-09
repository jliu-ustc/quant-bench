"""Offline data collectors."""
import shutil
from pathlib import Path


def cleanup_work(work: Path, output: Path) -> None:
    """Remove the temporary .work directory once output SQLite is written and non-empty."""
    if output.is_file() and output.stat().st_size > 0 and work.exists():
        shutil.rmtree(work)
