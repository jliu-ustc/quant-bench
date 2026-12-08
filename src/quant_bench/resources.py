"""Locate versioned resources in a source checkout or an installed distribution."""
from pathlib import Path
import sysconfig


def resource_root():
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "tasks/factor").is_dir() and (checkout / "pyproject.toml").is_file():
        return checkout
    installed = Path(sysconfig.get_path("data")) / "share/quant-bench"
    if not (installed / "tasks").is_dir():
        raise FileNotFoundError(f"QuantBench task resources missing: {installed}")
    return installed
