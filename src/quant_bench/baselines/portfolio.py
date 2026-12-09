"""Build a self-contained strategy for the portfolio task submission interface."""
from pathlib import Path
from ..evaluation.portfolio import controls as allocation_controls

METHODS = ("cash", "equal", "rank", "retain", "risk")


def strategy_source(method):
    if method not in METHODS:
        raise ValueError(f"unknown portfolio baseline {method}")
    allocation = Path(allocation_controls.__file__).read_text()
    return allocation + f"""
def compute_weights(as_of_date, history, portfolio, constraints, signals):
    return allocate({method!r}, as_of_date, history, portfolio, constraints, signals)
"""
