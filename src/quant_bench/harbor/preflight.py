"""Check the baseline on each required hidden interval before accepting a fraction task."""
from ..data.snapshot import LocalSnapshotStore
from ..evaluation.diagnosis import validate_fraction


def check_fraction(task, snapshot):
    with LocalSnapshotStore(snapshot, indices=task.snapshot_indices) as store:
        validate_fraction(task, store)
