"""One causal, isolated strategy interpreter per scored portfolio."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from quant_bench.contracts import CandidateError
from quant_bench.data.policy import FIELDS
from quant_bench.data.session import member_rows
from quant_bench.research.runtime import container


legacy_allocation = ContextVar("legacy_allocation", default=False)


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise CandidateError("scoring time limit exceeded")
    return seconds


@contextmanager
def strategy_process(image, bundle, panel, deadline, step_seconds, *, features=None, fraction_only=False,
                     allocation_start=None):
    scripts = Path(__file__).parents[1] / "research"
    if legacy_allocation.get():
        driver = (scripts / "_allocate_v1.py").read_text()
    else:
        driver = (scripts / "history.py").read_text() + "\n" + (scripts / "allocate.py").read_text()
    visible = member_rows(panel)[list(FIELDS)]
    if features is not None:
        visible = visible.join(features.drop(columns=list(FIELDS), errors='ignore'))
    bars = visible.reset_index().sort_values(["date", "symbol"])
    with ExitStack() as stack:
        mounts = [(bundle, "/bundle")]
        if allocation_start is not None:
            import numpy as np
            import pandas as pd
            driver = "\n".join((scripts / f).read_text() for f in
                               ("history.py", "portfolio_risk.py", "portfolio_driver.py"))
            prior = bars.date < pd.Timestamp(allocation_start)
            seed = bars.loc[prior].copy()
            symbols, names = pd.factorize(seed.symbol)
            dates, days = pd.factorize(seed.date)
            path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "history.npz"
            np.savez(path, symbols=symbols, names=np.asarray(names,dtype=str), dates=dates,
                     days=days.strftime("%Y-%m-%d").to_numpy(dtype=str),
                     fields=np.array(FIELDS), values=seed[list(FIELDS)].to_numpy(dtype=float))
            path.chmod(0o444)
            mounts.append((path, "/history.npz"))
            bars = bars.loc[~prior]
            del seed
        daily = iter(bars.groupby("date", sort=True))
        head = next(daily, None)
        name = stack.enter_context(container(image, remaining(deadline), mounts))
        parent, child = socket.socketpair()
        with parent, child, parent.makefile("rb") as replies:
            proc = subprocess.Popen(["docker", "exec", "-i", name, "python", "-I", "-u", "-c", driver,
                                     *(["fraction"] if fraction_only else [])],
                                    stdin=child, stdout=child, stderr=subprocess.DEVNULL)
            child.close()

            def decide(day, portfolio, constraints, signals):
                nonlocal head
                visible = []
                while head is not None and head[0] <= day:
                    stamp, rows = head
                    rows = rows.assign(date=stamp.date().isoformat())
                    visible.extend(rows.astype(object).where(rows.notna(), None).to_dict("records"))
                    head = next(daily, None)
                request = [day.date().isoformat(), visible, portfolio, constraints, signals]
                end = min(deadline, time.monotonic() + step_seconds)
                try:
                    parent.settimeout(remaining(end))
                    parent.sendall(json.dumps(request, allow_nan=False).encode() + b"\n")
                    parent.settimeout(remaining(end))
                    response = replies.readline(1 << 20)
                    if not response.endswith(b"\n"):
                        raise CandidateError("strategy failed to load or produce a weight map")
                    return json.loads(response)
                except TimeoutError as exc:
                    raise CandidateError("strategy decision time limit exceeded") from exc
                except (OSError, ValueError) as exc:
                    raise CandidateError("invalid strategy response") from exc
            try:
                yield decide
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
