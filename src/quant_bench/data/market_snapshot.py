"""Pin operator-side market responses so grading the same submission uses the same input."""

import fcntl
import gzip
import json
import os
import tempfile
from pathlib import Path

from quant_bench.contracts import DataConflict
from quant_bench.report import encoded, fingerprint


class MarketSnapshot:
    def __init__(self, market, directory):
        self.market = market
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.concurrency = getattr(market, "concurrency", 2)

    def fetch(self, name, params):
        key = fingerprint([name, params])
        path = self.directory / (key + ".json.gz")
        with (self.directory / (key + ".lock")).open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    data = json.load(stream)
                if (
                    data["request"] != [name, params]
                    or fingerprint(data["rows"]) != data["sha256"]
                ):
                    raise DataConflict(f"invalid frozen market response for {name}")
                return data["rows"]
            rows = self.market.fetch(name, params)
            payload = {
                "request": [name, params],
                "rows": rows,
                "sha256": fingerprint(rows),
            }
            with tempfile.NamedTemporaryFile(
                dir=self.directory, delete=False
            ) as stream:
                temporary = Path(stream.name)
                try:
                    with gzip.GzipFile(
                        fileobj=stream, mode="wb", compresslevel=1
                    ) as compressed:
                        compressed.write(encoded(payload).encode())
                    stream.flush()
                    os.fsync(stream.fileno())
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            return rows
