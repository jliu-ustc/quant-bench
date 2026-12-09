"""A fresh Linux worker per candidate; default-deny seccomp before candidate compilation."""
import json
import os
import socket
import select
import time
import subprocess
import sys
from pathlib import Path
from quant_bench.contracts import CandidateError


class Worker:
    def __init__(self, source):
        self.source = source

    def __enter__(self):
        self.sock, child = socket.socketpair()
        self.sock.setblocking(False)
        with child:
            self.proc = subprocess.Popen([sys.executable, "-I", "-S", str(Path(__file__).with_name("worker.py"))],
                                         stdin=child, stdout=child, stderr=subprocess.DEVNULL, env={}, cwd="/")
        self.buffer = bytearray()
        try:
            ready = self.receive(64)
            if ready != b'READY\n':
                raise RuntimeError("candidate isolation unavailable: Linux and libseccomp required")
            self.call("load", self.source)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def receive(self, limit):
        deadline = time.monotonic()+5
        while b"\n" not in self.buffer and len(self.buffer)<limit:
            if not select.select([self.sock], [], [], max(0,deadline-time.monotonic()))[0]:
                raise CandidateError("worker output deadline")
            data = os.read(self.sock.fileno(),min(65536,limit-len(self.buffer)))
            if not data:
                break
            self.buffer.extend(data)
        end = self.buffer.find(b"\n")
        if end < 0:
            raise CandidateError("incomplete worker reply")
        line = bytes(self.buffer[:end+1])
        del self.buffer[:end+1]
        return line

    def call(self, name, *args):
        try:
            payload = memoryview(json.dumps([name, args], allow_nan=False).encode()+b"\n")
            deadline = time.monotonic()+5
            while payload:
                if not select.select([], [self.sock], [], max(0,deadline-time.monotonic()))[1]:
                    raise TimeoutError("worker input deadline")
                payload = payload[os.write(self.sock.fileno(),payload):]
            line = self.receive(131073)
            if not line.endswith(b"\n") or len(line) > 131072:
                raise CandidateError("worker terminated or output limit exceeded")
            reply = json.loads(line)
            if "error" in reply:
                raise CandidateError(reply["error"])
            return reply["value"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CandidateError(f"candidate execution failed: {exc}") from exc

    def __exit__(self, *ignored):
        self.proc.kill()
        self.proc.wait()
        self.sock.close()
