"""Process supervision shared by the local driver and single-host Harbor."""
import asyncio
import json
import time


EXIT_GRACE_SECONDS = 5.0
GRACE_EXPIRED = "stopped_after_freeze"


def record_grace_stop(run):
    # The answer is already immutable. Keep supervisor cleanup out of error metrics.
    run.report.event("agent_stopped_after_freeze", grace_seconds=EXIT_GRACE_SECONDS)
    return "completed"


async def wait_for_agent(proc, control, remaining):
    """Race exit against the trusted session's deadline and freeze notices.

    The caller owns process-group cleanup, also on cancellation. Both ends of
    the pipe use the same host's monotonic clock, so IPC latency costs no extra time.
    """
    exited = asyncio.create_task(proc.wait())
    frozen = asyncio.create_task(control.readline())
    try:
        deadline = time.monotonic() + remaining
        while True:
            done, _ = await asyncio.wait((exited, frozen), timeout=max(0., deadline-time.monotonic()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done:
                return "timeout"
            if exited in done:
                break
            notice = frozen.result()
            if not notice:
                raise RuntimeError("MCP session closed before the agent exited")
            event = json.loads(notice)
            if "deadline" in event:
                deadline = event["deadline"]
                frozen = asyncio.create_task(control.readline())
                continue
            deadline = event["frozen_at"] + EXIT_GRACE_SECONDS
            done, _ = await asyncio.wait((exited,), timeout=max(0., deadline - time.monotonic()))
            if not done:
                return GRACE_EXPIRED
            break
        code = exited.result()
        return "completed" if code == 0 else f"agent_exit_{code}"
    finally:
        for task in (exited, frozen):
            if not task.done():
                task.cancel()
        await asyncio.gather(exited, frozen, return_exceptions=True)
