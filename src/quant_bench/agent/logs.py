"""Parse native agent event streams, token usage, and terminal error reasons."""
import json

from quant_bench.report import diagnostic_text
from quant_bench.report import fingerprint
from quant_bench.report import TOOLS, request_summary, request_tag


def forward_dialogue(stream, report):
    while True:
        pos = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            # Pi may still be appending a large record, or may have been killed mid-write.
            stream.seek(pos)
            return
        item = json.loads(line)
        kind = item.get("kind")
        if kind == "pi_context_window":
            window = item.get("context_window")
            if type(window) is int and window > 0 and item.get("source") in ("api", "fallback"):
                report.event(kind, context_window=window, source=item["source"])
        elif kind in ("pi_request_budget", "pi_response_usage"):
            fields = ("request", "context_window", "model_limit", "request_limit") if kind == "pi_request_budget" else (
                "request", "input", "output", "cache_read", "cache_write", "reasoning", "total")
            numeric = {key: item[key] for key in fields if type(item.get(key)) is int and item[key] >= 0}
            if kind == "pi_response_usage" and item.get("stop") in ("stop","toolUse","length","error","aborted"):
                numeric["stop"] = item["stop"]
            report.event(kind, **numeric)
        else:
            report.notify("agent_io", **item)


def read_pi_log(path, report):
    totals = []
    pending = {}
    with path.open(encoding="utf-8", errors="replace") as lines:
        for index, line in enumerate(lines, start=1):
            try:
                event = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind in {"compaction_start", "compaction_end"}:
                fields = {"pi_event_index": index}
                if event.get("reason") in ("threshold", "overflow", "manual"):
                    fields["reason"] = event["reason"]
                if kind == "compaction_end":
                    fields["completed"] = isinstance(event.get("result"), dict)
                    if type(event.get("willRetry")) is bool:
                        fields["will_retry"] = event["willRetry"]
                report.event(f"pi_{kind}", **fields)
                continue
            if kind == "message_end":
                msg = event.get("message", {})
                if msg.get("role") == "assistant":
                    usage = msg.get("usage")
                    totals.append(usage.get("totalTokens") if isinstance(usage, dict) else None)
                continue
            tool = event.get("toolName")
            call_id = event.get("toolCallId")
            if not isinstance(tool, str) or not isinstance(call_id, str):
                continue
            if kind == "tool_execution_start":
                pending[call_id] = event.get("args")
            elif kind == "tool_execution_end":
                args = pending.pop(call_id, None)
                if not event.get("isError"):
                    continue
                content = event.get("result", {}).get("content", [])
                message = next((item["text"] for item in content if isinstance(item, dict)
                                and isinstance(item.get("text"), str)), "")
                if message.startswith("Validation failed for tool"):
                    reason = "invalid tool arguments"
                elif message == f"Tool {tool} not found":
                    reason = "unknown tool"
                elif message == "Operation aborted":
                    reason = "operation aborted"
                else:
                    reason = "Pi tool execution failed"
                details = {}
                if isinstance(args, dict):
                    details["request"] = request_summary(args)
                    try:
                        details["query_hash"] = fingerprint([tool, args])
                    except (ValueError, RecursionError):
                        pass
                report.event("pi_tool_error", tool=tool if tool in TOOLS else "<unknown>",
                             request_id=request_tag(call_id), pi_event_index=index, reason=reason, **details)
    return totals


def dsh_events(stream, report, totals):
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(position)
            return
        try:
            item = json.loads(line)
        except ValueError:
            continue
        kind = item.get("type")
        if kind == "status" and item.get("phase") == "step_end":
            totals.append(item.get("usage", {}).get("totalTokens"))
        elif kind == "text":
            report.notify("agent_io", kind="assistant", text=item["text"])
        elif kind in {"tool_call", "tool_result"}:
            field = "input" if kind == "tool_call" else "result"
            report.notify("agent_io", kind="call" if kind == "tool_call" else "result",
                          name=item.get("tool", "MCP"), id=item.get("callId", ""),
                          text=json.dumps(item.get(field), ensure_ascii=False))
        elif kind == "error":
            report.notify("agent_io", kind="interrupted", text=item.get("message", "Harness error"))


def output_tail(path):
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 65536))
        return stream.read().decode("utf-8", errors="replace")


def terminal_reason(name, raw, stderr, code):
    """Read Pi's last complete message, even when it exceeds the diagnostic tail."""
    if name == "pi":
        last = None
        with raw.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(item, dict) and item.get("type") in ("message_end", "turn_end"):
                    msg = item.get("message")
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        last = msg
        if last and last.get("stopReason") == "length":
            usage = last.get("usage")
            count = usage.get("output") if isinstance(usage, dict) else None
            suffix = f"（本次输出 {count} 个词元）" if type(count) is int else ""
            return f"Pi 收到 API 的长度终止信号（finish_reason=length）{suffix}。请对照本轮请求的实际输出额度与上下文窗口。"
    return exit_reason(name, output_tail(raw), stderr, code)


def exit_reason(name, stdout, stderr, code):
    lines = stdout.splitlines()
    # The final structured event can include a provider error even with empty stderr.
    for line in reversed(lines):
        if name == "dataelf":
            if diagnostic_text(line).startswith("Error:"):
                return stdout[stdout.rfind(line):].strip()
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "error" and event.get("message"):
            return str(event["message"])
        if name == "deepseekharness" and event.get("type") == "final":
            reason = event.get("reason") or {}
            error = reason.get("error") if isinstance(reason, dict) else None
            if isinstance(error, dict) and error.get("message"):
                return ": ".join(str(v) for v in (error.get("code"), error["message"]) if v)
        if name == "pi" and event.get("type") == "message_end":
            msg = event.get("message") or {}
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                if msg.get("stopReason") in {"error", "aborted"} and msg.get("errorMessage"):
                    return msg["errorMessage"]
                break
    if code == 0:
        return ""
    stderr = diagnostic_text(stderr)
    for line in reversed(stderr.splitlines()):
        if line.startswith("dsh: "):
            return line.removeprefix("dsh: ")
    if stderr:
        return "\n".join(stderr.splitlines()[-12:])
    # A bounded Pi tail may start mid-JSON, including private transcript text.
    # Other CLIs occasionally write plain startup errors on stdout.
    if name != "pi":
        for line in reversed(lines):
            if line.strip() and not line.lstrip().startswith(("{", "[")):
                return line.strip()
    if code < 0:
        return f"进程收到信号 {-code}。"
    return f"进程退出码为 {code}，智能体未输出错误详情。"
