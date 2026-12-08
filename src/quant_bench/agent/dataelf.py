import json

from quant_bench.report import fingerprint
from quant_bench.trace import TOOLS, request_summary, request_tag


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
