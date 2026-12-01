"""Read the terminal error from a native harness, without forwarding its model transcript."""
import json

from quant_bench.diagnostics import diagnostic_text


def output_tail(path):
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 65536))
        return stream.read().decode("utf-8", errors="replace")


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
    # CLI startup failures occasionally write plain text on stdout.
    for line in reversed(lines):
        if line.strip() and not line.lstrip().startswith(("{", "[")):
            return line.strip()
    if code < 0:
        return f"进程收到信号 {-code}。"
    return f"进程退出码为 {code}，智能体未输出错误详情。"
