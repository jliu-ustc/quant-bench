"""Read the terminal error from a native harness, without forwarding its model transcript."""
import json

from quant_bench.diagnostics import diagnostic_text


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
