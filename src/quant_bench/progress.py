"""Operator-only progress for the run CLI. Never render arbitrary event payloads."""
import os
import re
import threading
import time
import traceback


COLORS = {"初始化": 36, "数据准备": 36, "环境检查": 36, "Agent": 34, "研究": 34,
          "试评": 35, "隐藏评分": 35, "试评完成": 32, "已冻结": 32, "完成": 32,
          "提示": 33, "失败": 31}
PERIODS = {"train": "训练期（1/3）", "validation": "验证期（2/3）", "test": "测试期（3/3，尚未评分）"}
RESEARCH = {"run_python": "运行研究代码", "get_data": "查询行情", "compute_result": "计算研究结果",
            "aggregate_result": "汇总研究结果", "search_research": "检索研究资料", "read_research": "读取研究资料"}
# Only exact, public DataElf diagnostics. A regex match in agent.log alone is not safe to echo.
DIAGNOSTICS = {"PI_BINARY_NOT_FOUND", "PI_EVENT_PARSE_ERROR", "PI_MODEL_ERROR", "PI_PROCESS_TIMEOUT",
               "PI_PROMPT_MISSING", "FINANCE_DB_MISSING", "FINANCE_FILE_DEPS_MISSING", "FINANCE_SOURCE_MISSING"}


class TerminalProgress:
    def __init__(self, stream, *, clock=time.monotonic, interval=15):
        self.stream = stream
        self.log = None
        self.color = stream.isatty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        self.clock, self.interval = clock, interval
        self.start = self.since = self.last = clock()
        self.label, self.activity = "初始化", "加载评测任务"
        self.codes = []
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def __enter__(self):
        self._line(self.label, self.activity)
        self.thread.start()
        return self

    def __exit__(self, kind, exc, tb):
        self.stopped.set()
        self.thread.join()
        with self.lock:
            try:
                if kind and not issubclass(kind, SystemExit):
                    message = "用户中断" if issubclass(kind, KeyboardInterrupt) else "发生错误"
                    self._line("失败", f"{self.label}：{self.activity} · {message}")
            finally:
                if self.log is not None:
                    self.log.close()

    def open_run_log(self, run_path):
        directory = run_path.parent.parent / "logs"
        directory.mkdir(mode=0o700, exist_ok=True)
        path = directory / f"{run_path.name}.log"
        with self.lock:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            self.log = os.fdopen(fd, "w", encoding="utf-8")
            self._line("初始化", f"运行日志：{path}")

    def _line(self, label, message):
        now = self.last = self.clock()
        elapsed = int(now - self.start)
        stamp = f"[{elapsed // 60:02}:{elapsed % 60:02}]"
        tag = f"[{label}]"
        if self.log is not None:
            print(stamp, tag, message, file=self.log, flush=True)
        if self.color:
            tag = f"\033[{COLORS[label]}m{tag}\033[0m"
        try:
            print(stamp, tag, message, file=self.stream, flush=True)
        except OSError:
            pass  # Losing the operator's stderr must not affect scoring.

    def _stage(self, label, activity):
        self.label, self.activity, self.since = label, activity, self.clock()
        self._line(label, activity)

    def _heartbeat(self):
        while not self.stopped.wait(min(1, self.interval)):
            self._tick()

    def _tick(self):
        with self.lock:
            now = self.clock()
            if not self.stopped.is_set() and now - self.last >= self.interval:
                self._line(self.label, f"{self.activity} · 本阶段已用 {int(now - self.since)} 秒")

    def __call__(self, event, **info):
        # 'source' and other persisted events are not terminal progress.
        if event not in {"partition", "image", "launch", "started", "exited", "agent_error", "research_start",
                         "research_setup", "validating", "trial", "frozen", "tool_result", "hidden", "finished",
                         "tool_call", "python_source", "aktools_error", "scoring_error"}:
            return
        with self.lock:
            if self.stopped.is_set():
                return
            if event == "tool_call":
                if self.log is not None:
                    print(f"[工具] call={info['call']:d} {info['tool']}", file=self.log, flush=True)
            elif event == "aktools_error":
                if self.log is not None:
                    print(f"[AKTools 错误原文] {info['interface']} offset={info['offset']:d}",
                          info['detail'] or "（MCP 未返回文本）", sep="\n", file=self.log, flush=True)
            elif event == "python_source":
                if self.log is not None:
                    print(info["block"], end="", file=self.log, flush=True)
            elif event == "partition":
                self._stage("数据准备", "加载并校验行情：" + PERIODS[info["period"]])
            elif event == "image":
                self._stage("环境检查", "检查研究容器镜像")
            elif event == "launch":
                self._stage("Agent", "正在启动 DataElf")
            elif event == "started":
                self._stage("Agent", "DataElf 已启动，等待工具调用或进程退出")
            elif event == "exited":
                self._stage("Agent", f"DataElf 进程已结束（退出码 {info['code']:d}），正在整理运行记录")
            elif event == "agent_error":
                self.codes = sorted(DIAGNOSTICS.intersection(info["codes"]))
            elif event == "research_setup":
                self._stage("研究", "准备训练表和离线研究容器")
            elif event == "research_start" and info["tool"] in RESEARCH:
                self._stage("研究", RESEARCH[info["tool"]])
            elif event == "validating":
                self._stage("试评", f"正在验证候选 {info['candidate']:d}")
            elif event == "trial":
                ok = info["status"] == "ok"
                self._line("试评完成" if ok else "提示", f"候选 {info['candidate']:d} "
                           + ("已评分" if ok else "无效") + f"，剩余 {info['remaining']:d} 次试评")
            elif event == "frozen":
                n = info.get("candidate")
                self._line("已冻结", f"已选定候选 {n:d}" if type(n) is int else "已冻结最终提交")
            elif event == "tool_result":
                if info.get("replay"):
                    return
                if info["status"] in {"execution_error", "request_error", "internal_error", "data_unavailable", "invalid_candidate"}:
                    reason = info.get("reason") or "没有更具体的错误信息"
                    if type(info.get("exit_code")) is int:
                        reason = f"Python 进程退出码 {info['exit_code']:d}"
                    self._line("提示", f"工具未成功：call={info['call']:d} {info.get('tool', '<unknown>')} "
                               f"[{info['status']}] {reason}")
                    failure = info.get("failure")
                    if self.log is not None and failure:
                        if isinstance(failure, BaseException):
                            traceback.print_exception(failure, file=self.log)
                        else:
                            print(failure, file=self.log)
                        if info.get("truncated"):
                            print("[Python 输出已截断]", file=self.log)
                        self.log.flush()
                if self.label in {"研究", "试评"}:
                    self._stage("Agent", "等待后续工具调用或进程退出")
            elif event == "scoring_error":
                if self.log is not None:
                    traceback.print_exception(info["failure"], file=self.log)
                    self.log.flush()
            elif event == "hidden":
                self._stage("隐藏评分", "正在测试冻结的候选")
            elif event == "finished":
                self.stopped.set()  # No heartbeat after the terminal outcome.
                status = info["status"]
                if status == "scored":
                    self._line("完成", "评分结果已写入 result.json")
                    return
                code = re.fullmatch(r"agent_exit_(-?\d+)", status)
                if code:
                    reason = f"DataElf 退出码 {code[1]}；没有最终提交，未进入隐藏评分。"
                    reason += "诊断码：" + ", ".join(self.codes) if self.codes else "未记录更具体的原因。"
                else:
                    reason = {"no_submission": "没有最终提交，未进入隐藏评分", "timeout": "任务超时，未进入隐藏评分",
                              "data_unavailable": "评测数据不可用", "data_inconsistent": "评测数据不一致",
                              "invalid_candidate": "最终候选无效"}.get(status, "本轮未能评分")
                    if info.get("submitted"):
                        reason = f"已提交，冻结答案已保留；隐藏评分未完成：{reason}"
                    elif info.get("failure_stage") in {"research", "validation"} and status in {"data_unavailable", "data_inconsistent"}:
                        reason = f"必需行情未恢复，尚未提交：{reason}"
                    reason = f"{self.label}：{reason}"
                self._line("失败", reason)
