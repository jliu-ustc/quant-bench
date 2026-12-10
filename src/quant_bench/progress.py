"""Terminal progress and private operator logging for the run CLI."""
import logging
import os
import re
import threading
import time
import traceback

from .contracts import FACTOR_IR_STD_ATOL
from .report import redact, secret_values
from .report import RunLogExists


COLORS = {"DEBUG": 36, "INFO": 36, "WARNING": 33, "ERROR": 31, "CRITICAL": 31}
SCREENING = {"validation": "验证复核", "admission": "入库评估"}
PERIODS = {"train": "训练期（1/3）", "validation": "验证期（2/3）", "test": "测试期（3/3，尚未评分）"}
RESEARCH = {"get_financial_statements": "查询已披露财报", "run_python": "运行研究代码", "get_market_bars": "查询行情", "compute_result": "计算研究结果",
            "aggregate_result": "汇总研究结果", "search_papers": "检索论文", "read_document": "读取研究资料",
            "search_news": "检索新闻和公告", "browse_code": "查阅代码", "summarize_market_bars": "统计行情",
            "get_trading_calendar": "查询交易日历", "get_universe_members": "查询指数成分", "get_symbol_meta": "查询证券信息"}
DIALOGUE_LABELS = {"system": "系统提示", "tools": "工具定义", "user": "任务输入", "assistant": "模型回复",
                   "call": "工具参数", "result": "工具返回", "error": "工具错误", "interrupted": "模型中断"}


def format_record(level, stage, message, *, stamp=None, color=False):
    stamp = stamp or time.strftime("%m/%d/%y %H:%M:%S")
    label = f"\033[{COLORS.get(level, 36)}m{level}\033[0m" if color else level
    prefix = f"[{stamp}] {label} [{stage}] "
    return "\n".join(prefix + line for line in str(message).splitlines() or [""])


def tool_stage(tool):
    return {"trial": "试评", "submit_final": "提交", "run_python": "研究"}.get(tool, "接口")


class DependencyLogs(logging.Handler):
    """Route Python dependency logs through the CLI for the duration of the run."""
    def __init__(self, progress):
        super().__init__()
        self.progress = progress

    def emit(self, record):
        level = record.levelname
        mcp = record.name.startswith("mcp.")
        if mcp and record.name == "mcp.server.mcpserver.server" and str(record.msg).startswith("Tool %r "):
            if level == "INFO":
                level = "WARNING"  # The SDK logs schema rejections and unknown tools at INFO.
        with self.progress.lock:
            if self.progress.stopped.is_set():
                return
            stage = "接口" if mcp else self.progress.label
            self.progress._line(stage, record.getMessage(), level)
            if record.exc_info and self.progress.log is not None:
                traceback.print_exception(*record.exc_info, file=self.progress.log)
                self.progress.log.flush()


class PrivateLog:
    def __init__(self, stream, redact):
        self.stream, self.redact = stream, redact

    def write(self, text):
        return self.stream.write(self.redact(text))

    def flush(self):
        self.stream.flush()

    def close(self):
        self.stream.close()


class TerminalProgress:
    def __init__(self, stream, *, clock=time.monotonic, interval=15):
        self.stream = stream
        self.log = None
        self.color = stream.isatty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        self.clock, self.interval = clock, interval
        self.since = self.last = clock()
        self.label, self.activity = "初始化", "加载评测任务"
        self.agent = "DataElf"
        self.secrets = secret_values()
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.handler = DependencyLogs(self)
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def redact(self, text):
        return redact(text, self.secrets)

    def __enter__(self):
        root, mcp = logging.getLogger(), logging.getLogger("mcp")
        self.previous_handlers, self.previous_mcp_level = root.handlers[:], mcp.level
        root.handlers[:] = [self.handler]
        mcp.setLevel(logging.INFO)
        self._line(self.label, self.activity)
        self.thread.start()
        return self

    def __exit__(self, kind, exc, tb):
        self.stopped.set()
        self.thread.join()
        logging.getLogger().handlers[:] = self.previous_handlers
        logging.getLogger("mcp").setLevel(self.previous_mcp_level)
        self.handler.close()
        with self.lock:
            try:
                if kind and not issubclass(kind, SystemExit):
                    message = "用户中断" if issubclass(kind, KeyboardInterrupt) else f"{kind.__name__}: {exc}"
                    self._line(self.label, message, "ERROR")
                    if self.log is not None:
                        traceback.print_exception(kind, exc, tb, file=self.log)
            finally:
                if self.log is not None:
                    self.log.close()

    def open_run_log(self, run_path):
        directory = run_path.parent.parent / "logs"
        directory.mkdir(mode=0o700, exist_ok=True)
        path = directory / f"{run_path.name}.log"
        with self.lock:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError as exc:
                raise RunLogExists(path) from exc
            self.log = PrivateLog(os.fdopen(fd, "w", encoding="utf-8", errors="backslashreplace"), self.redact)
            self._line("初始化", f"运行日志：{path}")
            self._line("初始化", f"结果目录：{run_path}")
        return path

    def _line(self, label, message, level="INFO"):
        self.last = self.clock()
        stamp = time.strftime("%m/%d/%y %H:%M:%S")
        message = self.redact(str(message))
        if self.log is not None:
            print(format_record(level, label, message, stamp=stamp), file=self.log, flush=True)
        try:
            print(format_record(level, label, message, stamp=stamp, color=self.color), file=self.stream, flush=True)
        except OSError:
            pass  # Losing the operator's stderr must not affect scoring.

    def _private(self, level, stage, title, body=None):
        if self.log is not None:
            print(format_record(level, stage, title), file=self.log)
            if body is not None:
                print(body, file=self.log)
            self.log.flush()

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
                         "tool_call", "python_source", "aktools_error", "scoring_error", "agent_io", "screening",
                         "screening_error", "transport_error", "pi_tool_error"}:
            return
        with self.lock:
            if self.stopped.is_set():
                return
            if event == "agent_io":
                if self.log is not None:
                    kind = info["kind"]
                    header = f"[{DIALOGUE_LABELS[kind]}]"
                    if "name" in info:
                        header += f" {info['name']} id={info['id']}"
                    stage = "接口" if kind in {"call", "result", "error"} else "Agent"
                    level = "WARNING" if kind in {"error", "interrupted"} else "DEBUG"
                    self._private(level, stage, header, "    " + info["text"].replace("\n", "\n    "))
            elif event == "tool_call":
                self._private("DEBUG", "接口", f"[工具] call={info['call']:d} {info['tool']}")
            elif event == "transport_error":
                self._line("接口", info["reason"], "WARNING")
            elif event == "pi_tool_error" and info["reason"] in {"invalid tool arguments", "unknown tool"}:
                self._line("接口", f"Pi 拒绝工具调用 {info['tool']}：{info['reason']}", "WARNING")
            elif event == "aktools_error":
                self._private("ERROR", "接口", f"[AKTools 错误原文] {info['interface']} offset={info['offset']:d}",
                              info["detail"] or "（MCP 未返回文本）")
            elif event == "python_source":
                self._private("DEBUG", "研究", "执行 Python 源码", info["block"].rstrip("\n"))
            elif event == "partition":
                self._stage("数据准备", "加载并校验行情：" + PERIODS[info["period"]])
            elif event == "image":
                self._stage("环境检查", "检查研究容器镜像")
            elif event == "launch":
                self._stage("Agent", f"正在启动 {self.agent}")
            elif event == "started":
                self._stage("Agent", f"{self.agent} 已启动，等待工具调用或进程退出")
            elif event == "exited":
                self._stage("收尾", f"{self.agent} 进程已结束（退出码 {info['code']:d}），正在整理运行记录")
            elif event == "research_setup":
                self._stage("研究", "准备训练表和离线研究容器")
            elif event == "research_start" and info["tool"] in RESEARCH:
                self._stage(tool_stage(info["tool"]), RESEARCH[info["tool"]])
            elif event == "validating":
                self._stage("试评", f"正在验证候选 {info['candidate']:d}")
            elif event == "trial":
                ok = info["status"] == "ok"
                message = f"候选 {info['candidate']:d} " + ("已评分" if ok else "无效") + f"，剩余 {info['remaining']:d} 次试评"
                if not ok and info.get("error"):
                    message += f" · {info['error']}"
                self._line("试评", message, "INFO" if ok else "WARNING")
            elif event == "frozen":
                n = info.get("candidate")
                self._stage("提交", f"已冻结候选 {n:d}" if type(n) is int else "已冻结最终提交")
            elif event == "tool_result":
                if info.get("replay"):
                    return
                tool = info.get("tool", "<unknown>")
                status = info["status"]
                if status in {"execution_error", "request_error", "internal_error", "data_unavailable", "invalid_candidate"}:
                    reason = info.get("reason") or "没有更具体的错误信息"
                    if type(info.get("exit_code")) is int:
                        reason = f"Python 进程退出码 {info['exit_code']:d}"
                    stage = tool_stage(tool)
                    if reason == "run closed":
                        stage = "接口"
                        if info.get("frozen"):
                            reason += "（最终提交已冻结）"
                    level = "WARNING" if status in {"request_error", "invalid_candidate"} else "ERROR"
                    if status != "invalid_candidate" or tool != "trial":  # Already logged by the trial event.
                        self._line(stage, f"工具未成功：call={info['call']:d} {tool} [{status}] {reason}", level)
                    failure = info.get("failure")
                    if self.log is not None and failure:
                        detail = "".join(traceback.format_exception(failure)) if isinstance(failure, BaseException) else str(failure)
                        if info.get("truncated"):
                            detail += "\n[Python 输出已截断]"
                        self._private(level, stage, f"call={info['call']:d} 异常详情", detail.rstrip())
                if self.label in {"研究", "接口", "试评"}:
                    self._stage("Agent", "等待后续工具调用或进程退出")
            elif event == "screening":
                self._stage(SCREENING[info["stage"]], "正在评估冻结的因子")
            elif event == "screening_error":
                failure = info["failure"]
                self._line(SCREENING[info["stage"]], f"本段评估失败：{type(failure).__name__}: {failure}", "ERROR")
            elif event == "scoring_error":
                if self.log is not None:
                    self._private("ERROR", "隐藏回测", "评分异常详情", "".join(traceback.format_exception(info["failure"])).rstrip())
            elif event == "hidden":
                self._stage("隐藏回测", "正在测试冻结的候选")
            elif event == "finished":
                self.stopped.set()  # No heartbeat after the terminal outcome.
                status = info["status"]
                if info.get("agent_error"):
                    self._line("Agent", info["agent_error"], "ERROR")
                if status == "frozen":
                    self._line("提交", "答案已冻结，等待独立评分")
                    return
                if status == "scored":
                    self._line("结果", "评分结果已写入 result.json")
                    return
                if status == "no_valid_score":
                    self._line("结果", "必测区间存在无效夏普比率，已保留逐期结果，本场无有效得分", "WARNING")
                    return
                code = re.fullmatch(r"agent_exit_(-?\d+)", status)
                failure_stage = info.get("failure_stage")
                stage = {"hidden_scoring": "隐藏回测", "validation": "试评"}.get(failure_stage, self.label)
                if code or status in {"no_submission", "timeout"}:
                    stage = "Agent"
                elif failure_stage == "research":
                    stage = tool_stage(info.get("failure_tool")) if status in {"data_unavailable", "data_inconsistent"} else "Agent"
                if code:
                    reason = f"{self.agent} 退出码 {code[1]}，没有最终提交，未进入隐藏评分。"
                else:
                    reason = {"no_submission": "没有最终提交，未进入隐藏评分", "timeout": "任务超时，未进入隐藏评分",
                              "data_unavailable": "评测数据不可用", "data_inconsistent": "评测数据不一致",
                              "invalid_candidate": "最终候选无效"}.get(status, "本轮未能评分")
                    if info.get("submitted"):
                        reason = f"已提交，冻结答案已保留；隐藏评分未完成：{reason}"
                    elif info.get("failure_stage") in {"research", "validation"} and status in {"data_unavailable", "data_inconsistent"}:
                        reason = f"必需行情未恢复，尚未提交：{reason}"
                if info.get("error"):
                    reason += "\n" + self.redact(info["error"])
                self._line(stage, reason, "ERROR")


def print_score_table(result, stream, *, log_path=None, run_path=None, run_info=None):
    from rich import box
    from rich.align import Align
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    table = Table(title="评测结果", title_style="bold", box=box.ROUNDED, border_style="cyan",
                  header_style="bold cyan", highlight=False)
    table.add_column("分组", style="bold", vertical="top", overflow="fold")
    table.add_column("项目", overflow="fold")
    table.add_column("结果", overflow="fold")
    if run_info is None:
        table.add_row("运行信息", "任务", result["task_id"])
        table.add_row("", "智能体", result.get("harness", "—"))
        table.add_row("", "评分器", result["evaluator"])
        if "python_calls" in result:
            table.add_row("", "Python 执行次数", f'{result["python_calls"]}/{result["max_python_calls"]}')
        table.add_row("", "试评次数", str(result["trial_count"]))
        table.add_row("", "耗时", f"{result['seconds']:.2f} 秒")
        if result.get("usage") is not None:
            table.add_row("", "Token 用量", f"{result['usage']:,}")
        if result.get("factor_batch"):
            table.add_row("", "因子批次", result["factor_batch"])
    else:
        for index, (label, value) in enumerate(run_info):
            table.add_row("运行信息" if index == 0 else "", label, Text(str(value)))

    labels = {"incremental_ic": "增量 IC", "robust_incremental_ic": "稳健增量 IC",
              "top_5pct_return": "前 5% 毛收益", "bottom_5pct_return": "后 5% 毛收益", "long_short_return": "高低组毛收益差",
              "rank_ic": "RankIC", "rank_icir": "RankICIR", "ic": "IC", "icir": "ICIR",
              "ic_daily_std": "每日 IC 标准差", "rank_ic_daily_std": "每日 RankIC 标准差",
              "mse": "MSE", "mse_bps2": "MSE（bp²）", "rmse_bps": "RMSE（bp）", "arr": "年化收益率", "sr": "夏普比率", "cr": "卡玛比率",
              "mdd": "最大回撤", "mean_turnover": "日均换手率", "eligibility": "评分资格",
              "pairs": "有效股票日", "eligible_pairs": "应评股票日", "n_dates": "有得分的交易日",
              "valid_days": "有效交易日", "eligible_days": "可排名交易日", "sessions": "回测交易日",
              "factor_rank_turnover": "因子排名换手", "factor_rank_turnover_pairs": "换手比较日对数",
              "reasons": "资格说明", "diagnostics.ic": "诊断 IC", "diagnostics.rank_ic": "诊断 RankIC",
              "library_similarity.status": "相似度判定", "library_similarity.nearest": "最相似因子",
              "library_similarity.nearest.name": "最相似因子",
              "library_similarity.nearest.correlation": "排名相关系数",
              "library_similarity.nearest.valid_days": "相关性有效天数",
              "library_similarity.compared": "可比较因子数", "library_similarity.total": "参考因子总数",
              "library_similarity.nearest.id": "最相似因子 ID"}
    statuses = {"eligible": "合格", "ineligible": "未达标", "not_evaluable": "不可评估",
                "indeterminate": "不可判定", "ok": "可判定", "no_eligible_days": "没有可排名交易日",
                "missing_scores": "因子值缺失", "insufficient_valid_days": "有效交易日不足"}

    metrics = result.get("metrics") or {}
    ir_std = {"icir": "ic_daily_std", "rank_icir": "rank_ic_daily_std"}

    if result.get("primary_metric") == "rank_ic":
        labels["rank_ic"] = "RankIC（主指标）"

    def metric_rows(key, value):
        if key == "windows":
            for window in value:
                label = " 至 ".join(window["period"])
                for title, side in (("基线", "baseline"), ("候选", "candidate")):
                    data = window[side]
                    sr = "无有效值" if data["sr"] is None else f"{data['sr']:.6g}"
                    yield f"{label} {title}", (f"夏普 {sr}，最大回撤 {data['mdd']:.2%}，"
                                           f"日均换手 {data['mean_turnover']:.2%}，费用 {data['fees']:.2f}")
                delta = window["delta_sr"]
                yield f"{label} 增量", "无有效值" if delta is None else f"{delta:+.6g}"
            return
        if isinstance(value, dict):
            for field, item in value.items():
                if field == "mse" and "mse_bps2" in value:
                    continue
                yield from metric_rows(f"{key}.{field}", item)
            return
        if key == "rank_ic" and value is None and result.get("primary_metric") == "rank_ic" and metrics.get("valid_days") == 0:
            value = "不可评估（有效排名日为 0）"
        elif key == "reasons":
            value = "、".join(statuses.get(reason, reason) for reason in value) or "—"
        elif key in ir_std and value == 0 and ir_std[key] in metrics:
            std = metrics[ir_std[key]]
            if std is None:
                value = "0（有效日不足 2 天）"
            elif std <= FACTOR_IR_STD_ATOL:
                value = "0（跨日波动近零）"
        elif key in {"eligibility", "library_similarity.status"}:
            value = statuses.get(value, value)
        elif isinstance(value, (list, tuple)):
            value = "、".join(map(str, value)) or "—"
        if isinstance(value, float):
            value = f"{value:.2%}" if key in {"mdd", "arr", "mean_turnover"} else f"{value:.6g}"
        yield key, "—" if value is None else str(value)

    primary = result.get("primary_metric") or ("rank_ic" if "rank_ic" in metrics else "arr")
    labels.update(valid_windows="有效区间数", audit_class="诊断类别", audit_score="诊断总分", verdict_correct="判型正确", reproduced="反例复现",
                  fix_rate="错误消除率", preservation_rate="功能保留率", median_delta_sr="夏普比率增量中位数",
                  win_rate="胜出区间比例", fees="交易费用", repair_rate="修复通过率", delta_sr="夏普比率增量", baseline_sr="基线夏普比率",
                  **{"model.mse_bps2":"模型 MSE（bp²）", "model.rmse_bps":"模型 RMSE（bp）"})
    groups = {"隐藏回测": [], "参考因子": []}
    order = {key: i for i, key in enumerate(labels)}
    order[primary] = -1
    for key in metrics:
        if key == "mse" and "mse_bps2" in metrics:
            continue
        group = "参考因子" if key == "library_similarity" else "隐藏回测"
        groups[group].extend(metric_rows(key, metrics[key]))
    for group, rows in groups.items():
        if rows:
            table.add_section()
            rows.sort(key=lambda row: order.get(row[0], len(order)))
            for index, (key, value) in enumerate(rows):
                style = "bold" if key == primary else ""
                table.add_row(group if index == 0 else "", Text(labels.get(key, key), style=style), Text(value, style=style))
    if log_path is not None or run_path is not None:
        table.add_section()
        group = "文件位置"
        for label, path in (("运行日志", log_path), ("结果目录", run_path)):
            if path is not None:
                table.add_row(group, label, Text(str(path)))
                group = ""
    Console(file=stream, markup=False, highlight=False).print(Align.center(table, pad=False))
