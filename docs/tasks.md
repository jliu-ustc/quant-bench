# 题目编写指南

四类版本 2 研究任务默认按季度展开。参见[滚动前推回测](walk-forward.md)中的时间表、运行预算、固定模式和复评命令。

正式分级题放在 `tasks/<类型>/<文件名>.yaml`。演示和历史题放在 `examples/<类型>/`。可从示例目录复制模板。两个目录中的题目共用同一套编号，`id` 必须全局唯一。从仓库根目录执行 `quant-bench harbor prepare`，将 YAML 和生成的 `harbor/tasks/<id>/` 一起发布。此命令不会改写实验矩阵。矩阵的 `tasks` 逐项列出题包目录，不会自动遍历题库。

端到端分级题的数据、提交目录、替换回放和季度末成交口径见[端到端研究](end-to-end.md)。

## 数据和权限

每题指定市场、股票池、训练、验证和隐藏日期。`cn` 配 `after_close_Asia/Shanghai`，`us` 配 `after_close_America/New_York`。从各自快照读取交易日。三个区间严格按时序分开，滚动特征跨空档使用完整历史，收益标签只在各区间内部生成。

版本 2 的 `universe` 可写快照里的指数名。比如 `universe: csi300`、`universe: csi500`、`universe: csi300+csi500` 或 `universe: sp500`。加号表示逐日取并集并去重。显式股票列表仍表示固定篮子。指数题需要对应市场的冻结快照及连续的成分记录。现有沪深两指数的并集只覆盖当日指数成分，不能代表全部 A 股。

训练文件和逐日推理输入只包含股票在指数内的行情行。评分器计算滚动公式时使用截至当天的连续历史，包括调入前的行情。收益标签按任务配置的持有期 h 计算，从 T+1 开盘到 T+1+h 开盘，使用 T 日成员。每个分区末尾 h+1 个交易日不生成标签。分级模型开发和版本化因子挖掘题可选 1 或 5，示例预测题和端到端题使用 1。训练、验证、隐藏评分和固定模型对照共享这一口径。题面仅公布指数名，不提前公布后续调样名单。

组合策略只能给当日 `portfolio["weights"]` 中的股票分配目标权重。调出日开盘取消买单，按正常停牌、价格限制、费用规则尝试清仓。强制卖出计入实际换手，不占策略主动换手额度。无法成交的持仓保留在净值和 `portfolio["exit_weights"]` 中，在后续可交易开盘重试。没有报价时沿用最近有效估值，期末未卖出的调出持仓金额单列在 `unliquidated_exits`。快照未提供的并购换股或现金结算不作假设。

示例题均允许在训练期查行情、运行 Python、检索资料和查看历史代码。通过 `research_sources` 选择资料来源，省略时使用默认列表，空列表关闭全部资料工具。可检索内容取决于本地资料和网关配置。行情快照不会自动提供该市场的新闻或文件。显式指定 `as_of` 时只开放对应市场前一自然日结束前可见的资料。模型只能使用本场 MCP 工具，不能读取验证、隐藏或其他场次的文件。

`factor_library_path` 是相对 YAML 的完整 JSON 快照路径。省略后不加载公共库。用于因子题时提供参考公式和相似度。用于预测题时默认只给因子列，加 `prediction_inputs: mixed` 同时提供量价。诊断及端到端可选初始库会和行情一起提供。筛选截止日不得晚于训练期末。端到端私有因子不会参与公共库发布。

## 默认预算

| YAML 字段 | 独立任务 | 端到端 |
| --- | ---: | ---: |
| `timeout_seconds` | 8000（盲诊和旧纠错题 5000） | 10000 |
| `max_python_calls` | 30 | 60 |
| `max_trials` | 5 | 10 |
| `model_step_seconds` | 30 | 30 |
| `strategy_step_seconds` | 15 | 15 |
| `grading_seconds` | 600 | 1200 |

可选字段 `python_call_timeout_seconds` 为单次 `run_python` 设置正整数秒数。第二版任务默认每次 300 秒。旧版冻结提交按归档配置复评。实际执行时间取两种预算的较小值。超时会结束本次脚本并扣除一次调用，响应中的 `timed_out`、`remaining_seconds` 和 `remaining_python_calls` 可用于安排后续研究。研究容器和已写入 `/work` 的文件保留。

时间单位为秒。`max_trials: 0` 允许只提交。每次执行脚本计一次，包括脚本报错。重复请求使用相同的请求编号和参数时，复用结果。研究容器只有训练表和题目给出的公开材料，工作目录为 `/work`。每次试评和正式评分会重新创建隔离容器。

## 提交和评分

**因子挖掘**使用 `trial(source=...)` 和 `submit_final(source=...)`。支持的 Qlib 运算符随题面发布，单个表达式上限为 512 字符。初级题按每日横截面 Spearman 相关系数取均值。中高级题按[因子挖掘规则](factor-mining.md)计算增量 IC 或稳健增量 IC，要求全市场日均残差方差占比至少为 5%。排名并列时取平均名次。

逐日执行 `predict`、`compute_weights` 和 `rebalance_fraction` 时，容器首次接收截至决策日的历史，之后只接收新到的行。容器缓存按交易日和股票排列的历史表，每次交给策略一份深拷贝。修改这一份表不会改变下一次调用收到的历史。需要跨日保存的状态由提交程序自行维护。即使没有新增行情，策略收到的仍是完整历史的独立副本。

**模型开发**把 `predict.py` 及必要文件存入 `submission/`。训练表为 `/data/train/bars.csv` 或 `/data/train/features.csv`。推理时调用 `predict(history, as_of, symbols)`，返回每只股票的有限小数收益。训练目标可自选，评分标签为 `open(T+h+1) / open(T+1) - 1`。旧题 h=1，[分级预测](gpu-prediction.md) 支持 h=1 或 5。两次开盘价都用后复权口径。报告包括 RankIC、RankICIR、MSE（bp²）和 RMSE（bp）。原始 MSE 保留在 JSON 中，显示值为原值乘以一亿，RMSE 为原值开方后乘以一万。预测记录保存在 `signals.parquet`，包含 `date, symbol, pred_return`。

**组合优化**提交 `strategy.py` 及所需文件。正式分级题使用 `allocation_rules.rule: allocation-utility-v2`，在 `portfolio` 中显式指定 `slippage_bps`、`volume_lookback` 和 `max_volume_fraction`。题目按日提供全池预测，允许自行计算信号、训练模型或直接优化权重。高级题须同时配置每日跟踪误差上限与季度累计额度。[分级组合接口与评分](portfolio.md)

```python
def compute_weights(as_of_date, history, portfolio, constraints, signals=None):
    weights = portfolio["weights"]
    target = min(1 / len(weights), constraints["max_weight"])
    gap = sum(abs(target - w) for w in weights.values())
    step = min(1, constraints["max_turnover"] / gap) if gap else 1
    return {s: w + step * (target - w) for s, w in weights.items()}
```

每日传入截至 T 日收盘的历史表、现金、净值、实际权重和上次成交净额。`signals` 在独立题中是 `None`。未提及的股票目标权重为零。总权重不得超过一，允许留现金。主动换手按目标与收盘实际权重的绝对差之和判断。禁止主动超限，漂移超限时允许维持或减少。T+1 开盘先卖后买，现金不足时按比例买入。停牌不成交，A 股涨停不买、跌停不卖，美股关闭涨跌停限制。按实际成交额扣费并更新持仓。最后两日没有新决策，最后一个开盘价用于结算。`trades.parquet` 和 `nav.parquet` 分别记录目标、成交和开盘净值。

**策略诊断**新增盲诊和受限调仓，具体接口、计分和验收见[策略诊断指南](diagnosis.md)。以下为原演示题的兼容规则。

原诊断题在 YAML 的 `baseline` 和 `public_log` 提供代码及日志。研究时只读挂载到 `/data/baseline/strategy.py` 和 `/data/baseline/training.log`。`diagnosis: repair` 显式绑定 `diagnosis_rules.rule: equal-weight-v1`，检查按共同步长向等权目标调仓，隐藏测试只在正式评分执行。`diagnosis: improve` 用相同市场数据和费用重跑初始策略，按新旧夏普比率之差评分。本版两道诊断题默认只开放组合试评。其他诊断题可设置 `diagnosis_trials: [factor, prediction, portfolio]`，按需选择其中几项。分别提供因子表达式、推理包或策略包，共用一次试评计数器，只有策略包能作为最终答案。

**端到端研究**必须同时提供下列三个组件。下游可自主决定使用哪些输入。

```text
submission/
  factors.json
  model/predict.py
  portfolio/strategy.py
```

```json
{"factors": [{"name": "intraday", "source": "$close / $open - 1"}]}
```

验证时 `trial(bundle_dir="submission", stage="factor")` 只检查因子。`prediction` 计算因子并测试模型，`portfolio` 单测策略且不提供预测，`full` 执行整条链路。共享试评预算，每次计一次。模型收到按日可见的私有因子列，策略收到当天预测字典，评分器不接受预填的历史预测文件。每个阶段使用自己的只读目录。因子、预测和交易记录仅供评分方保存，榜单只取扣费后夏普比率。

所有包都可使用 `submit_final(bundle_dir="submission")` 直接冻结，或用 `submit_final(candidate=N)` 选择完整试评成功的版本。仅做部分试评的候选不能按编号冻结。每包上限 32 MiB 和 1024 个条目。

## English quick reference

Copy a daily YAML from the appropriate task folder, assign a unique ID and edit the dates, universe, objective, sources and budgets. Paths to factor snapshots resolve relative to the YAML. Run `quant-bench harbor prepare` and publish the generated package with the source YAML. Add the package to the matrix explicitly. Every package contains the full English contract, including entry points and submission examples. The verifier records component diagnostics and uses only the configured primary metric for ranking.
