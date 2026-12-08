# 端到端研究

每个市场各设 1 日和 5 日预测，每种期限各设三级，共 12 题。中美股票池分别使用当日沪深 300 与中证 500 成分的并集、标普 500 成分。每题展开三轮独立研究，每轮训练两年、验证半年、隐藏测试一个季度。按时点授权的历史行情包含开、高、低、收、成交量和 VWAP。

| 难度 | 额外输入 | 研究起点 |
|---|---|---|
| 初级 | Alpha158 全部列 | 在 CPU 沙箱运行 `runpy.run_path('/data/baseline/train.py',run_name='__main__')` 可生成含拟合权重的完整提交 |
| 中级 | Alpha158 全部列 | 自行构造因子、训练模型、实现配仓 |
| 高级 | 六列基础行情 | 自行完成特征工程、训练与配仓 |

Pi 启动时从当前模型服务查询其总上下文窗口。服务未公布、查询失败或协议不支持时，使用 `harnesses.pi.context_window`（默认 262,144）；该字段为空时沿用 Pi 模型注册表的值。单次输出由 `max_tokens` 单独设置。启动事件 `pi_context_window` 记录实际窗口和来源（`api` 或 `fallback`）。长轨迹中可按请求序号关联 `events.jsonl` 的 `pi_request_budget` 与 `pi_response_usage`，查看实际发送的额度和回复用量。压缩开始和结束由 `pi_compaction_start`、`pi_compaction_end` 记录，结束事件给出压缩是否成功及 Pi 是否设置自动重试。

完整提交包括 `factors.json`、`model/predict.py` 及其所需的模型文件、`portfolio/strategy.py`。因子由表达式引擎求值。每天收盘后，`predict(history, as_of, symbols)` 获得最近 60 个交易日内当时可见的成分股记录，以及与训练口径相同的输入列和提交的因子列。返回当日每只成分股的有限预测收益。组合函数 `compute_weights(as_of_date, history, portfolio, constraints, signals)` 接收逐股预测，返回下次开盘的目标权重。配仓历史从首个决策日前最多 59 个交易日开始，之后逐日追加。两种期限都可每日调仓。

5 日标签从次日开盘计至第六个交易日开盘。一季最后六个决策日期没有完整标签；最后一次可执行的决策在倒数第三个交易日收盘作出，倒数第二个交易日开盘成交，最后一个开盘结算。模型仍须覆盖其中四个能调仓、没有到期标签的日期。这些日期的交易影响主分。

三档共享 10 次试评，可试因子、预测、配仓或整包。单独试评配仓时接收本轮训练的共同岭回归预测。每个隐藏季度从同一现金账户分别回放四种组合。下表的键依次标记预测来源和配仓来源。

| 结果字段 | 预测 | 配仓 |
|---|---|---|
| `reference_reference` | 全池岭回归 | 预测前 10% 等权，按限额调仓 |
| `candidate_reference` | 提交模型 | 固定配仓 |
| `reference_candidate` | 全池岭回归 | 提交策略 |
| `candidate_candidate` | 提交模型 | 提交策略 |

如果候选配仓只在换入参考预测后产生非法目标权重，该次对照记为无效，完整提交保留自己的得分。

每季主分为完整提交的 `252 × (日净收益均值 − 2 × 日净收益样本方差)`。三季等权平均。现金零利率。单股权重上限 5%，每日双边目标换手上限 40%，单边滑点 5 个基点，单股成交量上限为前 20 日日均股数的 2.5%。费率以任务配置为准。辅助结果含净收益、相对全池等权净收益、回撤、换手、手续费、滑点、因子覆盖和预测 RankIC。

在开发机仓库根目录，使用项目 Python 环境和当前快照配置，可复现一个滚动窗口：

```sh
python -m unittest discover -s tests -p test_end_to_end_graded.py
python scripts/end_to_end_acceptance.py tasks/end_to_end/us_5d_hard.yaml 1 runs/e2e-acceptance --config run.yaml --replay
```

机械验收会检查逐日预测与成分股完全对应，并读成交账本核对 5 日题季末的真实成交。可选的 `QUANT_BENCH_END_TO_END_CACHE` 缓存评分端的 Alpha158 面板；缓存键绑定快照、市场、股票池、区间、因子库与实现。冻结复评使用同一模型包、镜像摘要与快照。

