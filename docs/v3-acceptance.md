# Quant Bench V3 验收报告

2026 年 12 月 6 日在 jiangs-dev-2 的独立重构目录验证。使用 Harbor 0.27.0、Docker 和中美两个 v2.0 快照。原项目、快照文件和资料采集进程保持原状。

## 结果

- 完整回归通过 238 项，耗时 504.9 秒，包含 Docker、真实 MCP 通信、三个原生智能体和旧任务回归。
- 确定性模型矩阵通过 60/60 场。十道题各覆盖三种原生智能体和两种模拟模型响应。30 场试评后提交，30 场直接提交。模型响应来自本地服务，行情来自冻结快照。
- 同一题六场的完整指标一致。十二场端到端任务的因子表、预测、成交和净值在同一市场内一致。独立任务和串联任务的因子 RankIC 与 RankICIR 相同，预测、目标权重、成交、净值文件逐字节一致。
- 使用 Harbor 验证器复评冻结的美股端到端提交，原始指标与复评结果一致，未调用模型。
- 使用合成行情改变后续开盘和收盘价，之前的因子、预测、成交、净值不变。验证了分段空档、末日开盘结算、两种时区、资料可见时间、停牌、涨跌停、交易费和被动超限。
- 验证 Python 调用次数、共享试评额度、单日策略和模型超时、两个同时运行的工作区隔离。第三方客户端在未提交时退出记为未提交，冻结后返回退出码 7 仍获评分。
- 在研究容器实际运行 SciPy、CVXPY 的 Clarabel、OSQP、SCS、岭回归、LightGBM、XGBoost 和 PyTorch。

## 十道验收题

下表是固定作答的验收结果。数值用来检查实现一致性，不能作为模型能力对比。

| 题目 | 通过场次 | 主指标 | 固定作答得分 |
| --- | ---: | --- | ---: |
| factor_cn_daily_001 | 6 | RankIC | 0.037375 |
| prediction_cn_daily_001 | 6 | RankIC | 0.035748 |
| portfolio_cn_daily_001 | 6 | 扣费后夏普比率 | 0.531381 |
| diagnosis_cn_daily_001 | 6 | 修复通过率 | 1.000000 |
| end_to_end_cn_daily_001 | 6 | 扣费后夏普比率 | 0.531381 |
| factor_us_daily_001 | 6 | RankIC | -0.030269 |
| prediction_us_daily_001 | 6 | RankIC | -0.016347 |
| portfolio_us_daily_001 | 6 | 扣费后夏普比率 | 0.185128 |
| diagnosis_us_daily_001 | 6 | 夏普比率增量 | -3.700703 |
| end_to_end_us_daily_001 | 6 | 扣费后夏普比率 | 0.185128 |

## 真实模型联调

三种智能体各运行一次 A 股因子题，均使用 PJLab 的 DeepSeek-V4.1-Flash。完成隐藏评分 3/3 场。未启动 60 场真实模型矩阵，未比较真实 GLM 与 DeepSeek 的优劣。

| 智能体 | 状态 | Python 调用 | 试评 | 隐藏 RankIC |
| --- | --- | ---: | ---: | ---: |
| dataelf | scored | 11 | 5 | 0.002425 |
| deepseekharness | scored | 22 | 4 | 0.002160 |
| pi | scored | 14 | 5 | 0.015200 |

## 三组对照

对同一份 A 股端到端冻结提交复评。固定因子组与固定模型组使用相同的训练期岭回归和原策略，前者使用六个经典因子，后者使用本场私有因子。等权组保留原模型，更换组合算法。仅用于检查对照流程。

| 配置 | 扣费后夏普比率 |
| --- | ---: |
| 原提交 | 0.531381 |
| 固定因子 | -0.161336 |
| 固定模型 | 1.148735 |
| 等权策略 | 2.066605 |

## 复现

从仓库根目录执行以下命令。模拟矩阵不会向真实模型服务发送推理请求。

```bash
QUANT_BENCH_DOCKER_TESTS=1 QUANT_BENCH_HARNESS_TESTS=1 python -m unittest discover -s tests -v
python tests/harbor_matrix.py my-verification --concurrency 4
quant-bench harbor summarize runs/my-verification --format table
```

服务器私有记录保存在 `runs/v3-acceptance/`。`verified-60/` 是最终模拟验收，`live-3/` 是真实模型联调，`external-2/` 检验第三方客户端退出行为，`controls/` 保存三组对照，`replay-us/` 记录美股端到端复评，`summary.json` 和 `unittest.log` 分别记录矩阵汇总和完整测试结果。开发中曾发现独立示例沿用停牌前报价以及计算精度不一致，已在模拟作答中统一为当天有效报价和 Qlib 单精度，保留正常交易摩擦。
