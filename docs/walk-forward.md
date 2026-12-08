# 滚动前推回测

版本 2 的因子挖掘、收益预测、组合优化和端到端研究默认独立研究三次。策略诊断、旧版任务和带入库期的任务保留原时间表。每轮使用原题的市场、股票池、预测周期、费用和试评次数。独立预算意味着完整三轮最多可用单轮三倍的研究时间和试评次数，比较成本时应累计各轮实际用量。

## 时间安排

以原题测试起始月为锚点，每轮使用之前连续 24 个月训练、6 个月验证和随后 3 个月隐藏测试，向前移动 3 个月。现有题目时间如下。

| 轮次 | 训练期 | 验证期 | 隐藏期 |
| --- | --- | --- | --- |
| 1 | 2023 年 1 月至 2024 年 12 月 | 2025 年 1 至 6 月 | 2025 年第三季度 |
| 2 | 2023 年 4 月至 2025 年 3 月 | 2025 年 4 至 9 月 | 2025 年第四季度 |
| 3 | 2023 年 7 月至 2025 年 6 月 | 2025 年 7 至 12 月 | 2026 年第一季度 |

每轮使用独立智能体进程、工作目录、训练表、试评预算和冻结记录。组合从初始资金重新开始。研究端只能直接查看当轮训练区间。当季结束后，历史行情可以按日历进入后续验证期。框架不向下一轮传递上一轮的提交、隐藏得分和日志。滚动因子可用决策时已有的行情，收益标签两端必须落在同一分区，分区末尾 h+1 个交易日没有可用标签。

困难因子题的参考库用 2023 至 2024 年在指数据重新筛选，25 个因子在三轮中固定。执行 `python scripts/factor_screen.py --walk-forward` 可在新工作区重新生成 `factor-library/research/mining-wfo-v1.json`，已有文件不会被覆盖。自定义参考库由任务加载器检查筛选截止日。原始固定题仍使用原库。

## 总分

每个季度权重为三分之一。因子初级、中级和预测任务报告三个季度相应 IC 的算术平均。[分级组合题](portfolio.md)取三个季度费后效用得分的算术平均。组合示例与端到端任务仍取三个季度夏普比率的算术平均。

困难因子题保留原稳健性规则。先在每季两个股票组内分别计算增量 IC 均值，再对六个数等权平均，减去 0.5 倍的总体标准差。每个场景只参与一次惩罚计算，季度单独显示的稳健分用于分析。全期分数要求三个季度齐全、每期均有有效主分且数据版本一致。缺失、资格不通过、重复季度或更换快照都不给总分。当前汇总以题目、智能体、模型组合为单位，多次独立重复实验使用不同作业目录。

## 启动和复评

在 `run.yaml` 中省略 `backtest` 或写成 `walk_forward`。可通过 `backtest: fixed` 或单次 `--fixed` 使用任务 YAML 原时间表。运行前可用 `--check-config` 查看每题运行次数。每次 `run_python` 取剩余研究时间和 300 秒中的较小值，在题目中设置 `python_call_timeout_seconds` 可覆盖单次上限。端到端沿用原有 10,000 秒总预算，其他三类为 8,000 秒。GPU 排队抵扣与占卡预算按轮独立计算，见 [GPU 与分级预测](gpu-prediction.md)。

```bash
./run.sh --check-config
./run.sh --task tasks/factor/us_1d_easy.yaml
./run.sh --fixed --task tasks/factor/us_1d_easy.yaml
quant-bench harbor prepare
quant-bench harbor run --matrix harbor/harbor-factor-12.json --job-name rolling-12
quant-bench harbor summarize runs/rolling-12 --format json
```

直接运行在 `runs/wfo-*/walk-forward.json` 保存分季与总分。Harbor 生成独立的 `_wf1`、`_wf2`、`_wf3` 题包及评分端 `harbor/.walk_forward/` 文件。修改题目或说明后重新执行 prepare。托管入口在启动前校验派生题包，十题演示矩阵按一个智能体展开为 26 场，12 道挖掘题和 12 道预测题各展开为 36 场。Harbor 作业的 `walk-forward.json` 及 summarize 的 `walk_forward` 字段提供跨轮结果。单场 reward 只代表当季。原生 `harbor run -c` 直接执行指定矩阵，不自动改写既有作业。独立 MCP 每个会话只运行传入的一个任务，外部编排器可依次使用三个派生 YAML。

每轮可以独立复评。使用基础 YAML 或对应的派生 YAML，指定冻结目录、原快照和独立输出目录。旧版和已冻结任务不会在复评时重新展开。

```bash
quant-bench grade --task tasks/factor/us_1d_easy.yaml --frozen-run "$FROZEN" --snapshot "$SNAPSHOT" --output "$OUT"
python tests/harbor_matrix.py local-wfo --walk-forward --tasks 0 1 2 4 --agents 1 --concurrency 3
```

## 机械搜索

```bash
python scripts/factor_experiment.py search tasks/factor/us_1d_easy.yaml results.json
python scripts/factor_search.py tasks/factor/us_5d_hard.yaml ridge.json --methods ridge
```

每类方法独立按训练期日均 RankIC 选出前 5 条，最多消耗原题允许的试评次数。训练筛选要求至少 90% 的标签日期能算出横截面相关性。验证按当前难度的正式评分规则选择有效主分最高的一条，平分时优先采用训练排序靠前者。若所有试评均无效，该方法本轮无分。选定后再打开隐藏期，只对最终公式评分。训练数据限于智能体可用的在指行情和同口径标签。搜索程序运行在离线评测进程中，时间和算力开销应另计。

| 方法 | 每轮搜索空间 |
| --- | --- |
| Alpha158 | 完整的 158 条标准公式，含 `VWAP0 = $vwap/$close`。训练表与智能体使用相同口径 |
| 参数网格 | 67 条不同回看长度的动量、反转、区间位置、振幅、波动率和量比公式 |
| 遗传编程 | 固定随机种子 1207，4 代，每代最多 16 条。保留高分父代并做子树交叉和变异 |
| 岭回归 | 8 个量价特征，训练期标准化并拟合 8 档 L2 正则强度。将标准化系数换回原始尺度，略去不改变排名的截距，输出单条表达式 |

结果记录训练候选、验证分、所选公式、隐藏指标、规则摘要和快照摘要。可用 `--fold 1` 单跑一轮，此时跨期总分为空。原有固定对照命令仍用于复现早期实验。
