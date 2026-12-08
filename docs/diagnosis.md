# 策略诊断出题与验收

策略诊断沿用 `version: 2` 和 `kind: diagnosis`。[三级盲诊矩阵](audit-levels.md)覆盖 18 道盲诊题。本页介绍原七题矩阵，其中六道盲诊分为逻辑错误、数据泄露和正常对照，A 股采用沪深 300 和中证 500 的逐日并集，美股采用标普 500 的逐日成分。第七道题单独考察调仓幅度。原十题矩阵继续使用原配置。

## 运行与隔离

按 [Harbor 操作指南](harbor.md) 配置两个快照、智能体和镜像。发布阶段会先验证受限改进题的验证期和每个隐藏区间，基线缺少有效夏普比率时停止发布。以下模拟命令只从本地服务接收固定答案，保留真实智能体、MCP、Docker、冻结和独立验证过程。每次运行使用不同的作业名。

```bash
export PYTHONPATH="$PWD/src"
export QB_PYTHON="$(command -v python)"
python -m quant_bench.cli harbor prepare
QUANT_BENCH_DOCKER_TESTS=1 python -m unittest discover -s tests -p test_diagnosis.py -v
python tests/harbor_matrix.py audit-local --diagnosis --concurrency 3
python -m quant_bench.cli harbor summarize runs/audit-local --format json
```

独立矩阵为 `harbor/harbor-diagnosis.json`。默认模拟中 Pi、DeepSeek Harness 经试评选择候选，DataElf 直接冻结。直接运行标准 Harbor 命令可能连接实际模型服务。模拟答案只用于验证调用链，不能作为模型能力数据。

题目 YAML、评分规则、原始运行目录和模拟作答脚本仅供评测方使用。只给模型当前题面和当前场次的工具。不要向同一智能体共享不同对照版本的工作区、对话或评分日志。任务编号、源码文件名、日志格式、预算与工具定义均需独立于错误类别。

## 盲诊题

设置 `diagnosis: audit`，在 `baseline_features`、`baseline` 和 `public_log` 分别写入原始特征代码、策略代码和真实观测日志。研究容器将它们只读挂载为 `/data/baseline/features.py`、`strategy.py` 和 `training.log`。公开目标需明确窗口、预热、排名并列、资金及换手规则。现有日志取 2025 年 3 月 18 日至 31 日训练期内报价完整的五只股票，对两个空仓起点记录信号和目标换手。

私有 `diagnosis_rules` 包含以下三个字段。

| 字段 | 含义 |
| --- | --- |
| `rule` | `momentum-v1` 对应最近四日均线偏离率和前两名持仓，`risk-v1` 对应最近三个收益率的总体标准差和倒数加权 |
| `truth` | `logic`、`leakage` 或 `clean` |
| `seed` | 按交易日有效成分抽取隐藏输入的非负整数种子 |

新策略在评分端注册版本化规则和参考函数，并添加独立的反例、正常对照和规避测试。不得通过题号选择答案。现有 `repair` 题显式使用 `equal-weight-v1`，`improve` 保留完整策略和单期夏普比率增量。无规则的盲诊题不能加载。

### 接口和提交

`features.py` 的 `compute_features(closes)` 接收股票代码到正收盘价序列的字典，按时间升序排列。返回同键同长度的逐日分数，每只股票前三天填 `None`。两个模块应可分别在空白解释器中运行。分配检查使用参考分数，特征检查单独运行。

`strategy.py` 实现 `compute_weights(scores, weights, constraints)`。当日可选股票随成分变化。按股票代码关联两个输入字典，字典顺序没有含义。

| 位置 | 股票集合与权重 |
| --- | --- |
| 函数输入 | `set(scores) == set(weights)`，两者均包含当日全部可选股票。未持有的股票权重为 0，仍可买入。`constraints` 提供组合约束。 |
| 函数返回值 | 只允许返回当日可选股票的目标权重。返回值可以省略股票，省略时其目标权重为 0。若该股原本有持仓，减仓幅度仍计入换手。 |
| 反例输入 | `set(closes) == set(weights)`。价格和持仓逐股对应，零持仓显式写 0，不能缺少或多出股票。 |

例如，`closes` 含 `AAA`、`BBB`、`CCC`，账户只持有占净值 20% 的 `BBB`，则反例中的 `weights` 应写成 `{"AAA": 0, "BBB": 0.2, "CCC": 0}`。如果函数返回 `{"AAA": 0.1}`，则 `BBB` 的目标为 0，本次目标换手为 30%。

所有答案必须有 `diagnosis.json`。例如 `{"verdict":"logic","location":"strategy.py:compute_weights","reason":"换手计算与题意不一致"}`。后两个字符串可选，不作文本评分。正常题提交 `{"verdict":"clean"}` 即可，评分器核验原程序。判定有错时提交两个完整模块，未改的文件可原样复制，并提供 `witness.json`。

反例只允许三个字段。用 `closes` 提供 3 至 12 个合成代码的等长价格序列，代码限 1 至 16 个英文字母、数字或 `._-`，每股 6 至 32 日，单价范围为 0.0001 至 10000000。用 `weights` 提供相同股票集合的非负持仓，总和不超过一。用整数 `cutoff` 指定每只股票的已知天数，从 4 至总天数减一。`cutoff=4` 表示在第 4 个收盘价（下标 3）作决策，第 5 个收盘价属于未来。两个 JSON 文件各限 64 KiB，禁止重复字段。评分器不执行反例脚本。

逻辑反例需要让原策略在指定日的分配偏离参考或违反交易约束。泄露反例需要让原特征在相同历史下因截断或改变未来价格而变化。评分器自行构造扰动，检查参考计算的时间一致性。试评只校验提交格式和公开样例的交易合法性，不检查判型或反例能否得分。正式冻结可直接提交，或选择已试评成功的完整候选。

### 计分

有错题总分为 `25 × (D + W + F + R)`。D 为判型正确，W 为反例成立，各取 0 或 1。F 和 R 分别为错误消除组和正常行为组的通过比例。原程序和提交在分离的容器运行。缺失或不合法的反例不计 W，提交程序无法运行时保留判型和有效反例得分。误判为正常且未提交修复不得分。正常题仅根据是否判为正常计 100 或 0 分。

评分器从隐藏行情选择连续在指且有报价的样本，另外检查成分移除、股票重排、相同分数、已达目标和小步调整。金融约束沿用组合校验器。特征检查比较全段、截断、未来扰动三次输出及参考结果，包括预热期和缺失位置。有限测试只证明覆盖样例上的行为。独立评分程序不会把测试脚本、答案或参考实现挂载给提交。

汇总报告中的 `audit` 区分三类的已评分数量及均分。三类均存在时计算宏平均，另报正常题误报率。未评分场次由作业状态和成功率单列。逐场 `audit_score` 取值为 0 至 100。

## 受限调仓

`diagnosis: fraction` 使用 `diagnosis_rules.rule: equal-fraction-v1`。私有 `windows` 按时间升序列出至少两个互不重叠的区间，其起止边界须与 `test` 相符。示例采用 2025 年第三、第四季度和 2026 年第一季度。只提交 `strategy.py`。

```python
def rebalance_fraction(as_of_date, history, portfolio, target_weights, constraints):
    return 1.0
```

历史表只到决策日收盘。账户含现金、净值、实际权重和上次成交。目标由评分端维护，当日等权并受单股上限约束。返回 0 到 1 的有限标量，布尔值和权重字典无效。返回 1 为基线，使用换手允许的最大公共步长。其他取值按比例缩小步长。返回 0 意味着以当日收盘权重为目标，次日开盘漂移和被动退出仍可能产生实际交易。

试评返回单个验证期的扣费后夏普比率增量。正式评分每期重置资金、持仓、账本和策略解释器，使用同一市场数据、交易费和成交规则。历史特征保留决策日以前的行情。每期分别计算候选减基线，取中位数作为 `median_delta_sr`，另报胜出比例和逐期费用、换手、回撤、夏普比率。任意必测期没有有效夏普比率时主分为空，场次标记为 `no_valid_score`，保留全部区间明细，不计入已评分场次。逐期成交与净值保存在 `window-N/`。

## 复评

在服务器上选择已有场次，令 `FROZEN` 指向含 `task.json` 的冻结目录，`TASK` 为原 YAML，`SNAPSHOT` 为该市场原快照。使用独立输出目录。

```bash
python -m quant_bench.cli grade --task "$TASK" --frozen-run "$FROZEN" \
  --snapshot "$SNAPSHOT" --output runs/audit-regrade
```

除任务、快照、容器和提交摘要外，新题还校验 `rules_sha256`。变更规则、测试生成程序或评分源文件后须使用匹配的历史版本复评。旧诊断题保留原评分器版本，不要求旧记录中存在新增字段。
