# 三级盲诊题库

本页和题目 YAML 仅供评测方使用。发布时按场次隔离研究目录，不向被测模型提供其他版本、私有规则、对照答案、测试代码或汇总报告。

独立矩阵 `harbor/harbor-audit-18.json` 有 18 道题，每档 6 道。A 股从沪深 300 和中证 500 的逐日并集中取样，美股从标普 500 逐日成分中取样。每档每个市场各有一题逻辑错误、一题数据泄露和一题正常对照。同组只替换实现和对应的运行记录，题面、数据权限、预算和提交要求相同。原十题演示矩阵和原七题诊断矩阵仍可单独运行。

| 难度和市场 | 私有规则 | 逻辑错误 | 数据泄露 | 正常对照 |
| --- | --- | --- | --- | --- |
| 初级 A 股 | `momentum-v1` | 426 换手计算错误 | 781 滚动窗口使用未来价格 | 357 |
| 初级美股 | `risk-v1` | 974 直接按风险加权 | 219 全样本统计 | 568 |
| 中级 A 股 | `winsor-v1` | 504 换手遗漏落选持仓的卖出 | 823 动量截尾阈值使用未来分位数 | 195 |
| 中级美股 | `vol-floor-v1` | 406 把超出权重上限的余额再次分配 | 167 用未来波动率回填零值 | 832 |
| 高级 A 股 | `filing-execution-v1` | 748 未成交后仍用上次目标重建仓位 | 632 将修订值回写到首次披露日 | 914 |
| 高级美股 | `ridge-risk-v1` | 753 成分数量相同就沿用旧顺序，风险与证券错配 | 605 收益标签提前一个交易日用于训练 | 291 |

编号只便于查阅。评分器通过 `diagnosis_rules.rule` 选择检查程序，难度由规则版本推导。初级保留 `diagnosis-audit-1` 和原评分摘要。中、高级使用 `diagnosis-audit-2`，摘要包含实际使用的检查程序、评分配置和交易约束。修改隐藏行为须更新规则版本并留存旧实现以便复评。

## 接口与验证

每道题都提供只读的 `/data/baseline/{features.py,strategy.py,training.log}`。中、高级的公开日志是基线按合成输入生成的运行样例。提交目录包含 `diagnosis.json`，其中 `verdict` 取 `logic`、`leakage` 或 `clean`，可写 `location` 和 `reason`。判断有错时另交数据文件 `witness.json` 和两份完整模块，未修改的模块也需复制。自报正常只需诊断文件。每个 JSON 最多 64 KiB，拒绝重复键。候选模块分别在隔离解释器中执行。

初、中级沿用[普通盲诊接口](diagnosis.md)。`compute_features(closes)` 输出特征序列，`compute_weights(scores, weights, constraints)` 输出目标权重。反例恰含 `closes, weights, cutoff`，其中 `cutoff` 是可见收盘价的**数量**。两张映射的键相同，含零持仓。中级在真实隐藏窗口外增加受控行情，触发落选换仓、持仓触顶、零波动恢复和扩展分位数变化。

高级使用 `compute_features(data)` 和 `compute_weights(signal, state, constraints)`。反例中的 `cutoff` 是从 0 开始的**决策日下标**，传给特征模块时命名为 `as_of`。所有输入是合成场景，隐藏场景会从快照抽取证券标识。合成披露、行情与风险快照只用于验证行为，不代表真实财务修订记录或历史收益。

* A 股反例恰含 `symbols, days, cutoff, events, blocks`。3 到 8 只证券，3 到 8 个交易日，决策日为 0 到 `days-2`。最多 64 条披露，每条为 `[代码, 报告期, 可用日, 数值]`，每只证券在第 0 日须有初值。同一报告期按当时可用的最新修订取值。最多 56 条交易限制，每条为 `[交易日, 代码, upper|lower|halt]`。评分器从全现金出发，按参考决策调用现有撮合引擎，重建成交、现金、费用、前次目标和实际持仓。模型不能在反例中指定成交或预期权重。
* 美股反例恰含 `opens, x, cutoff, previous, weights, risk`。前两项等长，含 7 到 24 个交易日，决策日为 4 到序列长度减 2。上期和当前成员各有 3 到 8 只，风险映射覆盖两者并集，新增证券持仓为零。标签 `y[d] = opens[d+2]/opens[d+1]-1` 在第 `d+2` 日才可用。决策日 T 只能使用起点为 T−4、T−3、T−2 的三条样本。验证包括成员换入、仅改变顺序、成员数量变化及预测符号翻转。

每道有错题按判型、复现、修复、回归各 25 分累计。反例仅在原始程序上验证，非法或缺失的反例丢失复现分。交易检查给定可信信号和账户，按证券逐项比较参考目标并检查合法性。时间检查对完整、截断和未来扰动三份输入比较历史结果，并要求与独立参考一致。中、高级以对应错误测试组的通过率计修复分，其余测试场景合并计算回归通过率。正常对照仅按是否判断为正常给 100 或 0 分。试评仅返回格式、公开样例结果与合法性。

## 运行与复评

在仓库根目录按 [Harbor 指南](harbor.md) 配好两个快照和镜像。先执行不使用外部模型的检查。

```bash
export PYTHONPATH="$PWD/src"
export QB_PYTHON="$(command -v python)"
python -m quant_bench.cli harbor prepare
for level in easy medium hard; do python tests/audit_acceptance.py "$level" || exit 1; done
QUANT_BENCH_DOCKER_TESTS=1 python -m unittest discover -s tests -p test_audit_levels.py -v
python tests/harbor_matrix.py audit-fixture-18 --audit-18 --concurrency 2
```

下列命令使用 `run.yaml` 中配置的真实服务，可能产生费用。使用全新的作业名，默认 Pi 每题独立运行一次。

```bash
harbor run -c harbor/harbor-audit-18.json --job-name audit-live-18
python -m quant_bench.cli harbor summarize runs/audit-live-18 --format json
```

汇总中的 `audit_levels` 按冻结规则分组，提供启动数、有效评分数、满分数、判型准确率、三类均分、宏平均、正常误报率、有错题均分及四项通过率。缺失任意一类时宏平均为空。未提交和基础设施失败单列，不算正式零分。完整实验应同时列出覆盖率，若另按未提交记零，须明确口径。运行耗时会受并发和接口负载影响。

复评使用已冻结数据和原评分器，设 `FROZEN` 为场次下的 `quantbench/runs/<运行目录>`，`REFERENCE` 为对应的 `verifier/result.json`。

```bash
python -m quant_bench.harbor.replay harbor/harbor-audit-18.json "$FROZEN" \
  --model DeepSeek-V4.1-Flash --reference "$REFERENCE" --job-name audit-replay
```
