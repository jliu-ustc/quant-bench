# QuantBench

QuantBench 用五类任务评测智能体在历史市场数据上的投研能力。Harbor 按实验矩阵调度作答。智能体通过 MCP 查询授权数据、编写代码、试评和交卷，验证器在隐藏数据上计算正式成绩。

| 任务 | 交付物 | 正式题数 |
|---|---|---:|
| 因子挖掘 | 单条因子表达式 | 12 |
| 策略盲诊 | 错误判断，有错时提交反例和修复 | 18 |
| 收益预测 | 推理代码和模型 | 12 |
| 组合优化 | 配仓程序 | 12 |
| 端到端研究 | 因子、预测模型和配仓程序 | 12 |

## 用真实智能体跑第一个窗口

示例使用 Pi 完成 A 股 1 日初级因子题。需要 Linux、可用的 Docker、Python 3.12 或更高版本、Harbor 0.27.0，以及已配置模型的 Pi 命令。运行 `pi --list-models` 检查模型。Harbor 加载 QuantBench 的智能体及验证器，两个包需要安装在 Harbor 使用的 Python 环境中。

从源码根目录安装并构建 CPU 沙箱镜像。

```sh
python -m pip install . 'harbor==0.27.0'
docker build -t quant-bench-research:2 src/quant_bench/research/images/cpu
```

从 BaoStock 采集首窗所需的沪深 300 和中证 500 动态成分、交易日历和行情。采集需联网，默认复用已下载的原始响应。成功后会写出包含文件校验和的快照。

```sh
quant-bench snapshot build --market cn --universe csi300+csi500 \
  --start 2023-01-01 --end 2025-09-30 --output data/cn-wf1
cp run.example.yaml run.yaml
export QUANT_BENCH_PI_MODEL='provider/model'
quant-bench run --config run.yaml
```

将 `provider/model` 替换为实际模型。命令输出实验目录。各场的 `submission/` 保存最终答案，`verifier/result.json` 保存详细成绩，实验目录的 `summary.json` 汇总逐场结果和有效场数。

## 配置矩阵和补评

每组运行题目、窗口和参评方法的所有组合。`methods` 引用同一份配置中 `harnesses` 的条目。外部题通过相对该配置的 `./目录/task.yaml` 引用。下例需要先采集覆盖所列窗口的完整行情。

```yaml
matrix:
  - tasks: [factor_cn_1d_easy, factor_cn_1d_medium]
    windows: [1, 2, 3]
    methods: [pi]
    repeats: 2
```

同一场已经交卷、但评分中断时，用原场次目录补评。验证器读取已交答案、该实验固定的题包和同一版本行情，结果写回原场次。

```sh
quant-bench grade --trial runs/<实验目录>/<组目录>/<场次目录>
```

题目指定标准预算和评分规则。实验组可以用 `budget` 覆盖预算，例如 `{max_trials: 3}`。自定义 MCP 客户端通过 `harnesses` 中的 `type: external` 和 `command` 参数列表接入。参评时使用评测方信任的客户端。正式盲诊题的参考规则在题包的 `private/` 中，仅由验证侧读取。

[English](README.en.md)

内置机械基线也使用 MCP。可在 `harnesses` 增加 `{type: external, command: [python, -m, quant_bench.baselines, portfolio, retain]}`，再把条目名加入 `methods`。因子挖掘支持 `alpha158/grid/gp/ridge`，组合支持 `cash/equal/rank/retain/risk`，预测支持单特征、线性、树模型、神经网络及集成。

可用 `quant-bench factor-returns --trial <因子场次目录> --trading-task <同市场组合题的 task.yaml>` 查看费后收益、全池等权收益和超额收益。5 日因子同时报告每日和每五个交易日调仓的结果。
