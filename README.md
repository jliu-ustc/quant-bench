# QuantBench

QuantBench 用六类任务评测智能体在历史市场数据上的投研能力。Harbor 按实验矩阵调度作答。智能体通过 MCP 查询授权数据、编写代码、试评和交卷，验证器在隐藏数据上计算正式成绩。

| 任务 | 交付物 | 正式题数 |
|---|---|---:|
| 因子挖掘 | 单条因子表达式 | 10 |
| 策略盲诊 | 错误判断，有错时提交反例和修复 | 10 |
| 收益预测 | 推理代码和模型 | 10 |
| 组合优化 | 配仓程序 | 10 |
| 端到端研究 | 因子、预测模型和配仓程序 | 10 |
| 策略改进 | 修改已有策略的完整代码（7 道动量题），或提交调仓比例函数（3 道调仓题） | 10 |

每道发布题在顶层填写任务类型 `kind` 和难度 `difficulty`。策略改错使用 `diagnosis`，策略改优使用 `strategy_improvement`。美股动量改进题提供原策略和开发期成交日志，可修改信号、选股、赋权及调仓。通过趋势偏好检查后，按三个独立季度费后夏普增量的中位数评分。独立组合题在简单档给必持名单、中等档给排名、困难档由智能体自行选股。调仓间隔按交易日计，净值每日更新。

当前题目保存在 `tasks/`，上一版 70 道题保存在 `Legacy/tasks/`。困难因子题只提交一次，同一公式在三个隐藏季度分别评分。

## 用真实智能体跑第一个窗口

示例使用 Pi 完成 A 股 1 日初级因子题。需要 Linux、可用的 Docker、Python 3.12 或更高版本、Harbor 0.27.0，以及已配置模型的 Pi 命令。运行 `pi --list-models` 检查模型。Harbor 加载 QuantBench 的智能体及验证器，两个包需要安装在 Harbor 使用的 Python 环境中。

从源码根目录安装并构建 CPU 沙箱镜像。

```sh
python -m pip install . 'harbor==0.27.0'
docker build -t quant-bench-research:2 src/quant_bench/research/images/cpu
```

从 BaoStock 采集首窗所需的沪深 300 和中证 500 动态成分、交易日历和行情。采集需联网，默认复用已下载的原始响应。成功后会写出包含文件校验和的快照。

```sh
cp collect.example.yaml collect.yaml
quant-bench collect --config collect.yaml
cp run.example.yaml run.yaml
export QUANT_BENCH_PI_MODEL='provider/model'
quant-bench run --config run.yaml
```

`collect.yaml` 的 `output` 指定完整快照目录，相对路径以配置文件为准。`data` 按类型选择在线来源或已有文件。行情必填，论文、新闻、财报等按需添加。来源和参数见 `collect.example.yaml` 的注释。将 `run.yaml` 的 `snapshots.cn` 指向该目录即可使用随快照保存的资料。

将 `provider/model` 替换为实际模型。命令输出实验目录。各场的 `submission/` 保存最终答案，`verifier/result.json` 保存详细成绩，实验目录的 `summary.json` 汇总逐场结果和有效场数。

## 配置矩阵和补评

每组运行题目、窗口和参评方法的所有组合。`methods` 引用同一份配置中 `harnesses` 的条目。外部题通过相对该配置的 `./目录/task.yaml` 引用。下例需要先采集覆盖所列窗口的完整行情。

```yaml
matrix:
  - tasks: [factor_large_cap_daily, factor_broad_daily_complement]
    windows: [1, 2, 3]
    methods: [pi]
    repeats: 2
```


每个季度先对配置的重复场次取平均，再等权汇总三个季度。缺少任一场有效成绩时，总分留空。困难因子题每场固定一个公式，按三个季度各组的增量相关性计算稳定性得分。

所有题型均通过题目 YAML 的 `research_sources` 选择研究资料，例如 `[arxiv, akshare_news]` 开放论文与个股新闻，省略或填 `[]` 表示关闭。快照可以自带资料库，也可以在运行配置的 `research` 中指定外部资料库。 60 道题统一授权论文、新闻、公告、研报、历史代码和结构化财报。快照包含财报库或配置了 `research.financials` 时提供财报工具。

新实验默认允许在线检索。需要只查本地资料时，在运行配置中设置 `research_online: false`。配置 GPU 后端后，因子挖掘、收益预测、组合优化、策略改进和端到端研究默认开放 GPU 作业，策略盲诊使用 CPU。设置 `gpu.enabled: false` 可只用 CPU 作答。所有参评方法共用该次实验的检索模式、资料库和各题的研究截止时间。实验记录、成绩和汇总会标注检索模式，离线与在线成绩分别比较。

同一场已经交卷、但评分中断时，用原场次目录补评。验证器读取已交答案、该实验固定的题包和同一版本行情，结果写回原场次。

```sh
quant-bench grade --trial runs/<实验目录>/<组目录>/<场次目录>
```

实验固定行情文件摘要和截止日。缺少截止日记录的旧实验无法核实原始输入，补评会报错。已有正式分数时，基础设施故障会保留两侧原分，错误详情写入 `verifier/last_failed_retry.json`。

题目指定标准预算和评分规则。实验组可以用 `budget` 覆盖预算，例如 `{max_trials: 3}`。自定义 MCP 客户端通过 `harnesses` 中的 `type: external` 和 `command` 参数列表接入。参评时使用评测方信任的客户端。正式盲诊题的参考规则在题包的 `private/` 中，仅由验证侧读取。

[English](README.en.md)

内置机械基线也使用 MCP。可在 `harnesses` 增加 `{type: external, command: [python, -m, quant_bench.baselines, portfolio, retain]}`，再把条目名加入 `methods`。因子挖掘支持 `alpha158/grid/gp/ridge`，组合支持 `cash/equal/rank/retain/risk`，预测支持单特征、线性、树模型、神经网络及集成。

可用 `quant-bench factor-returns --trial <因子场次目录> --trading-task <同市场组合题的 task.yaml>` 查看费后收益、全池等权收益和超额收益。5 日因子同时报告每日和每五个交易日调仓的结果。
