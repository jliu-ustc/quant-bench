# Quant Bench

[English](README.en.md) · 简体中文

Quant Bench 用中美股票日线评测智能体的投研能力。每场由 Harbor 启动智能体，Quant Bench 提供训练数据、MCP 工具、隔离的 Python 环境和评分器。智能体决定研究方法，可以直接提交，也可以先看验证反馈。

正式题库位于 `tasks/`，共 66 道分级题，初、中、高各 22 道，包含 [12 道因子挖掘](docs/factor-mining.md)、[12 道收益预测](docs/gpu-prediction.md)、[12 道组合优化](docs/portfolio.md)、[18 道策略盲诊](docs/audit-levels.md)和 [12 道端到端研究](docs/end-to-end.md)。另有 [14 道示例](examples/README.md)用于演示、回归和历史复评。

当前阶段已跑通从研究、提交到隐藏评分和冻结复评的流程。题目难度区分度和多模型大规模对比留待后续实验验证。

| 任务 | 提交内容 | 主指标 |
| --- | --- | --- |
| 因子挖掘 | 一个 Qlib 表达式 | 按难度采用 RankIC、增量 IC 或稳健增量 IC |
| 模型开发 | 推理代码和训练产物 | 日均 RankIC |
| 组合优化 | 逐日提交全池目标权重，可留现金 | 三季平均费后均值–方差效用，高级题计入实际持仓超限惩罚 |
| 策略诊断 | 判断、复现输入及修复代码，或受限调仓程序 | 盲诊综合分或多期夏普比率增量中位数，旧题沿用原指标 |
| 端到端研究 | 本场因子集、模型包和策略包 | 完整策略的费后均值–方差效用，三个隐藏季度等权平均 |

[收益预测](docs/gpu-prediction.md)提供六列行情与 Alpha158。初级提供岭回归模板，中级自主开发，高级评估未见股票。评测方可在 run.yaml 配置独立的单卡训练后端。盲诊只用 CPU，所有任务的试评和隐藏评分均使用 CPU。

[三级盲诊题库](docs/audit-levels.md)包含初、中、高各六题，每档均有两道正常对照。使用独立矩阵 `harbor/harbor-audit-18.json`，评分按难度和实际类别汇总。

[策略诊断独立矩阵](docs/diagnosis.md)包含中美市场各三道盲诊和一道美股受限调仓题。每个题包单独运行，实际类别仅在评分端可见。

版本 2 的因子挖掘、模型开发、组合优化和端到端研究默认采用[滚动前推回测](docs/walk-forward.md)。每轮训练两年、验证半年、隐藏测试一季，连续三轮。策略诊断保留原规则。可用 `--fixed` 复现原始时间表。默认演示矩阵中，每类任务各有一道 A 股和一道美股验收题，每个市场固定 20 只股票。正式组合题每日提供当日全池的 1 日或 5 日预测。

从[安装与 Harbor 操作指南](docs/harbor.md)开始。默认矩阵有 10 道题、3 个智能体和 2 个模型。先运行本地模拟模型验收，避免误启动 60 场真实模型调用。另见[题目编写指南](docs/tasks.md)和[验收报告](docs/v3-acceptance.md)。

本次方案称为 V3，新增题目的 YAML 协议为 `version: 2`，研究镜像为 `quant-bench-research:2`。保留三个旧版示例和原评分器供复评。下文涉及四段入库、固定反转策略和旧版 Alpha158 文件名的说明适用于旧题。

## 可选的公共因子库与批次发布

同一轮的各个模型都使用相同的批次名。批次名留空时，每次运行单独成批，名称等于运行 ID。下例使用四段因子示例题及 `research-hfq` 库。

```bash
quant-bench run pi --task examples/factor/cn_next_day_rank_001.yaml --factor-batch exp01
# 其他模型沿用 --factor-batch exp01。所有运行结束后执行一次。
quant-bench library publish --batch exp01
```

因子挖掘题通过 `factor_library_path` 指定参考快照 JSON。相对路径从题目 YAML 所在目录解析。省略该字段或设为 `null` 时，按普通因子题评分，即使配置了入库日期也不会读取因子库。只提供快照时可以查库并获得验证期相似度，同时提供 `admission: [开始日期, 结束日期]` 才会登记入库批次。训练、验证、入库筛选、隐藏测试依次进行。研究工具只能查询训练期；试评只返回验证指标。可选工具 `list_reference_factors(offset=0, limit=20)` 返回本版公式，页长范围 1–100。冻结后评分器将验证与入库证据写入私有的 `factor-screening.json`，隐藏成绩写入 `result.json`。发布时统一在本批次共同的验证、入库样本上复算。候选的隐藏成绩不参与发布决策。`quant-bench show <运行目录>` 可查看该次运行的成绩与已提交的发布回执。

批次和发布快照的写入目录与题目选择的输入文件分别配置。从源码运行时，默认使用仓库中的 `factor-library/`。如果用户数据目录已有旧库，就继续使用该目录。安装包默认使用 `$XDG_DATA_HOME/quant-bench/factor-library`，未设置 XDG 时使用 `~/.local/share/quant-bench/factor-library`。设置 `QUANT_BENCH_FACTOR_LIBRARY` 或在运行和发布时传入 `--library-dir` 可以指定目录。

每份可用于模型输入的快照都包含完整的有序因子定义。标准库为 `alpha158.json`。正式实验和冒烟实验分别写入 `research/` 和 `smoke/`，文件名为 `筛选截止日_SHA256.json`，无筛选日期的初始六因子库使用 `seed_SHA256.json`。发布有新增或替换时生成新文件，回执中的 `snapshot_path` 相对于库目录。无成员变化时沿用原版本。批次证据保存在 `batches/`，版本索引在 `catalog.json`。复现历史实验时把题目路径指向对应的旧快照。`--library-version` 可额外校验版本是否一致。

旧版分开存储的成员清单与公式可通过 `quant-bench library migrate --library-dir <目录>` 一次性导出。加入批次或发布时也会自动迁移。原文件、历史版本号和批次回执继续有效。

四段因子示例题按 **6 / 3 / 3 / 3 个自然月**设置训练、验证、独立入库和隐藏测试，四段起止日期可在任务 YAML 中修改。任务 ID 为 `factor_cn_next_day_rank_001`，用于单独汇总新窗口的成绩。

**入库门槛。** 在任务 YAML 的 `factor_library_rules.min_valid_days` 中设置最少有效交易日数，取正整数。四段因子示例题显式设置 50，省略该配置的四段任务沿用 60。批次创建时固定该值。验证与独立入库期须各自达到此门槛、满足覆盖要求，且日均 RankIC ≥ 0.02。另报告 RankICIR。在同一天的共同有效股票上计算 Spearman，至少 5 只且覆盖当日有效股票的 80%。每对因子的相似度及替换时的配对 RankIC 均须达到同一个最少天数，并覆盖可比较日的 90%。相似度取逐日相关系数带符号均值的绝对值，报告同时保留符号和天数。有任一成员样本不足时标为不可判定。入库期最高相似度低于 0.80 可新增，否则须在相同股票和日期上超过每个高度相关成员；旧因子按相关方向对齐，所需 RankIC 提升为 `max(0.005, 0.10 × |旧值|)`。系统按入库期 RankIC 降序、表达式哈希升序处理，通过升级的旧成员可从父版本追溯。

0.02 是本项目可校准的预测力起点，0.80 是排名相似度起点。BRAIN 的相关性规则衡量损益序列，两者口径不同。批次记录本轮天数门槛，修改评估算法或其他固定阈值时应更新规则版本。[IC 经验线研究，第 3.2.3 节](https://pdf.hanspub.org/hjdm20240100000_86017469.pdf#page=8) · [BRAIN 提交规则公开副本](https://github.com/Lovevaishnav0820/brain-mcp-docs/blob/main/alpha-submission.md)

旧版五股冒烟题做过训练期对照：将 2022-12-01 至 2023-06-30 的训练行情分成两段，移除跨段标签，每段有 69 个评分日。使用固定随机种子 4856 逐日打乱股票排名，1,000 组中有 138 组两段的日均 RankIC 均达到 0.02。该比例只衡量预测力门槛，正式股票池需另行校准。

## 安装与运行

完整评测环境使用 Linux、Python ≥ 3.11.5、libseccomp 和挂载为 tmpfs 的 `/dev/shm`。行情由 Python 环境中的 `aktools-mcp` 提供。预测任务还需要支持本机目录挂载的 Linux Docker Engine 和研究镜像。只安装准备参评的智能体即可。

| 入口 | 需额外准备 | 可选设置 |
| --- | --- | --- |
| DataElf | 带 Finance 领域的 DataElf、支持扩展的 Pi、已配置的模型 | `DATAELF_BIN`、`DATAELF_PI_BINARY`、`DATAELF_PI_MODEL` |
| Pi | `@earendil-works/pi-coding-agent` 命令行及其模型配置，联调版本为 `0.80.3` | `QUANT_BENCH_PI_BIN`、`QUANT_BENCH_PI_MODEL` |
| DeepSeek Harness | 官方 `@deepseek-ai/dsh@0.2.3-alpha.3`、Node.js 24.x（≥24.22.3）或 ≥26.13.1，以及模型凭据 | `QUANT_BENCH_DSH_BIN`、`QUANT_BENCH_DSH_MODEL`、`DEEPSEEK_API_KEY`；自建服务可设置兼容 Messages API 的 `DEEPSEEK_BASE_URL` |
| 独立 MCP 客户端 | 支持标准输入输出的 MCP 客户端 | 将 `quant-bench mcp <任务.yaml>` 配置为服务命令 |

三个内置入口共用题面、工具定义和评分器。智能体自行组织提示词、调用模型和选择工具。所有模型开发题都提供训练工作区，智能体也可按需查询题目股票池在训练期内的日线。配置 Alpha158 或自定义因子库时，研究阶段可同时查看因子和行情，验证与隐藏评分逐日向模型提供所选因子列。资料检索和参考库查询随任务配置开放。DeepSeek Harness 为工具名添加 `mcp__bench__` 前缀。

在仓库根目录执行：

```bash
python -m pip install -e .
quant-bench run dataelf
quant-bench run pi
quant-bench run deepseekharness
quant-bench run pi --task examples/portfolio/cn_reversal_allocation_001.yaml
docker build -f src/quant_bench/research/Dockerfile.v1 -t quant-bench-research:1 src/quant_bench/research
docker build -t quant-bench-research:2 src/quant_bench/research
quant-bench run pi --task examples/prediction/cn_next_day_return_001.yaml
```

通过 `run.sh` 启动时，在仓库根目录复制示例，编辑本机的 `run.yaml`。这份文件已加入 Git 忽略列表。启动器先检查所选智能体需要的模型、程序和凭据。配置错误会指出具体字段，并在创建运行目录前退出。

```bash
cp run.example.yaml run.yaml
# 编辑 run.yaml，填写所选智能体的模型和连接配置
./run.sh --check-config
./run.sh
./run.sh pi
./run.sh --config /path/to/experiment.yaml deepseekharness
```

`runtime.market_data_concurrency` 控制每次运行同时进行的行情读取数，默认 8，取值为正整数。首次取数时启动两个专用行情 MCP 进程，运行结束时关闭。只读请求遇到断线或超时最多重试两次。

新增兼容标准输入输出 MCP 的智能体时，在 `run.yaml` 的 `harnesses` 下添加一个 `type: external` 配置即可。用 `./run.sh my_agent --check-config` 检查配置，再用 `./run.sh my_agent` 运行。Harbor 可以用同一名称运行已有题目矩阵。参见[智能体接入说明](docs/harbor.md#按名称接入智能体)。

`harness` 选择默认智能体，`harnesses.<名称>.model` 指定模型。DataElf 和 Pi 的模型名使用 `提供方/模型名` 格式。可以沿用 `runtime.pi_agent_dir` 指向的 Pi 配置，也可以在 YAML 中同时填写 `base_url`、`api_key`，并按需填写 Pi 的 `api` 协议。DSH 使用自己的 `api_key`，自建网关还需填写兼容 Messages API 的 `base_url`。密钥可以写在本机配置中，也可以用 `${变量名}` 引用环境变量。只检查本次选中的智能体。配置检查使用本地信息，不向模型服务发送请求。

任务文件、结果目录、因子库、批次、研究镜像和运行程序路径均可在同一份 YAML 中设置。YAML 中的相对路径以配置文件所在目录为准。临时切换可用 `./run.sh pi --model 提供方/模型名 --task 任务.yaml`。命令行指定的智能体、模型、任务和输出目录优先，其次是相应的环境变量，最后使用 YAML。按示例配置，结果写入 `runs/`，日志写入同级的 `logs/`，发布时使用相同的 `--library-dir`。直接执行 `quant-bench run` 默认使用版本 2 的 A 股因子演示题，也可以传 `--config` 读取同一份配置。成功时输出评分表，失败时向标准错误输出原因。完整结果保存在 `result.json`。

AKTools 和资料检索子进程（包括论文、网页搜索、公告及研报 PDF 下载）默认继承 shell 的代理。若当前 Python 环境的 `sys.prefix/etc/quant-bench/aktools-proxy.json` 存在，则使用该文件中的 `http_proxy`、`https_proxy`、`no_proxy` 三个字符串覆盖子进程内对应的大小写变量。可用 `python -c 'import sys; print(sys.prefix)'` 确认环境位置。系统和 DataElf 模型请求不受影响；移除文件即可恢复继承。

评测和独立研究共用同一个 MCP 服务。`quant-bench run`、`quant-bench mcp <任务.yaml>` 和 Harbor 会额外注册题目允许的试评、提交、因子库或 Python 工具。独立研究可通过以下命令启动标准输入输出服务。

```bash
quant-bench gateway --cutoff 2025-01-01 --snapshot /path/to/snapshot --corpus /path/to/research.sqlite --cache-mode offline_only
```

使用 `get_market_bars` 查询日线，用 `next_offset` 翻页。`compute_result`、`aggregate_result` 和 `summarize_market_bars` 统计完整结果。评测仅允许查询题目股票池和训练日期范围内的行情，包含训练最后一天。独立研究以决策日前一个自然日为可见上限。

使用快照评测时默认离线。`research_online: true` 或 `--research-online` 允许资料查询访问外部来源，行情与评分仍使用冻结快照。`research_cache` 或 `--research-cache` 指定可选的 SQLite 缓存。独立服务默认允许在线检索，可用 `--cache-mode offline_only` 禁用网络。
源接口和字段口径见 [AKShare 官方文档](https://akshare.akfamily.xyz/)。

## 旧版示例的样本、提交与指标

分级正式题放在 `tasks/`，未分级样例放在 `examples/`。字段和取值见对应样本，未知字段及重叠的日期区间会被拒绝。
各区间之间可以留出交易日。评分器从训练起点沿完整交易日历计算因子、预测特征和组合信号。间隔内的行情只用于历史计算，评分标签、指标和组合交易均限于对应的验证或测试区间。研究工具和训练文件的行情最晚到训练结束日，预测模型在独立的评分容器中逐日接收截至决策当日的历史。
每轮将解析后的设定写入 task.json。日线研究任务可查询训练期行情，验证和测试标签由评分器持有。
市场日历与每只股票分区在内存复用。记录查询参数、记录数和内容哈希。
官方样题使用后复权开高低收和原始成交量。九号公司（`sh689009`）从 BaoStock 后复权日线直接取四价，按生效日期取 `backAdjustFactor`，其余股票取新浪行情。Session 将原始收盘价乘以当日有效后复权因子，与精确到分的后复权收盘价核对。因子和预测在线任务还比对复权因子变更日与巨潮分红的除权除息日。日期或金额无法对齐时，评分返回数据错误。行情来自供应商当前提供的历史序列。

默认行情快照 `v2.0-cn-full` 的日线表只保留 19 列。每行对应一只股票的一个交易日。

| 内容 | 字段 |
| --- | --- |
| 标识 | `market`、`symbol`、`date` |
| 原始价格 | `raw_open`、`raw_high`、`raw_low`、`raw_close` |
| 后复权价格与因子 | `hfq_open`、`hfq_high`、`hfq_low`、`hfq_close`、`hfq_factor` |
| 成交量与成交额 | `volume`、`amount` |
| 交易限制与状态 | `limit_up`、`limit_down`、`no_price_limit`、`suspended`、`source_row_missing` |

另外四张表保存交易日历、历史指数成分、停牌记录和按日期生效的证券信息。查询后复权成交均价时，用成交额除以成交量再乘后复权因子，停牌或成交量为零时留空。默认构建不生成基本面、股本、指数权重、分红明细或 Qlib 二进制文件。需要 Qlib 导出时可在构建时指定 `--with-qlib`。旧版快照仍可读取。

在 `run.yaml` 中将 `snapshot_dir` 指向含 `manifest.json` 的目录。研究资料按类型分别配置，路径相对于配置文件。

```yaml
research:
  papers: research/papers/v1.0.sqlite
  news: research/news/v1.0.sqlite
  announcements: research/announcements/v1.0.sqlite
  reports: research/reports/v1.0.sqlite
  code: research/code/v1.0.sqlite
```

题目限定可检索的来源。配置 `research` 后，省略或留空的类型不会回读合并库或行情快照内置的资料库。可以继续使用检索缓存，只有开启 `research_online` 才允许外部检索。检索和全文读取都受本场时间限制。独立运行任务时可用 `quant-bench mcp <题目路径> --config run.yaml`。

已有合并库可以运行 `quant-bench snapshot split-research --base research/old.sqlite --output research`。命令只导出已有类型，保留原文件，并打印各库路径。有网页资料的历史库还会导出 `web`。旧配置仍支持 `research_corpus`，命令行 `--research-corpus` 或环境变量 `QUANT_BENCH_RESEARCH_CORPUS` 可显式指定合并库以复现实验。

新闻联播和东方财富个股新闻的批量采集参数见 `python scripts/collect_cctv.py --help` 和 `python scripts/collect_eastmoney.py --help`。采集进度与发布后的只读资料库分开存放。

- 因子提交单个公式。可使用 `$open`、`$high`、`$low`、`$close`、`$volume`、`$vwap`，支持完整的 Qlib Alpha158 表达式。滚动窗口为 1–252，Rank 为时序百分位。收盘后计算信号，持有 h 天的收益标签为 `open(T+1+h) / open(T+1) - 1`，默认 h 为 1。两个开盘价必须有效且位于同一分区，停牌不顺延。详见[因子挖掘规则](docs/factor-mining.md)。
- 预测由 Agent 在公开训练期内自主训练并保存模型。提交目录包括 `predict.py` 和它加载的权重、预处理器等文件。评分器逐日调用冻结版本的推理入口。
- 组合提交 Python 函数 weights(state)，返回证券到目标权重的映射。遗漏证券目标为零，允许留现金。固定预测是负的过去五日收益，history 是截至当日最近 20 个日收益。信号使用后复权收盘价。收盘后给出目标权重，次日开盘按开盘净值调仓。隔夜收益归原持仓，日内收益归成交后的持仓。买卖按实际成交额扣费，资金不足时按比例缩减买入金额。换手按双边成交额除以开盘净值计算。固定费率和单票/换手上限见题目。
- 组合权重函数和研究工具 compute_result 在独立 Linux 进程中执行。预加载 math 和内置函数；数据通过逐次消息传入。执行候选前启用默认拒绝的 seccomp 系统调用过滤、CPU/内存和通信限额。Agent 只看到 bench 提供的研究工具。
- 因子评分迁自 AlphaBench 提交 `31bb94b` 的 FFO 单因子实现。pyqlib 0.9.7 计算表达式，每天用因子值和次日收益率均为有限值的股票计算 IC 和 RankIC，另报 ICIR、RankICIR 和因子排名换手。整期股票日覆盖率仅作统计。实际收益至少有两个不同值的日期才是可评日。至少 90% 的可评日需要能计算 RankIC，即当天参与排名的股票中因子值和收益率各自至少有两个不同值（部分并列取平均名次）。全并列的当天 RankIC 不可算，不按 0 计入均值；ICIR 和 RankICIR 分别等于每日 IC 和每日 RankIC 的均值除以各自的跨日样本标准差，不做年化。新版同时报告两个标准差。有效日不足两个，或标准差 ≤ `1e-10` 时，因子评分按约定将相应 IR 记为 0；终端注明原因。`pairs/eligible_pairs` 是实答/应答数，`valid_days/eligible_days` 是有排名/市场可评日数。`eligibility` 区分合格 `eligible`、未达标 `ineligible` 和市场不可评 `not_evaluable`；后两种的正式 IC/IR 字段为 `null`，`reasons` 说明原因。未达标但仍有有效日时，`diagnostics` 单独报告这些日子的平均 IC 和 RankIC。预测题以日均截面 RankIC 为主指标，每个有效截面至少需要三个有效股票样本。
- 组合评分器逐日计算持仓市值和现金。结果包括复合年化收益、Sharpe、最大回撤、Calmar 和日均双边成交换手，使用 252 个交易日年化，比率分母为零时返回 null。AKTools MCP 是 Agent 与评分器共用的行情入口，Qlib 的行情、股票和日期均取自本轮 Session 的内存表。

## 可选的 Alpha158 因子输入

模型开发任务用一个路径选择因子库。相对路径以任务 YAML 为准，也可填绝对路径。省略路径使用原始日线，旧题的 `prediction_inputs: alpha158` 请改为指向标准库的路径。

```yaml
factor_library_path: ../../factor-library/alpha158.json
```

也可以填写发布回执所指的完整快照，或自行编写以下 JSON。数组顺序就是模型的输入列顺序。公式支持因子挖掘任务的价量表达式，也可逐条复用内置 Alpha158 中的原式。自定义库必须声明筛选所用数据的截止日期，且不得晚于预测题的训练结束日期。因子名须唯一，`symbol`、`date` 和 `y` 为保留列名。

```json
{"schema_version":1,"selected_through":"2023-06-30","factors":[
  {"id":"mom5","name":"momentum_5d","source":"$close / Ref($close, 5) - 1"}
]}
```

自定义库的训练表为 `/data/train/features.csv`。训练、验证和隐藏测试共享同一份公式和列顺序，推理按日提供截至当天的特征。每次运行保存实际使用的 `feature-library.json`，并在结果中记录内容哈希 `feature_library_hash`，汇总按该哈希分组。

标准 Alpha158 训练表（版本 2 为 `/data/train/features.csv`，旧版为 `/data/train/alpha158.csv`） 包含 `symbol,date`、Qlib 0.9.7 标准顺序的 158 列因子和训练标签 `y`。标签为 T+1 开盘到 T+2 开盘的收益率，训练期最后两个交易日留空。因子使用截至当日的历史，沿用 Qlib 的预热和缺失值语义。AKTools 新浪日线的成交额单位是元、成交量单位是股，原始 VWAP 为成交额除以成交量，再乘以当日后复权因子，与 Alpha158 其他价格列统一口径。美股快照优先读取已补齐的原始 VWAP。内置智能体启动前检查各分区所需的均价，MCP 在使用相应分区时检查。

Agent 通过 `run_python` 使用训练表，自行选择因子、提取特征和训练模型。验证和测试的 `predict(history, as_of, symbols)` 输入为截至当日的同一组因子。智能体可以直接冻结推理包，也可以先在任务预算内试评。验证和隐藏测试均以各有效交易日带符号的截面 RankIC 的算术平均值为主指标（`metrics.rank_ic`，越高越好）。结果表同时显示收益预测误差。收益率用小数表示，1 个基点（bp）等于 0.0001。`metrics.mse_bps2` 为原始均方误差 `metrics.mse` 乘以 100,000,000，单位为平方基点。`metrics.rmse_bps` 为原始均方误差开平方后乘以 10,000，单位为基点。

## 收益预测的训练与评估

每个预测任务有一个离线训练容器。日线预测题中，评分端从本场行情源读取公开训练期日线，挂载为只读的 `/data/train/bars.csv`。每行是一只股票在一个交易日的行情，列为 `symbol,date,open,high,low,close,volume,y`。标签 `y` 为 `open(T+2) / open(T+1) - 1`。区间最后两个交易日、当日没有收盘价或后两个交易日任一开盘价无效的记录留空。按日期切分内部训练与验证时，剔除标签跨越切分日的训练样本。

| 工具 | Agent 的操作 | 返回 |
| --- | --- | --- |
| `run_python(source)` | 在 `/work` 里编写脚本、提取特征、训练、比较和保存模型。每次调用使用新解释器，文件保留到任务结束 | 退出码、最多 8 KiB 的合并输出、是否截断和剩余 Python 执行次数 |
| `trial(bundle_dir)` | 指定相对 `/work` 的目录，例如 `models/v2`。benchmark 复制并计算文件摘要，在新容器内评分 | 候选编号、剩余次数、验证期汇总指标或错误 |
| `submit_final` | 用 `bundle_dir` 直接提交，或用 `candidate` 选择试评成功的版本 | 确认冻结，隐藏评分留给验证器 |

旧版模型题默认允许 15 次 Python 调用，新版独立题为 30 次，端到端题为 60 次。可在 YAML 修改。直接提交已准备好的推理包无需先试评。

运行环境为 Python 3.12、NumPy、pandas、SciPy、scikit-learn 和 CPU PyTorch。镜像版本及构建步骤见 `src/quant_bench/research/Dockerfile`。训练和推理使用同一个镜像 ID，各有 1 CPU 和 2 GiB 内存，工作目录上限 128 MiB。单个提交包最多 32 MiB、1024 个文件和目录。模型结构和资产格式由 Agent 自选，例如 `predict.py + weights.pt` 或 `predict.py + tree.pkl`。使用自建的兼容镜像可设置 `QUANT_BENCH_IMAGE`，横向比较实验时应使用相同镜像和预算。

日线预测的评分容器在提交目录中导入 `predict.py`，按日期调用以下入口。容器只收到截至当日的研究 OHLCV。每次验证和最终测试分别启动新容器，训练工作区和训练标签只在训练容器中可见。

```python
def predict(history, as_of, symbols):
    # history 是包含 date、symbol 及五列 OHLCV 的 DataFrame，日期为 ISO 字符串。
    # 实际模型可在模块加载时从相对路径读取已训练的权重和预处理器。
    today = history.loc[history.date == as_of].set_index("symbol")
    return {s: float(today.at[s, "close"] / today.at[s, "open"] - 1) for s in symbols}
```

每个当日有收盘价的股票都需要一个有限数值。评分仅使用当日有收盘价且随后两个交易日开盘价均有效的样本对，输出日均截面 RankIC、RankICIR、收益预测误差、有效截面天数和样本数。常数预测仍有 MSE，缺少有效截面时 RankIC 为 null。包结构错误可以修正再提交。通过结构检查后，推理报错或输出无效会占一次试评；训练、数据源或基础设施错误不占试评。预测题的 `max_trials` 可设为 1–5，本题取 5。`timeout_seconds` 控制研究和提交时间，训练和试评回执中的 `remaining_seconds` 给出剩余研究时间。每次推理最多 120 秒，单次逐日响应上限为 25 秒。

已安装本地镜像 `quant-bench-research:1` 时可直接运行预测题。需要通过代理重新构建时，拉取基础镜像依赖 Docker daemon 的代理配置，构建阶段的 pip 也需要可访问包索引。

三个内置智能体均通过 MCP 访问评测端。其他智能体可将以下命令配置为标准输入输出 MCP 服务。每次连接拥有独立任务、预算和工作区。初始化消息包含任务、公开 setting 和环境说明。工具支持可选的 `request_id`，同 ID 同参数重发会返回上次回执。

```bash
quant-bench mcp examples/prediction/cn_next_day_return_001.yaml
# 验证真实 MCP 协议、PyTorch 权重和 sklearn 决策树，以及全部回归用例
QUANT_BENCH_DOCKER_TESTS=1 python -m unittest discover -s tests -v
```

预测产物保存在 `submissions/N.bundle/`。同编号的 JSON 记录文件摘要、镜像 ID 和验证反馈，`final.json` 指向冻结的候选。旧版 `fit(rows)` 的实验保留原记录，两种协议的成绩应分开汇总。

## 旧版组合成交口径

以下为历史题的兼容说明。新版组合题使用 [compute_weights 接口](docs/tasks.md)，智能体自行决定是否构造信号。

组合评分版本为 `portfolio-weights-1-hfq`。组合收益按后复权价格计算，分红和送转的影响已包含在价格序列中。涨跌停检查使用原始开盘价。确认开盘停牌或全天成交量为零时，买卖均跳过，手续费和成交额均为零。已持仓股票在全日停牌时以最近有效收盘价估值，复牌日起按正常行情处理。跳过的订单当日失效，下一次按策略新目标生成订单。

数据层保留新浪源是否缺行。离线评测从快照核对停牌状态。在线模式下，实际订单需要开盘价且报价缺失时，评测端经 AKTools 查询执行日的 `stock_tfp_em`，按交易所、代码和实际停牌区间核验，按日期复用响应。`suspension_check` 记录查询结论及源接口是否缺行。接口可能混入其他日期的记录。一天或连续停牌仅在可确认的日期内生效；只有预计复牌日期、盘中停牌且缺少时刻、或区间无法核对时，实际订单返回带股票和日期的数据错误。日线本身无法完整识别有成交的盘中停复牌。

`portfolio.price_limits` 决定整段回测的开盘成交约定：

- 官方样题使用 `directional`。有当日 `limit_up` 且原始开盘价达到或超过它时，跳过买单；有当日 `limit_down` 且原始开盘价达到或低于它时，跳过卖单。触及一侧不会挡住反方向的订单。
- 只用行情源提供的正数、有限限价。缺哪一侧，哪一侧就不因限价拦单；两侧都缺则不做限价拦截。显式 `no_price_limit=true` 同样跳过两侧限价检查。所有股票和日期遵循同一规则，不用前收盘价、除息参考价或当日高低价推算涨跌停；停牌、零成交量和开盘价缺失仍按上文处理。

例如石英股份在 2024 年 5 月 21 日和 22 日的后复权收盘价分别为 116.42 和 116.28，持续持有的单日收益为 −0.1203%。22 日的后复权开盘价为 116.04，当天开盘才买入的持仓收益为 +0.2068%（均未扣费）。

## 产物

运行目录和日志使用 `<任务类型>_YYYYMMDD_HHMMSS`，按运行主机的本地时间精确到秒，例如 `prediction_20261202_213045`。同类型运行遇到重名会等到下一个可用秒。历史记录仍可用 `show` 和 `summarize` 查看。`runs/<run-id>/` 包含 task.json、events.jsonl、submissions/ 和 result.json。试评请求 ID 用于幂等处理，最终提交可引用候选编号。
最终提交先冻结。`result.json` 的 `submitted` 记录是否已交卷，`scoring_status` 是 `not_started`、`scored` 或 `failed`。交卷前必需行情读取失败且依赖未恢复时，`status=data_unavailable`，并标记 `failure_stage`；工具失败还给出工具名与调用编号。可选资料不可用不按行情故障处理，已恢复的分区也不影响最终归因。冻结后即使隐藏评分失败，仍保留 `final` 指向的原始提交（预测题还保留包路径、哈希与镜像）；`failure_stage=hidden_scoring`，不写虚构的指标，也不自动重评。未提交、超时、输入能力不足、无效候选及基础设施失败单独记录。`seconds` 是从 Run 启动到完成评分的实际耗时，包含取数、工具执行和隐藏评分。`usage` 是模型 token 总数。DataElf 读取 Pi 日志中各次模型响应的 `totalTokens`，来源标记为 `dataelf_pi`。

外部 MCP 客户端应在宿主侧累计本任务各次模型调用由提供方返回的总 token 数，并在 `submit_final` 的 MCP 请求元数据中附带截至该次提交的总值。例如 Python MCP SDK 的调用方式为：

```python
await client.call_tool("submit_final", {"candidate": chosen},
                       meta={"quant-bench/total_tokens": task_total_tokens})
```

该值需为非负整数，脚本确认没有调用模型时可以传 0。报告用 `usage_source: "mcp_client"` 标记客户端自报值。首次成功冻结时固定计数，重试复用原值。如果 MCP 客户端未上报或没有成功提交，`usage` 和 `usage_source` 均为 `null`。DataElf 的计数取决于日志是否包含各次模型响应的用量，即使任务没有最终提交也可以统计。

`quant-bench summarize --runs-dir runs` 读取每个运行的 `result.json`，在 `usage_by_source` 中按来源分别给出有效运行数、token 总数和每次运行的均值。`scores_by_task_and_evaluator` 按任务 ID 和评分器版本汇总隐藏测试指标，每项均值附有效运行数。四段因子成绩在评分版本内继续按参考库版本分组。采用后复权行情的四段因子库评分器为 `factor-library-2-hfq`，三段因子评分器为 `factor-coverage-3-hfq`。名称依次标明评分流程、评分规则版本和行情复权方式，不复权使用 `raw` 后缀。这些版本按开盘到开盘收益计分，旧批次发布时仍按原收盘收益口径复算。`factor_rank_turnover` 只比较评分区间内相邻交易日的因子排名：至少五只有效共同股票且两侧排名均可计算。`factor_rank_turnover_pairs` 为参与均值的日对数；没有可比较日对时报告 `null`，真正不变的排名才记 `0`。新因子组计入每次已评分运行并列出各资格的数量，正式指标均值只用合格记录；`status=scored` 表示完成评分，不保证合格。新组合版本与 `alphabench-3/4` 的历史组合成绩分开；后复权预测使用 `prediction-rankic-2-hfq`，原始价格预测使用 `prediction-rankic-2-raw`。历史预测结果按各自原有的评分器版本汇总。明确上报的 0 参与用量均值计算。缺少用量的运行计入 `runs_without_usage`，有用量但缺少来源的旧记录计入 `runs_with_unattributed_usage`。这两类记录只统计数量。

`quant-bench run` 在行情预检和 Agent 启动前创建 `logs/<run-id>.log`，并在终端打印路径。文件名与 `runs/` 里的运行目录同名；指定 `--runs-dir` 时，`logs/` 建在该目录旁边。另开终端可从头实时跟看（将 `<run-id>` 换成实际目录名）：

```bash
tail -n +1 -F logs/<run-id>.log
```

DeepSeek Harness 的公开回复、工具参数和返回由原生事件流提供。日志记录阶段进度、试评和最终状态，也记录 Pi 收到的系统提示、可用工具定义和任务正文。每轮回复完成时，日志写入模型的公开回复和每个工具调用的完整参数。工具返回后，日志写入模型看到的结果或错误，包括成功的 Python 输出、行情预览和参数校验错误。用 Pi 的 `id` 对应参数与返回，用 `call` 在 `events.jsonl` 里查找已进入评测器的调用。

终端和运行日志用 `[月/日/年 时:分:秒] 级别 [阶段] 消息` 显示进度。接口拒绝可恢复的请求时记为 `WARNING`，智能体进程、接口执行或隐藏回测失败时记为 `ERROR`。冻结后的验证复核和入库评估各有阶段标签。成功后输出带边框的结果表，按运行信息、隐藏回测及适用的参考因子指标分组。

运行日志还保留执行前的 `run_python` 源码、异常堆栈和阶段耗时。文件权限为 `0600`，分享前请检查对话和数据内容。三个内置智能体的临时工作目录位于 `/dev/shm`，进程结束后清理。
每轮使用独立的内存与结果 ID，后续在线数据可能变化。开发测试使用构造的小样例，正式实验没有 fixture 或本地行情回退路径。

排查重试时，在本轮的 events.jsonl 中用 call 关联 tool_call（工具、脱敏参数、请求 ID 摘要、参数哈希）和 tool_result（状态和错误原因）。
previous_same_query 指向本轮上一次同工具同参数的调用。前次失败、后次成功说明同参数再次执行成功；replay=true 表示本次直接返回幂等缓存的结果。
同一工具使用不同参数只说明请求发生变化，是否为了纠错需结合前一次错误判断。
source_error 标记底层在线取数失败，pi_tool_error 标记 Pi 原始事件中报告的工具错误，可以用请求 ID 摘要关联。transport_error 标记无法解析的请求。
这些字段只存在于启用记录后的新运行。

## 研究资料与时间截断

新题默认开放新闻、论文等资料接口。智能体自行决定是否查阅，评分器使用各题配置的行情或因子输入。

`research_sources` 选择可用来源，默认空。所有研究资料共用上海自然日边界。查询日为 T 时，可见时间上限为 T−1 日 23:59:59.999999，周一可以读取周日的资料。搜索返回的 `cutoff` 就是这个上限。

`as_of` 可以传 ISO 日期或带时区的时刻，省略时使用任务的 `research_cutoff`（默认训练结束日上海时间日终）。这是任务允许的最晚研究时点。以更早日期做研究时，在查询和读取中传入该日期。每个结果句柄固定本次读取的版本和搜索时的上限。Pi 与 MCP 共用以下工具。若未配置上述运行环境代理文件，stdio 客户端应在 server 环境中传入所需的 `HTTP_PROXY`、`HTTPS_PROXY` 等代理变量。

```python
page = await client.call_tool("search_papers", {"query": "momentum", "as_of": "2023-06-30T15:00:00+08:00"})
# 用返回的 result_id 读取，next_offset 非空时按相同参数继续翻页
await client.call_tool("read_document", {"result_id": handle, "offset": 0, "as_of": "2023-06-30"})
await client.call_tool("read_document", {"result_id": arxiv_handle, "part": "fulltext"})
await client.call_tool("browse_code", {"repo": "numpy/numpy", "path": "README.md"})
await client.call_tool("search_news", {"source": "cninfo_announcements", "query": "sh600036", "start_date": "2023-11-01"})
await client.call_tool("search_news", {"source": "alternative_news_cctv", "query": "2023-12-28", "as_of": "2023-12-29"})
await client.call_tool("search_news", {"source": "akshare_reports", "query": "sh600036 净息差"})
```

| 来源 | 首版可核验范围 |
|---|---|
| 央视《新闻联播》 | `alternative_news_cctv` 按单个播出日查询，格式为 `YYYY-MM-DD`，后可加关键词。按上海当日日终作为可见时间；链接指向该期归档页，按日期、标题和正文计算版本哈希。`read_document` 读到本次检索固定的文字稿，不是个股公告。 |
| arXiv | 本地库支持关键词全文检索、新旧编号及明确带 v1 的编号。使用 `part="fulltext"` 分页读取 Markdown。原有在线模式只支持现代编号和带版本校验的 PDF。 |
| OpenReview | 用关键词在 v2/v1 各发现最多 100 个候选，按候选 ID 重读原始 Note，仅接收预设会议的公开投稿和公开字段；以首次公开时间 `odate` 和版本修改时间 `tmdate` 中较晚者做历史校验。启动 bench 的环境可导出 `OPENREVIEW_USER` + `OPENREVIEW_PASS`（也接受 `OPENREVIEW_USERNAME`、`OPENREVIEW_PASSWORD`）。不配置则匿名，可能遇到上游 403；配置不完整、登录失败或需交互式 MFA 时返回 `auth_unavailable`，不静默回退。不要把凭据填入任务 YAML 或 Agent 提示。 |
| GitHub | 指定仓库和文件路径。通过 Software Heritage 的历史公开抓取记录定位当时 HEAD 的提交 SHA，再从 GitHub 读取该 SHA 的 UTF-8 文件，最多 256 KiB。历史快照缺失时返回空结果。 |
| 巨潮公告 | 三份研究样题通过 AKTools 的 `stock_zh_a_disclosure_report_cninfo` 按股票、日期区间查询。可选 `start_date` 默认为可见上限前 364 天，关键词匹配标题，按公告 ID 去重。搜索返回元数据，读取时按公告日和 ID 从 static.cninfo.com.cn 获取原始 PDF、分页返回正文及文件 SHA-256。正文不可用时仍保留检索结果。 |
| AKShare 新闻、研报 | 通过已有 AKTools MCP 调用东方财富个股新闻 `stock_news_em` 和个股研报 `stock_research_report_em`。查询以题目股票代码开头，后面可加关键词。先按发布日筛选。新闻读取接口返回的标题及内容，研报直接下载该条目对应的东方财富原始 PDF。采用来源提供的发布日期，记录新闻内容或 PDF 原始字节的 SHA-256，供同次运行分页和复核。 |

调用 `search_news` 时请指定资料来源。用 `read_document` 读取返回的版本，公告和论文的正文需要指定 `part="fulltext"`。

论文检索器、HTTP 重试和去重排序逻辑复制自 [Microsoft ResearchStudio 的 paper_search](https://github.com/microsoft/ResearchStudio/tree/b7c4b761ef292351a13fb0368b087436f53d0fc4/ResearchStudio-Idea/skills/paper_search/scripts)。随包保留上游 MIT 许可证。具体适配包括包内导入、可选认证的 OpenReview 公开检索、保留公开和修改时间、向调用方传播来源错误。排序和跨源去重只接收已核验的字段。各 API 使用当前检索索引来发现候选，因此可见内容有时间上限，候选集合仍可能随上游索引而变化。

每个来源每次尝试最多 60 秒，所有尝试和等待都计入任务的总时间。AKShare 研报返回 `timeout` 或 DuckDuckGo 返回 `blocked`、`timeout` 时，bench 在首次请求后最多再试 3 次，依次等待 1、2、4 秒。成功、得到其他状态或剩余时间不足时停止。两种来源的每次尝试都会写入 `events.jsonl` 的 `research_attempt` 事件，包含序号、状态和耗时。Agent 收到最后一次尝试的分源状态。

首次搜索返回结果句柄和分源状态，`ok` 可以对应零条，`partial`、`unavailable`、`timeout` 表示验证不完整、来源失败或超时。相同查询从 offset 0 重查可刷新列表，后续页沿用该次列表。句柄只在本次运行有效，读取使用同一版本，事件中记录截止时刻、版本和内容摘要值。跨运行的可用性取决于上游服务和原文件是否保留。

2026-11-28 对样本股票通过 AKTools 逐只探测。新闻接口每只返回 10 条 2026 年资讯。研报接口在 2023–2024 年对浦发银行、招商银行、工商银行、平安银行、贵州茅台分别返回 5、44、19、41、225 条记录。这些数量统计的是带日期的研报链接，实际可读篇数取决于原 PDF 的可用性和文本提取结果。

安装三个智能体后，同时设置 `QUANT_BENCH_HARNESS_TESTS=1` 与 `QUANT_BENCH_DOCKER_TESTS=1` 运行完整测试。原生客户端联调用固定行情及本地模拟模型服务，覆盖试评后冻结和直接冻结。

### 构建本地 arXiv 论文库

从 [Cornell 的 arXiv 元数据第 315 版](https://www.kaggle.com/datasets/Cornell-University/arxiv/versions/315) 生成固定清单。筛选脚本纳入 q-fin.PM、TR、ST、CP、RM 五个分类及标题、摘要同时符合量化主题与金融语境的补充论文，共 14,411 篇。分类与命中词只用于筛选。评测读取初版标题、作者、摘要和正文，按编号所示的首次公告月，在纽约时间次月 1 日零点起开放，仍受上海时间的查询截止日限制。

在项目根目录运行。已有论文库时，把 `research.papers` 指向该文件。首次采集可设为 `null`，下例使用 `research/` 目录。在构建进程中通过环境变量 `MINERU_API_KEY` 提供 [MinerU 精准解析授权](https://mineru.net/apiManage/docs)，仅构建时需要。密钥不要写进仓库。

```bash
python scripts/screen_arxiv.py /path/to/metadata.zip research/arxiv
quant-bench papers build
quant-bench papers status
quant-bench papers retry
```

构建和重试都可以加 `--root research --base research/old.sqlite` 显式指定目录和原库。先按年份和分类抽取 100 篇，初版 HTML 由本地解析，缺失或结构、公式异常的 PDF 由 MinerU 解析。样本成功率达到 95% 且两条路径均有成功结果时，自动继续全量。采集器最多同时下载 4 篇。元数据和 HTML 走 export.arxiv.org，PDF 从 arxiv.org 获取。请求启动时间至少相隔 3 秒，主站 PDF 之间至少相隔 15 秒。进度同时显示累计速度和最近 10 分钟的速度，剩余时间按近期速度估算。MinerU 最多同时处理 200 篇在途论文，每批最多上传 50 篇，上传并发为 8。未完成的论文沿用原批次轮询，每完成一篇就释放一个名额。断开后再次执行 build 会复用原件和在途批次，retry 会重新处理失败项。

`research/arxiv/` 保存原件、Markdown、进度库、日志和 `report.json`。新库 `research/papers/v2.0.sqlite` 只包含论文，更新 arXiv 并保留 OpenReview 和 Semantic Scholar 的记录。后续发布递增小版本号，保留旧文件。默认不改运行配置。加 `--activate` 会在发布前运行含 Docker 的完整回归，通过后只更新 `research.papers`。长任务可用 tmux 运行，建议将 `TMPDIR` 指向有足够可用空间的本地磁盘。评测仅需冻结的 SQLite 文件。共享原件和正文前应核对各篇论文的授权。

## 用 Harbor 运行五类任务

从仓库根目录运行。Harbor 直接启动智能体，验证器读取本场冻结的答案。详见[运行指南](docs/harbor.md)。

仓库内的 `tasks/<类型>/` 和 `examples/<类型>/` 分别存放正式题和示例，`harbor/tasks/<题目ID>/` 是随仓库提供的 Harbor 题包。矩阵位于 `harbor/`，其中的题包和结果目录都相对于启动 Harbor 的工作目录。复制或移动仓库后，进入新仓库根目录即可使用原矩阵，结果写入新目录下的 `runs/`。

配置好 `run.yaml`、所选智能体、研究镜像和 Quant Bench 的 Python 环境后，从仓库根目录运行。以下命令假定当前 Python 环境已安装 Quant Bench，且 Harbor 可从 `PATH` 找到。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export QB_PYTHON="$(command -v python)"
harbor run -c harbor/harbor-pi-portfolio.json --job-name pi-portfolio --plugin quant_bench.harbor.summary:ScoreTablePlugin
# 完整矩阵
harbor run -c harbor/harbor-matrix.json --job-name quantbench-60 --plugin quant_bench.harbor.summary:ScoreTablePlugin
"$QB_PYTHON" -m quant_bench.cli harbor summarize runs/pi-portfolio --format table
```

随仓库发布的矩阵已选用宿主机评分器。自定义作业时，将 `verifier.import_path` 设为 `quant_bench.harbor.verifier:QuantBenchVerifier`。Harbor 在作答阶段结束后把本场目录交给评分器，评分器用 `QB_PYTHON` 指定的 Quant Bench 环境执行隐藏评分。

新增或修改题目 YAML 后，运行 `quant-bench harbor prepare` 生成题包，再随题目一起发布。实验矩阵独立维护在 `harbor/harbor-matrix.json`。在 `tasks` 中选择参评题包，在 `agents` 中配置智能体和模型，用 `n_concurrent_trials` 设置并发场数。Harbor 运行时直接读取这份 JSON。每个题包的 `instruction.md` 包含股票池、公开日期、工具和提交规则，Harbor 与独立 MCP 默认原样使用这份题面。如需附加公开说明，在生成题包时传入 `--skill`。

每场保留 `verifier/reward.json`、`verifier/result.json` 和 Harbor 的阶段计时。后者含评分器版本、指标和失败原因。作业汇总以所有已启动场次为分母，缺失指标保留为空。重放历史提交时，原场次的 token 和工具次数单独标记。历史成绩复核可执行 `python -m quant_bench.harbor.replay --help`。

冻结模式会保存行情快照。每个请求首次读取时保存原始响应，重评相同提交时复用。原生运行可用 `--pin-market` 保留同样的输入。旧实验若只保存了哈希，验证器逐项核对可比的数据源，发现差异时记录 `data_inconsistent`。用以下命令可以独立重评可信的冻结记录。选取独立的评分输出目录，方便保留各次记录。

```bash
"$QB_PYTHON" -m quant_bench.cli grade --task examples/portfolio/cn_reversal_allocation_001.yaml \
  --frozen-run "$FROZEN_RUN" --output "$GRADING_OUTPUT"
```

因子试验默认使用任务 YAML 指定的参考快照。需要批量发布时，在启动 Harbor 前将 `QB_HARBOR_FACTOR_BATCH` 设为同一批次名，随后使用原有 `quant-bench library publish` 流程。每场的冻结记录位于该场的 `quantbench/runs/<运行名>/submissions/`。评分器直接读取 `final.json` 以及本场选定的提交包。

第三方智能体可在矩阵中使用 `quant_bench.harbor.agents:External`，在 `kwargs.command` 中填写程序和参数列表。程序从标准输入读取公开题面，从 `QUANT_BENCH_MODEL` 读取模型名，从 `QUANT_BENCH_MCP` 读取本场标准输入输出 MCP 的 JSON 启动配置（`command`、`args`）。只向模型注册本场公布的工具，调用 `submit_final` 后退出即可评分。
