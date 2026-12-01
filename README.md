# Quant Bench

[English](README.en.md) · 简体中文

Quant Bench 是面向金融研究智能体的 A 股基准。每次运行向智能体提供一道任务、训练期数据和一组工具，再用独立的隐藏区间给冻结的答案评分。仓库包含 随附的用于跑通流程的样题配置，覆盖公式因子、日线收益预测、Alpha158 收益预测和组合权重策略。

| 任务 | 智能体提交什么 | 如何评估 |
| --- | --- | --- |
| 因子 | 一个 Qlib 表达式，最多 512 个字符 | 下一交易日收盘收益的截面 IC、RankIC、覆盖率 |
| 收益预测 | 含 `predict.py` 和训练资产的推理包 | MSE、RankIC 和有效样本数，Alpha158 题以 MSE 为主指标 |
| 组合 | 根据每日状态返回目标权重的 `weights(state)` 函数 | 下一交易日开盘执行，计算收益、回撤和换手 |

默认任务为 [带研究资料和参考库的四段因子冒烟题](tasks/factor/cn_001_library_smoke.yaml)。智能体可按需检索论文、新闻、公告、研报和历史代码，共有 8 个资料源，通过 `search_research` 和 `read_research` 访问。是否使用由智能体决定。最多 5 次验证试评，已有候选可直接定稿。该配置的 5 000 秒是研究时限。只使用行情工具的版本见 [基础因子题](tasks/factor/cn_001.yaml)。

## 因子库与批次发布

同一轮的各个模型都使用相同的批次名。批次名留空时，每次运行单独成批，名称等于运行 ID。下例使用默认的五股冒烟题及独立的 `smoke-hfq` 库。

```bash
quant-bench run pi --factor-batch exp01
# 其他模型沿用 --factor-batch exp01。所有运行结束后执行一次。
quant-bench library publish --batch exp01
```

在因子 YAML 中提供 `admission: [开始日期, 结束日期]` 启用四段评分。训练、验证、入库筛选、隐藏测试依次进行。研究工具只能查询训练期；试评只返回验证指标。可选工具 `list_reference_factors(offset=0, limit=20)` 返回本版公式，页长范围 1–100。冻结后评分器将验证与入库证据写入私有的 `factor-screening.json`，隐藏成绩写入 `result.json`。发布时统一在本批次共同的验证、入库样本上复算。候选的隐藏成绩不参与发布决策。`quant-bench show <运行目录>` 可查看该次运行的成绩与已提交的发布回执。

默认存储目录为 `$XDG_DATA_HOME/quant-bench/factor-library`，未设置 XDG 目录时使用 `~/.local/share/quant-bench/factor-library`。继续使用已有快照和批次时，将原目录赋给 `QUANT_BENCH_FACTOR_LIBRARY`，或在运行和发布时都指定 `--library-dir`。目录中的 `factors/` 存原始表达式与语法树哈希，`versions/` 存不可变成员清单、父版本、变更和筛选截止日；每个批次保留冻结表达式和逐项决定，`catalog.json` 原子记录已提交的版本。六个种子因子的公式和方向见[种子文件](src/quant_bench/factor_seeds.json)。正式库和冒烟库分别维护，原价与后复权各自维护。启动时自动选择训练截止日允许的最近祖先版本，亦可用 `--library-version` 固定历史版本。发布遇到未结束的运行或已前移的基线会给出提示，批次候选保留。重复发布已完成的批次会返回同一回执。

**第一版门槛。** 验证与独立入库期分别要求现有覆盖资格、至少 60 个有效交易日及日均 RankIC ≥ 0.02；另报告 RankICIR。在同一天的共同有效股票上计算 Spearman，至少 5 只且覆盖当日有效股票的 80%。每对因子至少有 60 个有效日，并覆盖可比较日的 90%。相似度取逐日相关系数带符号均值的绝对值，报告同时保留符号和天数。有任一成员样本不足时标为不可判定。入库期最高相似度低于 0.80 可新增，否则须在相同股票和日期上超过每个高度相关成员；旧因子按相关方向对齐，所需 RankIC 提升为 `max(0.005, 0.10 × |旧值|)`。系统按入库期 RankIC 降序、表达式哈希升序处理，通过升级的旧成员可从父版本追溯。

0.02 是本项目可校准的预测力起点，0.80 是排名相似度起点。BRAIN 的相关性规则衡量损益序列，两者口径不同。阈值变更需要发布新规则版本。[IC 经验线研究，第 3.2.3 节](https://pdf.hanspub.org/hjdm20240100000_86017469.pdf#page=8) · [BRAIN 提交规则公开副本](https://github.com/Lovevaishnav0820/brain-mcp-docs/blob/main/alpha-submission.md)

五股冒烟题另做过训练期对照：将 2022-12-01 至 2023-06-30 的训练行情分成两段，移除跨段标签，每段有 69 个评分日。使用固定随机种子 4856 逐日打乱股票排名，1,000 组中有 138 组两段的日均 RankIC 均达到 0.02。该比例只衡量预测力门槛，正式股票池需另行校准。

## 安装与运行

完整评测环境使用 Linux、Python ≥ 3.11.5、libseccomp 和挂载为 tmpfs 的 `/dev/shm`。行情由 Python 环境中的 `aktools-mcp` 提供。预测任务还需要支持本机目录挂载的 Linux Docker Engine 和研究镜像。只安装准备参评的智能体即可。

| 入口 | 需额外准备 | 可选设置 |
| --- | --- | --- |
| DataElf | 带 Finance 领域的 DataElf、支持扩展的 Pi、已配置的模型 | `DATAELF_BIN`、`DATAELF_PI_BINARY`、`DATAELF_PI_MODEL` |
| Pi | `@earendil-works/pi-coding-agent` 命令行及其模型配置，联调版本为 `0.80.3` | `QUANT_BENCH_PI_BIN`、`QUANT_BENCH_PI_MODEL` |
| DeepSeek Harness | 官方 `@deepseek-ai/dsh@0.2.3-alpha.3`、Node.js 24.x（≥24.22.3）或 ≥26.13.1，以及模型凭据 | `QUANT_BENCH_DSH_BIN`、`QUANT_BENCH_DSH_MODEL`、`DEEPSEEK_API_KEY`；自建服务可设置兼容 Messages API 的 `DEEPSEEK_BASE_URL` |
| 独立 MCP 客户端 | 支持标准输入输出的 MCP 客户端 | 将 `quant-bench mcp <任务.yaml>` 配置为服务命令 |

三个内置入口共用题面、工具定义和评分器。智能体自行组织提示词、调用模型和选择工具。行情预测题提供行情工具和训练工作区，Alpha158 题提供训练工作区，资料检索和参考库查询随任务配置开放。DeepSeek Harness 为工具名添加 `mcp__bench__` 前缀。

在仓库根目录执行：

```bash
python -m pip install -e .
quant-bench run dataelf
quant-bench run pi
quant-bench run deepseekharness
quant-bench run pi --task tasks/portfolio/cn_001.yaml
docker build -t quant-bench-research:1 src/quant_bench/research
quant-bench run pi --task tasks/prediction/alpha158_cn_001.yaml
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

`harness` 选择默认智能体，`harnesses.<名称>.model` 指定模型。DataElf 和 Pi 的模型名使用 `提供方/模型名` 格式。可以沿用 `runtime.pi_agent_dir` 指向的 Pi 配置，也可以在 YAML 中同时填写 `base_url`、`api_key`，并按需填写 Pi 的 `api` 协议。DSH 使用自己的 `api_key`，自建网关还需填写兼容 Messages API 的 `base_url`。密钥可以写在本机配置中，也可以用 `${变量名}` 引用环境变量。只检查本次选中的智能体。配置检查使用本地信息，不向模型服务发送请求。

任务文件、结果目录、因子库、批次、研究镜像和运行程序路径均可在同一份 YAML 中设置。YAML 中的相对路径以配置文件所在目录为准。临时切换可用 `./run.sh pi --model 提供方/模型名 --task 任务.yaml`。命令行指定的智能体、模型、任务和输出目录优先，其次是相应的环境变量，最后使用 YAML。按示例配置，结果写入 `runs/`，日志写入同级的 `logs/`，发布时使用相同的 `--library-dir`。直接执行 `quant-bench run` 沿用原有默认值，也可以传 `--config` 读取同一份配置。成功时输出评分表，失败时向标准错误输出原因。完整结果保存在 `result.json`。

AKTools 和资料检索子进程（包括论文、网页搜索、公告及研报 PDF 下载）默认继承 shell 的代理。若当前 Python 环境的 `sys.prefix/etc/quant-bench/aktools-proxy.json` 存在，则使用该文件中的 `http_proxy`、`https_proxy`、`no_proxy` 三个字符串覆盖子进程内对应的大小写变量。可用 `python -c 'import sys; print(sys.prefix)'` 确认环境位置。系统和 DataElf 模型请求不受影响；移除文件即可恢复继承。

`AKTOOLS_MCP` 可指定独立安装的 aktools-mcp。题面包含可用行情接口说明。可通过 `--skill /path/to/SKILL.md` 为同一任务的所有入口补充公开说明，底层来源始终固定为 AKTools 的 get_data。
源接口和字段口径见 [AKShare 官方文档](https://akshare.akfamily.xyz/)。

## 样本、提交与指标

在 tasks/ 下新增 YAML 即可定义同类任务。字段和取值见对应样本，未知字段及重叠的日期区间会被拒绝。
各区间之间可以留出交易日。评分器从训练起点沿完整交易日历计算因子、预测特征和组合信号。间隔内的行情只用于历史计算，评分标签、指标和组合交易均限于对应的验证或测试区间。研究工具和训练文件的行情最晚到训练结束日，预测模型在独立的评分容器中逐日接收截至决策当日的历史。
每轮将解析后的设定写入 task.json。日线研究任务可查询训练期的在线日线，验证和测试标签由 bench 持有。
市场日历与每只股票分区在内存复用。记录查询参数、记录数和内容哈希。
官方样题的研究行情使用新浪后复权（hfq）OHLC 和原始成交量。Session 将原始收盘价乘以当日有效后复权因子，与精确到分的后复权收盘价核对，并逐日比对新浪复权因子变更日与巨潮实施分红的除权除息日。日期或金额无法对齐时，评分返回数据错误。行情来自供应商当前提供的历史序列。

- 因子提交单个公式。字段为 $open、$high、$low、$close、$volume。支持四则运算、正负号，以及 Mean、Std、Sum、Min、Max、Rank、Ref、Delta、Corr、Log、Abs、Sign。滚动窗口为 1–252；Rank 为时序百分位。标签是下一交易日收盘价除以当日收盘价再减一。每段末日只给标签，不单独计分。
- 预测由 Agent 在公开训练期内自主训练并保存模型。提交目录包括 `predict.py` 和它加载的权重、预处理器等文件。评分器逐日调用冻结版本的推理入口。
- 组合提交 Python 函数 weights(state)，返回证券到目标权重的映射。遗漏证券目标为零，允许留现金。固定预测是负的过去五日收益，history 是截至当日最近 20 个日收益。信号使用后复权收盘价。次日开盘前先处理公司行动，再按原始前收盘价或除息参考价估算目标股数，开盘卖出已结算持仓再买入；资金不足时按比例缩减买单。使用连续份额、比例费用、零无风险利率、252 日年化；换手为实际双边成交额除以期初净值。固定费率和单票/换手上限见题目。
- 组合权重函数和研究工具 compute_result 在独立 Linux 进程中执行。预加载 math 和内置函数；数据通过逐次消息传入。执行候选前启用默认拒绝的 seccomp 系统调用过滤、CPU/内存和通信限额。Agent 只看到 bench 提供的研究工具。
- 因子评分迁自 AlphaBench 提交 `31bb94b` 的 FFO 单因子实现。pyqlib 0.9.7 计算表达式，在完整的日截面上计算 IC、RankIC、ICIR、RankICIR，另报因子排名换手。因子必须覆盖所有有有限标签的股票日。实际收益至少有两个不同值的日期才是可评日；其中至少 90% 的日期要答全且因子值不全相同（部分并列取平均名次）。全并列的当天 RankIC 不可算，不按 0 计入均值；ICIR 和 RankICIR 分别等于每日 IC 和每日 RankIC 的均值除以各自的跨日样本标准差，不做年化。新版同时报告两个标准差。有效日不足两个，或标准差 ≤ `1e-10` 时，因子评分按约定将相应 IR 记为 0；终端注明原因。`pairs/eligible_pairs` 是实答/应答数，`valid_days/eligible_days` 是有排名/市场可评日数。`eligibility` 区分合格 `eligible`、未达标 `ineligible` 和市场不可评 `not_evaluable`；后两种的正式 IC/IR 字段为 `null`，`reasons` 说明原因。未达标但仍有完整有效日时，`diagnostics` 单独报告这些日子的平均 IC 和 RankIC。预测题沿用原有评分，包括至少三个有效样本的截面条件和逐行 MSE。
- 组合评分使用 Qlib Exchange 和 Position 执行权重策略的订单并记账。结果包括复合年化收益、Sharpe、最大回撤、Calmar 和日均双边成交换手，使用 252 个交易日年化，比率分母为零时返回 null。AKTools MCP 是 Agent 与评分器共用的行情入口，Qlib 的行情、股票和日期均取自本轮 Session 的内存表。

## 给定 Alpha158 因子的预测题

`prediction_alpha158_cn_001` 使用 `prediction_inputs: alpha158`。训练容器中的 `/data/train/alpha158.csv` 包含 `symbol,date`、Qlib 0.9.7 标准顺序的 158 列因子和训练标签 `y`。标签是下一交易日收盘收益率，训练末日留空。因子使用截至当日的历史，沿用 Qlib 的预热和缺失值语义。AKTools 新浪日线的成交额单位是元、成交量单位是股，原始 VWAP 为成交额除以成交量，再乘以当日新浪后复权因子，与 Alpha158 其他价格列统一口径。内置智能体启动前检查各分区所需的成交额，MCP 在使用相应分区时检查。

Agent 通过 `run_python` 使用训练表，自行选择因子、提取特征和训练模型。验证和测试的 `predict(history, as_of, symbols)` 输入为截至当日的同一组因子。最多五次验证后，Agent 主动冻结一个候选。`result.json` 中的 `metrics.mse` 为隐藏测试主指标（越小越好），同时记录 RankIC、有效日期数、样本数以及冻结包的路径和摘要。

## 收益预测的训练与评估

每个预测任务有一个离线训练容器。日线预测题中，benchmark 从同一个 AKTools MCP 会话取公开训练期日线，挂载为只读的 `/data/train/bars.csv`。每行是一只股票在一个交易日的行情，列为 `symbol,date,open,high,low,close,volume,y`。标签 `y` 是下一交易日收盘收益率，区间末日及相邻交易日缺收盘价的记录没有标签。按日期切分内部训练与验证时，剔除标签跨越切分日的训练样本。

| 工具 | Agent 的操作 | 返回 |
| --- | --- | --- |
| `run_python(source)` | 在 `/work` 里编写脚本、提取特征、训练、比较和保存模型。每次调用使用新解释器，文件保留到任务结束 | 退出码、最多 8 KiB 的合并输出、是否截断。研究调用不占试评次数 |
| `trial(bundle_dir)` | 指定相对 `/work` 的目录，例如 `models/v2`。benchmark 复制并计算文件摘要，在新容器内评分 | 候选编号、剩余次数、验证期汇总指标或错误 |
| `submit_final(candidate)` | 从成功评分的候选中选择一个编号 | 冻结回执。隐藏测试指标仅写入 `result.json` |

运行环境为 Python 3.12、NumPy、pandas、SciPy、scikit-learn 和 CPU PyTorch。镜像版本及构建步骤见 `src/quant_bench/research/Dockerfile`。训练和推理使用同一个镜像 ID，各有 1 CPU 和 2 GiB 内存，工作目录上限 128 MiB。单个提交包最多 32 MiB、1024 个文件和目录。模型结构和资产格式由 Agent 自选，例如 `predict.py + weights.pt` 或 `predict.py + tree.pkl`。使用自建的兼容镜像可设置 `QUANT_BENCH_IMAGE`，横向比较实验时应使用相同镜像和预算。

日线预测的评分容器在提交目录中导入 `predict.py`，按日期调用以下入口。容器只收到截至当日的研究 OHLCV。每次验证和最终测试分别启动新容器，训练工作区和训练标签只在训练容器中可见。

```python
def predict(history, as_of, symbols):
    # history 是包含 date、symbol 及五列 OHLCV 的 DataFrame，日期为 ISO 字符串。
    # 实际模型可在模块加载时从相对路径读取已训练的权重和预处理器。
    today = history.loc[history.date == as_of].set_index("symbol")
    return {s: float(today.at[s, "close"] / today.at[s, "open"] - 1) for s in symbols}
```

每个当日有收盘价的股票都需要一个有限数值。评分使用当日与下一交易日收盘价均有效的样本对，输出逐行 MSE、逐日截面 RankIC 的均值、RankICIR、有效截面天数和样本数。常数预测仍有 MSE，缺少有效截面时 RankIC 为 null。包结构错误可以修正再提交。通过结构检查后，推理报错或输出无效会占一次试评；训练、数据源或基础设施错误不占试评。预测题的 `max_trials` 可设为 1–5，本题取 5。`timeout_seconds` 控制研究和提交时间，训练和试评回执中的 `remaining_seconds` 给出剩余研究时间。每次推理最多 120 秒，单次逐日响应上限为 25 秒。

已安装本地镜像 `quant-bench-research:1` 时可直接运行预测题。需要通过代理重新构建时，拉取基础镜像依赖 Docker daemon 的代理配置，构建阶段的 pip 也需要可访问包索引。

三个内置智能体均通过 MCP 访问评测端。其他智能体可将以下命令配置为标准输入输出 MCP 服务。每次连接拥有独立任务、预算和工作区。初始化消息包含任务、公开 setting 和环境说明。工具支持可选的 `request_id`，同 ID 同参数重发会返回上次回执。

```bash
quant-bench mcp tasks/prediction/cn_001.yaml
# 验证真实 MCP 协议、PyTorch 权重和 sklearn 决策树，以及全部回归用例
QUANT_BENCH_DOCKER_TESTS=1 python -m unittest discover -s tests -v
```

预测产物保存在 `submissions/N.bundle/`。同编号的 JSON 记录文件摘要、镜像 ID 和验证反馈，`final.json` 指向冻结的候选。旧版 `fit(rows)` 的实验保留原记录，两种协议的成绩应分开汇总。

## 组合成交口径

官方后复权组合评分版本为 `portfolio-limits-1-hfq`（不复权为 `portfolio-limits-1-raw`）。策略在信号日收盘后给出权重，订单在下一交易日开盘执行。确认开盘停牌或全天成交量为零时，买卖均跳过，手续费和成交额均为零。已持仓股票在全日停牌时以最近有效收盘价估值，复牌日起按正常行情处理。跳过的订单当日失效，下一次按策略新目标生成订单。

数据层保留新浪源是否缺行。实际订单需要开盘价且报价缺失时，bench 经 AKTools 查询执行日的 `stock_tfp_em`，按交易所、代码和实际停牌区间核验，按日期复用响应。`suspension_check` 记录查询结论及源接口是否缺行。接口可能混入其他日期的记录。一天或连续停牌仅在可确认的日期内生效；只有预计复牌日期、盘中停牌且缺少时刻、或区间无法核对时，实际订单返回带股票和日期的数据错误。日线本身无法完整识别有成交的盘中停复牌。

`portfolio.price_limits` 决定整段回测的开盘成交约定：

- 官方样题使用 `directional`。有当日 `limit_up` 且原始开盘价达到或超过它时，跳过买单；有当日 `limit_down` 且原始开盘价达到或低于它时，跳过卖单。触及一侧不会挡住反方向的订单。
- 只用行情源提供的正数、有限限价。缺哪一侧，哪一侧就不因限价拦单；两侧都缺则不做限价拦截。显式 `no_price_limit=true` 同样跳过两侧限价检查。所有股票和日期遵循同一规则，不用前收盘价、除息参考价或当日高低价推算涨跌停；停牌、零成交量和开盘价缺失仍按上文处理。

组合以原始开盘价成交、原始收盘价估值，手续费按实际成交额计算。登记日收盘保存股数，除息日开盘前把“登记股数 × 税前每股红利”加到现金，以除息参考价重估持仓后计算净值和目标股数。红利用途由策略权重决定。暂不支持送股和转增股的持仓记账。旧任务可显式设为 `ignore`。历史运行在 `events.jsonl` 中保留当时的版本。

例如招商银行 2024-07-10 原始收盘 34.68 元，每股税前现金红利 1.972 元，7 月 11 日除息。除息参考价为 32.71 元；若开盘成交，则用实际开盘价 33.08 元。当天原始收盘为 32.90 元，新浪后复权收盘日收益约为 +0.59%。同一日搜狐历史行情的收盘 32.90 元减涨跌额 0.19 元也得到 32.71 元。[招商银行实施公告](https://www.sse.com.cn/disclosure/listedinfo/announcement/c/new/2024-07-04/600036_20240704_UPKN.pdf) · [搜狐日线](https://q.stock.sohu.com/hisHq?code=cn_600036&start=20240710&end=20240712)

## 产物

新运行的 ID 是 `<任务类型>_<32 位十六进制 UUID>`，例如 `factor_<hash>`、`prediction_<hash>` 或 `portfolio_<hash>`。旧运行不改名，仍可用 `show` 和 `summarize` 查看。`runs/<run-id>/` 包含 task.json、events.jsonl、submissions/ 和 result.json。试评请求 ID 用于幂等处理，最终提交可引用候选编号。
最终提交先冻结。`result.json` 的 `submitted` 记录是否已交卷，`scoring_status` 是 `not_started`、`scored` 或 `failed`。交卷前必需行情读取失败且依赖未恢复时，`status=data_unavailable`，并标记 `failure_stage`；工具失败还给出工具名与调用编号。可选资料不可用不按行情故障处理，已恢复的分区也不影响最终归因。冻结后即使隐藏评分失败，仍保留 `final` 指向的原始提交（预测题还保留包路径、哈希与镜像）；`failure_stage=hidden_scoring`，不写虚构的指标，也不自动重评。未提交、超时、输入能力不足、无效候选及基础设施失败单独记录。`seconds` 是从 Run 启动到完成评分的实际耗时，包含取数、工具执行和隐藏评分。`usage` 是模型 token 总数。DataElf 读取 Pi 日志中各次模型响应的 `totalTokens`，来源标记为 `dataelf_pi`。

外部 MCP 客户端应在宿主侧累计本任务各次模型调用由提供方返回的总 token 数，并在 `submit_final` 的 MCP 请求元数据中附带截至该次提交的总值。例如 Python MCP SDK 的调用方式为：

```python
await client.call_tool("submit_final", {"candidate": chosen},
                       meta={"quant-bench/total_tokens": task_total_tokens})
```

该值需为非负整数，脚本确认没有调用模型时可以传 0。报告用 `usage_source: "mcp_client"` 标记客户端自报值。首次成功冻结时固定计数，重试复用原值。如果 MCP 客户端未上报或没有成功提交，`usage` 和 `usage_source` 均为 `null`。DataElf 的计数取决于日志是否包含各次模型响应的用量，即使任务没有最终提交也可以统计。

`quant-bench summarize --runs-dir runs` 读取每个运行的 `result.json`，在 `usage_by_source` 中按来源分别给出有效运行数、token 总数和每次运行的均值。`scores_by_task_and_evaluator` 按任务 ID 和评分器版本汇总隐藏测试指标，每项均值附有效运行数。四段因子成绩在评分版本内继续按参考库版本分组。采用后复权行情的四段因子库评分器为 `factor-library-1.1-hfq`，三段因子评分器为 `factor-coverage-2.1-hfq`。名称依次标明评分流程、评分规则版本和行情复权方式，不复权使用 `raw` 后缀。近零标准差处理从这两个版本起生效。`factor_rank_turnover` 只比较评分区间内相邻交易日的因子排名：至少五只有效共同股票且两侧排名均可计算。`factor_rank_turnover_pairs` 为参与均值的日对数；没有可比较日对时报告 `null`，真正不变的排名才记 `0`。新因子组计入每次已评分运行并列出各资格的数量，正式指标均值只用合格记录；`status=scored` 表示完成评分，不保证合格。新组合版本与 `alphabench-3/4` 的历史组合成绩分开；官方后复权预测仍用 `prediction-bundle-2`。明确上报的 0 参与用量均值计算。缺少用量的运行计入 `runs_without_usage`，有用量但缺少来源的旧记录计入 `runs_with_unattributed_usage`。这两类记录只统计数量。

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

因子、组合和预测各有一份启用资料的独立任务配置，例如 `quant-bench mcp tasks/factor/cn_001_research.yaml` 或 `quant-bench run tasks/prediction/alpha158_cn_001_research.yaml`。预测样题沿用 Alpha158。资料供 Agent 查阅、设计和训练；评分器继续使用每道题原有的数值输入。新 setting 的分数应按独立任务 ID 汇总。

`research_sources` 选择可用来源，默认空。所有研究资料共用上海自然日边界。查询日为 T 时，可见时间上限为 T−1 日 23:59:59.999999，周一可以读取周日的资料。搜索返回的 `cutoff` 就是这个上限。

`as_of` 可以传 ISO 日期或带时区的时刻，省略时使用任务的 `research_cutoff`（默认训练结束日上海时间日终）。这是任务允许的最晚研究时点。以更早日期做研究时，在查询和读取中传入该日期。每个结果句柄固定本次读取的版本和搜索时的上限。Pi 与 MCP 共用以下工具。若未配置上述运行环境代理文件，stdio 客户端应在 server 环境中传入所需的 `HTTP_PROXY`、`HTTPS_PROXY` 等代理变量。

```python
page = await client.call_tool("search_research", {"query": "momentum", "as_of": "2023-06-30T15:00:00+08:00"})
# 用返回的 result_id 读取，next_offset 非空时按相同参数继续翻页
await client.call_tool("read_research", {"result_id": handle, "offset": 0, "as_of": "2023-06-30"})
await client.call_tool("read_research", {"result_id": arxiv_handle, "part": "fulltext"})
await client.call_tool("search_research", {"source": "github", "query": "numpy/numpy README.md"})
await client.call_tool("search_research", {"source": "cninfo_announcements", "query": "sh600036", "start_date": "2023-11-01"})
await client.call_tool("search_research", {"source": "alternative_news_cctv", "query": "2023-12-28", "as_of": "2023-12-29"})
await client.call_tool("search_research", {"source": "akshare_reports", "query": "sh600036 净息差"})
await client.call_tool("search_research", {"source": "duckduckgo", "query": "招商银行 净息差"})
```

| 来源 | 首版可核验范围 |
|---|---|
| 央视《新闻联播》 | `alternative_news_cctv` 按单个播出日查询，格式为 `YYYY-MM-DD`，后可加关键词。按上海当日日终作为可见时间；链接指向该期归档页，按日期、标题和正文计算版本哈希。`read_research` 读到本次检索固定的文字稿，不是个股公告。 |
| arXiv | 关键词检索或现代数字 ID 直查。按版本页校验 v1，核对对应类别的历史月度公告列表，保守地从纽约时间次月月初放行。只返回原版标题、作者、摘要，可按需提取带 v1 的 PDF 正文，全文上限 16 MiB、300 页和 100 万字符。月表中未能找到或版本不明确时省略。 |
| Semantic Scholar | 用关键词找到候选，再以 arXiv ID 核对原版。今日摘要、引用数和缺乏版本证据的论文不进入返回内容。可在服务端设置 `SEMANTICSCHOLAR_API_KEY`。 |
| OpenReview | 用关键词在 v2/v1 各发现最多 100 个候选，按候选 ID 重读原始 Note，仅接收预设会议的公开投稿和公开字段；以首次公开时间 `odate` 和版本修改时间 `tmdate` 中较晚者做历史校验。启动 bench 的环境可导出 `OPENREVIEW_USER` + `OPENREVIEW_PASS`（也接受 `OPENREVIEW_USERNAME`、`OPENREVIEW_PASSWORD`）。不配置则匿名，可能遇到上游 403；配置不完整、登录失败或需交互式 MFA 时返回 `auth_unavailable`，不静默回退。不要把凭据填入任务 YAML 或 Agent 提示。 |
| GitHub | 指定仓库和文件路径。通过 Software Heritage 的历史公开抓取记录定位当时 HEAD 的提交 SHA，再从 GitHub 读取该 SHA 的 UTF-8 文件，最多 256 KiB。历史快照缺失时返回空结果。 |
| 巨潮公告 | 三份研究样题通过 AKTools 的 `stock_zh_a_disclosure_report_cninfo` 按股票、日期区间查询。可选 `start_date` 默认为可见上限前 364 天，关键词匹配标题，按公告 ID 去重。搜索返回元数据，读取时按公告日和 ID 从 static.cninfo.com.cn 获取原始 PDF、分页返回正文及文件 SHA-256。正文不可用时仍保留检索结果。 |
| AKShare 新闻、研报 | 通过已有 AKTools MCP 调用东方财富个股新闻 `stock_news_em` 和个股研报 `stock_research_report_em`。查询以题目股票代码开头，后面可加关键词。先按发布日筛选。新闻读取接口返回的标题及内容，研报直接下载该条目对应的东方财富原始 PDF。采用来源提供的发布日期，记录新闻内容或 PDF 原始字节的 SHA-256，供同次运行分页和复核。 |
| DuckDuckGo | 通过免密钥的 HTML 搜索入口发现网页链接。从发布方文章的结构化数据或 Open Graph 元数据取得发布日期，同时核对已标注的修改日期。日期缺失、不可解析、发布或修订落在 T 日及之后的网页都会跳过。只有日期且发布方时区未知时，按 UTC−12 的当日日终计算可见时间。预览来自文章正文。支持关键词、`site:域名`，以及通过 arXiv 固定版本核验的论文 PDF。[DuckDuckGo HTML 入口说明](https://duckduckgo.com/duckduckgo-help-pages/features/non-javascript) |

公告、新闻、研报和网页搜索需要显式指定 `source`。每次最多处理 5 个候选，每篇最多保留 25 万字符，`truncated` 标识截断。新闻和研报信任发布方的条目日期；内容哈希标识本次实际读取的版本。对于发布方未标注的事后编辑，日期和哈希本身无法追溯。网页仅返回发布方具备日期证据的正文。`no_coverage` 表示 AKShare 查询中没有符合截止时间的候选，`blocked` 表示搜索服务要求验证码或限制请求。

论文检索器、HTTP 重试和去重排序逻辑复制自 [Microsoft ResearchStudio 的 paper_search](https://github.com/microsoft/ResearchStudio/tree/b7c4b761ef292351a13fb0368b087436f53d0fc4/ResearchStudio-Idea/skills/paper_search/scripts)。随包保留上游 MIT 许可证。具体适配包括包内导入、可选认证的 OpenReview 公开检索、保留公开和修改时间、向调用方传播来源错误。排序和跨源去重只接收已核验的字段。各 API 使用当前检索索引来发现候选，因此可见内容有时间上限，候选集合仍可能随上游索引而变化。

每个来源每次尝试最多 60 秒，所有尝试和等待都计入任务的总时间。AKShare 研报返回 `timeout` 或 DuckDuckGo 返回 `blocked`、`timeout` 时，bench 在首次请求后最多再试 3 次，依次等待 1、2、4 秒。成功、得到其他状态或剩余时间不足时停止。两种来源的每次尝试都会写入 `events.jsonl` 的 `research_attempt` 事件，包含序号、状态和耗时。Agent 收到最后一次尝试的分源状态。

首次搜索返回结果句柄和分源状态，`ok` 可以对应零条，`partial`、`unavailable`、`timeout` 表示验证不完整、来源失败或超时。相同查询从 offset 0 重查可刷新列表，后续页沿用该次列表。句柄只在本次运行有效，读取使用同一版本，事件中记录截止时刻、版本和内容摘要值。跨运行的可用性取决于上游服务和原文件是否保留。

2026-11-28 对样本股票通过 AKTools 逐只探测。新闻接口每只返回 10 条 2026 年资讯。研报接口在 2023–2024 年对浦发银行、招商银行、工商银行、平安银行、贵州茅台分别返回 5、44、19、41、225 条记录。这些数量统计的是带日期的研报链接，实际可读篇数取决于原 PDF 的可用性和文本提取结果。

安装三个智能体后，同时设置 `QUANT_BENCH_HARNESS_TESTS=1` 与 `QUANT_BENCH_DOCKER_TESTS=1` 运行完整测试。原生客户端联调用固定行情及本地模拟模型服务，覆盖试评后冻结和直接冻结。
