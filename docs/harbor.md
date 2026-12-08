# Harbor 运行指南

四类版本 2 研究任务默认按季度展开。参见[滚动前推回测](walk-forward.md)中的时间表、运行预算、固定模式和复评命令。

正式实验分别使用 `harbor/harbor-factor-12.json` 和 `harbor/harbor-audit-18.json`。默认十题矩阵用于演示。运行 `quant-bench harbor prepare` 会读取 `tasks/` 与 `examples/`，并将派生的滚动窗口配置放在 `harbor/.walk_forward/`。题包编号和矩阵路径保持不变。

## 环境

从源码仓库根目录运行。这里的命令面向 Linux、Docker Engine 和可写的 `/dev/shm`。验证环境使用 Python 3.12 和 Harbor 0.27.0。Quant Bench 与 Harbor 可以分别安装在独立虚拟环境，两个环境都需要能从当前仓库导入 `src/quant_bench`。本机需先安装所选智能体。完整矩阵要求 Pi、DataElf 和 DeepSeek Harness 三个可执行文件。

```bash
python -m pip install -e '.[us]'
export QB_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m venv .venv-harbor
.venv-harbor/bin/python -m pip install 'harbor==0.27.0'
export PATH="$PATH:$PWD/.venv-harbor/bin"
docker build -f src/quant_bench/research/Dockerfile.v1 -t quant-bench-research:1 src/quant_bench/research
docker build -t quant-bench-research:2 src/quant_bench/research
test -f run.yaml || cp run.example.yaml run.yaml
```

在私有 `run.yaml` 中填写 `runtime` 的原生程序路径、`harnesses` 的服务地址和环境变量引用。模型由矩阵选择。`snapshots.cn` 对应 `v2.0-cn-full`，`snapshots.us` 对应 `v2.0.1-us-sp500-vwap`。两者都指向含 `manifest.json` 的目录。可以分别使用 `QB_SNAPSHOT_CN` 和 `QB_SNAPSHOT_US` 覆盖。运行多市场矩阵前取消全局 `QUANT_BENCH_SNAPSHOT_DIR`。行情固定读取本地快照。在 `research` 下分别配置 `papers`、`news`、`announcements`、`reports` 和 `code` 的 SQLite 路径。旧配置仍可用 `research_corpus` 指向合并库。`research_online` 默认关闭，按需启用外部资料接口。题目开放资料工具与本地已有资料的覆盖范围是两件事。

## 按名称接入智能体

在现有 `run.yaml` 的 `harnesses` 下新增一项即可。下例使用项目内已安装的 Python 客户端，路径和环境变量按实际程序填写。

```yaml
harnesses:
  my_agent:
    type: external
    command: [python, ./agents/my_agent.py]
    model: DeepSeek-V4.1-Flash
    base_url: ${PJLAB_BASE_URL}
    api_key: ${PJLAB_API_KEY}
    max_tokens: 16384
    env:
      MY_AGENT_MODE: benchmark
```

保留已有的三项即可继续使用原配置。名称由英文字母、数字、下划线、点和连字符组成，首字符限字母、数字或下划线，不能以 `.yaml` 或 `.yml` 结尾。顶层 `harness` 可指定默认名称。选择顺序为命令行名称、`QUANT_BENCH_AGENT`、顶层 `harness`。也可以为已有启动方式另取名称，例如将 `fast_pi` 的 `type` 设为 `pi`。原有 `pi`、`dataelf`、`deepseekharness` 配置可以省略 `type`。运行结果按所选名称记录。

```bash
./run.sh my_agent --check-config
./run.sh my_agent
# 使用 run.yaml 的单道题，或复用既有矩阵的题目列表，仅运行指定的智能体
quant-bench harbor run my_agent --job-name my-first-job
quant-bench harbor run my_agent --matrix harbor/harbor-audit-18.json --job-name my-audit
```

检查配置不会启动智能体。其余命令会实际执行客户端，可能产生模型费用。Harbor 命令在结果目录写入 `<作业名>.json`，保留所选题目，只将智能体配置名和模型标识送入新矩阵。原矩阵不变。作业名应当唯一，复评使用该次生成的矩阵和冻结提交。启动时用 `--config` 或 `QUANT_BENCH_CONFIG` 切换配置文件。

### 外部客户端协议

* `command` 为参数列表，直接启动进程，不经 shell。可执行文件从 PATH 查找，带斜杠的相对可执行文件以及以 `./`、`../` 开头的路径参数从配置文件所在目录解析。工作目录是本场临时目录。使用明确的解释器路径可以选择独立的虚拟环境。
* 客户端从标准输入读到 EOF 获取 UTF-8 题面。解析环境变量 `QUANT_BENCH_MCP` 中的 JSON，使用其中的 `command` 和 `args` 启动 stdio MCP 服务并初始化连接。动态发现本题工具，最终调用 `submit_final`。只使用命令行参数接收题面，或只支持 HTTP MCP 的客户端，需要先适配该协议。
* `model`、`base_url`、`api_key`、`max_tokens` 可选，分别通过 `QUANT_BENCH_MODEL`、`QUANT_BENCH_BASE_URL`、`QUANT_BENCH_API_KEY`、`QUANT_BENCH_MAX_TOKENS` 提供。客户端负责将这些值用于模型请求。需要其他变量时，在 `env` 中显式提供字符串或 `${变量名}`，不能覆盖 `QUANT_BENCH_*` 和 `QB_*`。未选中的配置不要求提供凭据。密钥通过环境变量传入，不应放入命令行。
* 程序在宿主机运行，必须可信。子进程默认仅继承 PATH、LANG、HOME，另加上述配置和 MCP 连接信息。研究代码仍由基准工具在隔离容器运行。外部程序的原始标准输出和错误输出不会写入结果。若客户端支持统计总词元，可在最终提交的 MCP 请求元数据中传 `quant-bench/total_tokens`，否则用量留空。
* 仓库内 `tests/harbor_external.py` 提供最小客户端示例。配置好快照和镜像后，运行 `python tests/harbor_profile.py profile-test` 可在本地验证直跑、Harbor 和冻结复评，全程不请求模型。

## 调整单次模型输出上限

在 `run.yaml` 的 `harnesses.pi` 或 `harnesses.dataelf` 下设置 `max_tokens`，值为正整数。省略或设为 `null` 时沿用 Pi 模型设置。该选项只覆盖本次运行所选模型的 `maxTokens`，适用于 Harbor 和本地命令。DeepSeek Harness 使用独立的客户端，不接受这个字段。

如果 Pi 和 DataElf 共用示例中的 `&pi_model`，可将 `pi: *pi_model` 改为以下形式，让 Pi 单独使用 16,384 个词元。

```yaml
  pi:
    <<: *pi_model
    max_tokens: 16384
```

运行 `python -m quant_bench.cli run pi --config run.yaml --check-config` 可检查配置，无需调用模型。推理词元也可能计入单次输出，实际可用量还受剩余上下文和服务端限制。调整此值不会更改整题时间、试评次数或 Python 调用预算。

## 先验收，再选择真实实验

```bash
# 只使用本地确定性模型接口。保留真实的 Harbor、智能体、MCP、Docker 和评分器。
python tests/harbor_matrix.py smoke --tasks 0 --agents 0 1
# 检查正常退出、冻结后不退出、未提交和冻结后异常退出
python tests/harbor_exit_grace.py exit-grace-check
python tests/harbor_matrix.py matrix-local --concurrency 4
quant-bench harbor summarize runs/matrix-local --format table

# 七道诊断题的独立矩阵，三种智能体各跑一遍
python tests/harbor_matrix.py audit-local --diagnosis --concurrency 3

# 回归测试只在本地提供模型响应
QUANT_BENCH_DOCKER_TESTS=1 QUANT_BENCH_HARNESS_TESTS=1 python -m unittest discover -s tests -v
```

用新的作业名重跑。模拟接口按矩阵的模型标签选择固定行为，DeepSeek 标签走一次试评，GLM 标签直接冻结。脚本核查每种组合只出现一次、所有工具成功、主指标与奖励一致，并比较各题的指标和端到端逐日文件。

真实实验在独立维护的 `harbor/harbor-matrix.json` 中选择题包、智能体和模型。路径相对于启动目录。**下列完整命令会使用真实模型服务**，可先复制矩阵并删去不需要的行。

```bash
harbor run -c harbor/harbor-matrix.json --job-name daily-60 --plugin quant_bench.harbor.summary:ScoreTablePlugin
quant-bench harbor summarize runs/daily-60 --format table
```

Harbor 在每场直接启动原生进程。会话服务按题目创建 MCP、研究工作区和预算。首次成功冻结答案后，Harbor 和本地运行入口会等待智能体自行退出，最多 5 秒。提前退出可直接进入评分。超过 5 秒仍未退出时，运行器终止该智能体进程组，记录 `agent_stopped_after_freeze`，按正常提交进入隐藏评分。失败的提交不会启动计时，重复请求不会延长宽限期。未冻结答案仍沿用原研究时限，正常退出且未提交会记为未提交。结束后验证器读取本场 `quantbench/runs/<运行名>/submissions/final.json` 以及它指向的只读包。智能体和验证器的超时各预留 120 秒供环境准备和清理。`quant-bench run` 仍可用于本地调试。

`verifier/result.json` 包含指标、运行状态和计时，`verifier/reward.json` 的 `score` 取本题主指标。不同题型的原始分数量纲不同，应按题目分组。端到端按扣费后夏普比率排名，因子及模型指标用于分析。`quantbench/console.log` 和 `quantbench/runs/` 留给运行者排错。分享前检查对话、模型输出和数据许可。

仓库中的 `tests/harbor_external.py` 演示了第三方程序如何发现 MCP 工具、核对公开题面并直接提交。

旧版矩阵仍可选用 `quant_bench.harbor.agents:External`，把命令行参数列表传给 `kwargs.command`。程序从标准输入接收题面，读取 `QUANT_BENCH_MODEL` 和 `QUANT_BENCH_MCP`，后者为含 `command` 和 `args` 的 JSON。只向模型公开本场 MCP 工具，冻结答案后退出。原生程序在宿主机运行，应使用可信程序。模型生成的 Python 代码在禁网容器运行。

## 复评和对照实验

从已评分的端到端场次中选择一个冻结目录。下例的 `FROZEN` 应指向含 `task.json`、`snapshot-ref.json` 和 `submissions/` 的目录，`SNAPSHOT` 指向同一市场快照。

```bash
python -m quant_bench.evaluation.controls --task examples/end_to_end/cn_daily_001.yaml \
    --frozen-run "$FROZEN" --snapshot "$SNAPSHOT" --output runs/paired-cn
python -m quant_bench.harbor.replay --help
```

`controls.json` 保存原提交和三个对照。固定因子组用六个经典因子，固定模型组用智能体的私有因子。两组的岭回归均仅使用已成熟的训练期标签，均值、标准差和系数在训练期末固定，下游复用原策略。这样可以比较两组因子。对比固定模型组与原提交可以看模型替换的影响。等权组只替换组合策略，保留同样的费用和交易限制。各组结果只用于归因分析。

## English quick start

Run the commands above from the source checkout on Linux. Configure per-market snapshots, the local research image and native executables in a private `run.yaml`. The deterministic smoke command uses a local model endpoint. The standard Harbor command uses the configured providers and can incur charges. Keep the generated task packages in version control. Use a separate job name for each run. Harbor launches the harness directly, and its verifier reads the frozen submission. The `score` reward is the task's primary metric. Use the controls command on a trusted frozen end-to-end run for matched factor, model and allocation comparisons.
