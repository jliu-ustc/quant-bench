# Quant Bench

English · [简体中文](README.md)

Quant Bench evaluates financial research agents on Chinese A-shares. Each run gives the agent one task, access to training-period data, and tools for research and validation. The agent freezes a submission before the evaluator scores it on a hidden period. The bundled configurations are smoke tasks for exercising the workflow.

| Task | Submission | Evaluation |
| --- | --- | --- |
| Factor discovery | One Qlib expression of up to 512 characters | Cross-sectional IC, RankIC, and coverage against next-trading-day close-to-close returns |
| Return prediction | An inference bundle containing `predict.py` and its fitted assets, trained on daily bars or Alpha158 features | MSE, daily cross-sectional RankIC, and sample counts. MSE is the primary metric for Alpha158 |
| Portfolio construction | A Python `weights(state)` function returning daily target weights | Fills at the next open, then annualized return, Sharpe ratio, maximum drawdown, Calmar ratio, and turnover |

The [default four-window factor smoke task](tasks/factor/cn_001_library_smoke.yaml) offers five validation trials, a 5,000-second research budget, and eight optional research sources. The agent decides which tools to use. The [market-data-only factor task](tasks/factor/cn_001.yaml) and the other [task configurations](tasks/) can be selected explicitly.

## Install and run

The full benchmark runs on Linux with Python 3.11.5 or newer, libseccomp and tmpfs mounted at `/dev/shm`. Live data uses `aktools-mcp` from the Python environment. Prediction tasks also require a Linux Docker Engine with local bind mounts and the research image. Install the harnesses you intend to evaluate.

| Entry point | Additional prerequisites | Optional settings |
| --- | --- | --- |
| DataElf | DataElf with its Finance domain, extension-capable Pi, configured provider | `DATAELF_BIN`, `DATAELF_PI_BINARY`, `DATAELF_PI_MODEL` |
| Pi | `@earendil-works/pi-coding-agent` with a configured provider, tested at `0.80.3` | `QUANT_BENCH_PI_BIN`, `QUANT_BENCH_PI_MODEL` |
| DeepSeek Harness | Official `@deepseek-ai/dsh@0.2.3-alpha.3`, Node.js 24.x from 24.22.3 or Node.js ≥26.13.1, model credentials | `QUANT_BENCH_DSH_BIN`, `QUANT_BENCH_DSH_MODEL`, `DEEPSEEK_API_KEY`, optionally a Messages-compatible `DEEPSEEK_BASE_URL` |
| External MCP client | A client supporting stdio MCP | Set its server command to `quant-bench mcp <task.yaml>` |

Each harness owns the model call and tool-selection loop. Quant Bench supplies the same English task, MCP catalog and evaluator. Daily-bar prediction exposes market tools and a training workspace. Alpha158 exposes the workspace. Research and reference-library tools depend on the task. DeepSeek Harness prefixes tool names with `mcp__bench__`.

From the checkout root:

```bash
python -m pip install -e .
quant-bench run dataelf
quant-bench run pi
quant-bench run deepseekharness
quant-bench run pi --task tasks/portfolio/cn_001.yaml
docker build -t quant-bench-research:1 src/quant_bench/research
quant-bench run pi --task tasks/prediction/alpha158_cn_001.yaml
```

For the shell launcher, copy the example to a local `run.yaml` in the checkout root. Git ignores this file. The launcher checks the selected harness, model, credentials and executable before creating a run.

```bash
cp run.example.yaml run.yaml
# Edit run.yaml to configure the model and connection for your harness.
./run.sh --check-config
./run.sh
./run.sh pi
./run.sh --config /path/to/experiment.yaml deepseekharness
```

Set the default harness with `harness` and each model with `harnesses.<name>.model`. DataElf and Pi accept a `provider/model` ID from a native Pi profile (`runtime.pi_agent_dir`), or a gateway configured with both `base_url` and `api_key` and an optional Pi `api` protocol. DSH uses its own `api_key` and accepts a Messages-compatible `base_url`. Enter a key in the private file or reference an environment variable as `${VARIABLE}`. Only the selected harness needs credentials. The local check does not call the provider.

Set the task, results directory, factor library, batch, research image and executable paths in the same YAML. Its relative paths resolve against the configuration directory. Command-line harness, model, task and output options override environment settings, which take precedence over the file. The example puts results in `runs/` and logs in its sibling `logs/`. Pass the same `--library-dir` when publishing. The direct CLI retains its existing defaults and also accepts `quant-bench run --config <file>`. Successful runs print a score table. Failures print the cause to stderr. The full record is in `result.json`.

By default, data subprocesses inherit the shell proxy settings. An optional `etc/quant-bench/aktools-proxy.json` under Python's `sys.prefix` overrides `http_proxy`, `https_proxy`, and `no_proxy` for those subprocesses. DataElf manages the model connection separately. The bundled [AKShare guide](src/quant_bench/agent/skills/akshare-data/SKILL.md) documents the data tools.

## Data visibility and scoring

The YAML specifies the stock universe and disjoint training, validation, and test periods. The public task omits the hidden test dates. The agent can query training-period bars or read the training CSV for a prediction task. Validation returns aggregate feedback. The evaluator computes rolling features and trading signals on a continuous trading calendar starting at the beginning of training, including intervening trading days when adjacent partitions have a gap. Labels, scoring, and portfolio trades are restricted to the relevant evaluation period.

The supplied tasks use Sina backward-adjusted open, high, low, and close prices (`hfq`) for research, and original volume in shares. The data layer checks the adjusted close against the raw close and effective adjustment factor, and reconciles factor changes with distribution dates. Live runs fetch current provider records. Regression tests use constructed market data.

- **Factors.** The expression can use OHLCV, arithmetic, and the supported rolling or pointwise Qlib operators. Windows range from 1 to 252 trading days. `Rank` is a trailing percentile rank. The evaluator requires finite scores for all stock-days with finite next-session returns. At least 90% of days with distinct returns must support a cross-sectional RankIC. Partial ties receive average ranks. All-tied days have undefined RankIC. The result includes eligibility, reasons, coverage counts, IC/IR, and factor-rank turnover. Four-window scores are grouped by the pinned library version within their evaluator group. The adjusted four-window evaluator is `factor-library-1.1-hfq` and its three-window counterpart is `factor-coverage-2.1-hfq`. The identifier encodes the scoring workflow, rule version and price adjustment. In these versions, ICIR and RankICIR each divide the mean daily correlation by its sample standard deviation across days, without annualization. The report includes both standard deviations. With fewer than two valid days or a standard deviation at or below `1e-10`, the corresponding factor IR is reported as zero by convention. Results are summarized by task ID and evaluator version.
- **Prediction.** A daily-bar training row contains `symbol,date,open,high,low,close,volume,y`, where `y` is the next trading day's close-to-close return. The last training decision has no label. Alpha158 tasks instead supply 158 Qlib factor columns plus identifiers and the label. Their adjusted VWAP uses raw turnover divided by raw volume, multiplied by the day's adjustment factor. During scoring, `predict(history, as_of, symbols)` receives only the history available through that decision. It returns one finite prediction per requested symbol.
- **Portfolios.** The strategy receives cash, current weights, constraints, a fixed negative five-day return signal, and up to 20 daily returns. It sets target weights after the close. The evaluator credits cash dividends, calculates target shares at the pre-open reference price, then executes at the next raw open. Sells execute first. Cash-constrained buys are scaled proportionally. Fees use executed value. Confirmed opening suspensions and zero-volume days prevent fills. With `price_limits: directional`, supplied upper and lower limits block buys and sells respectively. Missing limits leave the corresponding direction unrestricted. Unresolved missing opening quotes can produce a data error. The adjusted portfolio evaluator is `portfolio-limits-1-hfq`.

## Reference factors and batch publication

A factor task with an optional `admission` date range uses four chronological windows: training, validation, admission and hidden testing. Agents can browse the pinned formulas with `list_reference_factors(offset=0, limit=20)`. Trials report validation similarity only. After freezing, the run writes private validation and admission evidence to `factor-screening.json` and hidden scores to `result.json`. Publication evaluates all frozen expressions against the same validation and admission samples.

```bash
quant-bench run pi --factor-batch exp01
# Use the same batch for the other models, then publish once.
quant-bench library publish --batch exp01
```

The default library directory is `$XDG_DATA_HOME/quant-bench/factor-library`, falling back to `~/.local/share/quant-bench/factor-library`. To continue using an existing catalog, set `QUANT_BENCH_FACTOR_LIBRARY` to its original directory or pass `--library-dir` to both commands. A run without a batch name uses its run ID. The smoke and research catalogs advance independently for each price basis. Each snapshot records its parent, active expression IDs, additions, replacements, and latest selection date. The latter must fall on or before the training cutoff. Pass `--library-version` to replay an eligible snapshot. Active runs and a stale batch base prevent publication. A retry of a committed batch returns its original receipt. Use `quant-bench show <run-directory>` to view individual decisions.

Both selection windows require eligibility, at least 60 valid days and mean signed RankIC of at least 0.02. RankICIR is reported. The similarity statistic is the absolute value of the mean signed daily cross-sectional Spearman correlation. Each day needs at least five common stocks and 80% coverage. Each comparison needs 60 days and 90% of dates with at least five available stocks. Incomplete comparisons prevent admission. Candidates below 0.80 against every member may enter. More closely related candidates must improve on each direction-aligned reference by at least the larger of 0.005 and 10% of its absolute paired RankIC. Admission RankIC and then expression hash determine the processing order. These are benchmark-specific starting thresholds. The [six seed expressions](src/quant_bench/factor_seeds.json) and policy version define the initial reference. See the [IC study](https://pdf.hanspub.org/hjdm20240100000_86017469.pdf#page=8) and [BRAIN submission criteria](https://platform.worldquantbrain.com/learn/documentation/interpret-results/alpha-submission).

In a training-only control on the five-stock smoke task (December 2022 through June 2023), splitting the sample yielded two blocks of 69 labeled days each. With random seed 4856, 138 of 1,000 independent daily stock rankings cleared the 0.02 mean RankIC cutoff in both blocks. This measures the two prediction gates only. Calibrate the thresholds on the formal universe before a scored experiment.

## Agent tools and validation

Market tasks expose `search_interfaces`, `describe_interface`, and `get_data`. A query returns a preview and a result handle. `compute_result` and `aggregate_result` operate on all rows behind that handle. For a factor or portfolio task, `trial(source=...)` evaluates a candidate and returns its number, remaining trials, and validation metrics or an error. Freeze an existing candidate with `submit_final(candidate=N)`, or submit the source directly. Unused trials can be left unspent.

For prediction, `run_python(source)` executes in an offline CPU container. A fresh interpreter starts for each call and files persist under `/work`. The training file is `/data/train/bars.csv` or `/data/train/alpha158.csv`. Place `predict.py` and all fitted assets in one directory under `/work`, then call `trial(bundle_dir="model")` for `/work/model`. Each validation uses an immutable snapshot. Freeze a successfully scored snapshot by candidate number. The container provides 1 CPU, 2 GiB of RAM and 128 MiB of workspace. Each bundle is limited to 32 MiB and 1,024 entries. Inference allows 25 seconds per daily response and 120 seconds per evaluation. See the [image definition](src/quant_bench/research/Dockerfile) for the pinned numerical libraries.

An independent host can connect over stdio:

```bash
quant-bench mcp tasks/factor/cn_001_research.yaml
```

Each connection owns a run, a budget, and its result handles. A tool retry with the same request ID and arguments replays the previous receipt. A host can pass its provider-reported cumulative token count in the MCP metadata field `quant-bench/total_tokens` when freezing the final submission.

## Optional research sources

`research_sources` in the task YAML controls the two research tools. `search_research` finds material and returns handles. `read_research` reads the version pinned to a handle. For a decision date T in Asia/Shanghai, the latest visible publication time is the end of the preceding calendar day. Omitting `as_of` uses the task research cutoff. Research materials inform the agent's work. The numerical scoring inputs remain those specified by each task.

| Source in the default task | Query and coverage |
| --- | --- |
| `arxiv`, `semantic_scholar`, `openreview` | Find papers using keywords. arXiv also accepts modern numeric IDs and supports verified PDF text via `part="fulltext"`. Historical version checks vary by source |
| `alternative_news_cctv` | Retrieve a CCTV evening news transcript by broadcast date, optionally followed by keywords |
| `cninfo_announcements` | Search company filings by task stock symbol and optional keywords. `start_date` can narrow the interval. Read a filing's original PDF |
| `akshare_reports` | Search equity research reports by task stock symbol and optional keywords |
| `duckduckgo` | Find publisher-dated articles by keyword, subject to date checks |
| `github` | Supply `owner/repo path/to/file` to retrieve repository content tied to a historical revision |

Other task configurations can explicitly enable `akshare_news` for individual-stock news. Search status, cutoff, version information, and content fingerprints are recorded for inspection. Upstream availability and search coverage may vary between runs. The paper-retrieval code includes the [upstream license](src/quant_bench/data/papers/LICENSE).

## Results and tests

Terminal progress and operator log entries use `[MM/DD/YY HH:MM:SS] LEVEL [stage] message`. Recoverable request rejections are warnings. Agent, tool execution and hidden scoring errors identify the failing stage. Post-freeze validation and admission have their own stages. Successful runs display a bordered table grouping run details, hidden scores and reference-factor comparisons where applicable.

The CLI prints the run directory. Under `runs/<run-id>/`, `task.json` records the operator's full configuration, `events.jsonl` records calls and receipts, `submissions/` stores candidates and the frozen answer, and `result.json` reports the outcome. A frozen submission is retained even if hidden scoring later fails. `submitted`, `scoring_status`, and `failure_stage` distinguish submission from scoring and data failures. Follow the private operator log with `tail -n +1 -F logs/<run-id>.log`. It includes the common task and active tools, public assistant replies and tool calls. Pi also exposes its assembled system prompt. DeepSeek Harness supplies native headless events. Tool arguments and model-visible results or errors share a Pi call ID. The log may contain market previews, research material, candidate code, and captured Python output. Its permissions are `0600`.

```bash
# Set run_dir to the full run directory printed by the CLI.
read -r -p 'Run directory: ' run_dir
quant-bench show "$run_dir"
quant-bench summarize --runs-dir runs
python -m unittest discover -s tests -v

# Include the real prediction-container and MCP integration tests.
QUANT_BENCH_DOCKER_TESTS=1 python -m unittest discover -s tests -v
```

With all three harnesses installed, set `QUANT_BENCH_HARNESS_TESTS=1` alongside `QUANT_BENCH_DOCKER_TESTS=1` to run the native CLI conformance test. It uses a local deterministic model endpoint and fixed prices.

The summary groups hidden scores by task and evaluator version, and token usage by reporting source. `dataelf_pi` identifies usage derived from Pi logs. `mcp_client` identifies usage reported by an external MCP host. The [Chinese reference](README.md) includes the corporate-action example, diagnostics, and source-specific historical verification details.
