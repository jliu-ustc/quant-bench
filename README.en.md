# Quant Bench

English · [简体中文](README.md)

Quant Bench evaluates research agents on Chinese and US equities. Harbor launches each native agent. Quant Bench supplies a scoped MCP session, a private Python workspace and a verifier. Agents can validate their work or freeze a submission directly.

The benchmark in `tasks/` contains 66 graded tasks, with 22 per difficulty level. These include [12 factor discovery tasks](docs/factor-mining.md), [12 return forecasting tasks](docs/gpu-prediction.md), [12 portfolio construction tasks](docs/portfolio.md), [18 blind strategy audits](docs/audit-levels.md) and [12 end-to-end research tasks](docs/end-to-end.md). The 14 tasks in [examples](examples/README.md) support demos, regression tests and historical replay.

The demos cover research, submission, hidden scoring and replay of frozen submissions. Testing how well the difficulty levels separate model performance and comparing models at scale are planned for a later stage.

| Task | Submission | Primary metric |
| --- | --- | --- |
| Factor discovery | One Qlib expression | RankIC, incremental IC or robust incremental IC |
| Return prediction | Inference code and fitted assets | Mean daily RankIC |
| Portfolio construction | Daily target weights and a discretionary cash position | Mean quarterly net mean–variance utility, with a realized-holdings risk constraint on hard tasks |
| Strategy diagnosis | Verdict, reproducer and repaired code or a rebalancing fraction | Audit score or median paired change in net Sharpe. Legacy tasks retain their metrics. |
| End-to-end research | Private factors, model and strategy | Net mean–variance utility of the full strategy, averaged equally across the three hidden quarters |

The [18-task audit matrix](docs/audit-levels.md) covers three difficulty levels with two clean controls per level. Run `python tests/harbor_matrix.py audit-fixture-18 --audit-18` to exercise it without paid model calls.

The [separate diagnosis matrix](docs/diagnosis.md) runs six blind audits and one constrained rebalancing task. Use `python tests/harbor_matrix.py audit-local --diagnosis` for deterministic local answers.

The ten default acceptance examples cover 20 symbols per market. Training runs from October 2024 through March 2025, validation covers Q2 2025 and hidden scoring covers Q3 2025. Graded portfolio tasks supply daily full-index return forecasts for one or five sessions.

See [Harbor setup](docs/harbor.md), [task authoring](docs/tasks.md) and the [acceptance report](docs/v3-acceptance.md). Test the 10 × 3 × 2 example matrix with the local deterministic provider first. A standard Harbor run uses the configured model services and may incur charges.

The V3 design uses task schema `version: 2` and image `quant-bench-research:2`. Three earlier examples remain available for historical replay. The four-period library workflow, reversal strategy and original Alpha158 table names below describe the earlier tasks.

## Install and run

The full benchmark runs on Linux with Python 3.11.5 or newer, libseccomp and tmpfs mounted at `/dev/shm`. Live data uses `aktools-mcp` from the Python environment. Prediction tasks also require a Linux Docker Engine with local bind mounts and the research image. Install the harnesses you intend to evaluate.

| Entry point | Additional prerequisites | Optional settings |
| --- | --- | --- |
| DataElf | DataElf with its Finance domain, extension-capable Pi, configured provider | `DATAELF_BIN`, `DATAELF_PI_BINARY`, `DATAELF_PI_MODEL` |
| Pi | `@earendil-works/pi-coding-agent` with a configured provider, tested at `0.80.3` | `QUANT_BENCH_PI_BIN`, `QUANT_BENCH_PI_MODEL` |
| DeepSeek Harness | Official `@deepseek-ai/dsh@0.2.3-alpha.3`, Node.js 24.x from 24.22.3 or Node.js ≥26.13.1, model credentials | `QUANT_BENCH_DSH_BIN`, `QUANT_BENCH_DSH_MODEL`, `DEEPSEEK_API_KEY`, optionally a Messages-compatible `DEEPSEEK_BASE_URL` |
| External MCP client | A client supporting stdio MCP | Set its server command to `quant-bench mcp <task.yaml>` |

Each harness owns the model call and tool-selection loop. Quant Bench supplies the same English task, MCP catalog and evaluator. Every prediction task provides a training workspace and optional daily-bar queries for task stocks within the training period. With Alpha158 or a custom factor library, the agent can study both factors and market data. During validation and hidden scoring, the model receives the selected factor columns through each decision date. Research and reference-library tools depend on the task. DeepSeek Harness prefixes tool names with `mcp__bench__`.

From the checkout root:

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

To add a trusted stdio MCP client, define a named `type: external` entry under `harnesses` in `run.yaml`. Use `./run.sh my_agent --check-config` and `./run.sh my_agent`. The same profile works with `quant-bench harbor run my_agent --job-name my-first-job`. The client reads the prompt from stdin and the MCP server command and arguments from `QUANT_BENCH_MCP`. See [the integration guide](docs/harbor.md#按名称接入智能体).

For the shell launcher, copy the example to a local `run.yaml` in the checkout root. Git ignores this file. The launcher checks the selected harness, model, credentials and executable before creating a run.

```bash
cp run.example.yaml run.yaml
# Edit run.yaml to configure the model and connection for your harness.
./run.sh --check-config
./run.sh
./run.sh pi
./run.sh --config /path/to/experiment.yaml deepseekharness
```

`runtime.market_data_concurrency` sets the maximum number of concurrent market reads per run. It accepts a positive integer and defaults to 8. Each run starts two dedicated market MCP processes on its first read and closes them on exit. Read-only requests retry up to twice after a disconnect or timeout.

Set the default harness with `harness` and each model with `harnesses.<name>.model`. DataElf and Pi accept a `provider/model` ID from a native Pi profile (`runtime.pi_agent_dir`), or a gateway configured with both `base_url` and `api_key` and an optional Pi `api` protocol. DSH uses its own `api_key` and accepts a Messages-compatible `base_url`. Enter a key in the private file or reference an environment variable as `${VARIABLE}`. Only the selected harness needs credentials. The local check does not call the provider.

Set the task, results directory, factor library, batch, research image and executable paths in the same YAML. Its relative paths resolve against the configuration directory. Command-line harness, model, task and output options override environment settings, which take precedence over the file. The example puts results in `runs/` and logs in its sibling `logs/`. Pass the same `--library-dir` when publishing. The direct CLI retains its existing defaults and also accepts `quant-bench run --config <file>`. Successful runs print a score table. Failures print the cause to stderr. The full record is in `result.json`.

By default, data subprocesses inherit the shell proxy settings. An optional `etc/quant-bench/aktools-proxy.json` under Python's `sys.prefix` overrides `http_proxy`, `https_proxy`, and `no_proxy` for those subprocesses. DataElf manages the model connection separately. The bundled [AKShare guide](src/quant_bench/agent/skills/akshare-data/SKILL.md) documents the data tools.

## Historical examples and scoring

The YAML specifies the stock universe and disjoint training, validation, and test periods. The public task omits the hidden test dates. The agent can query training-period bars or read the training CSV for a prediction task. Validation returns aggregate feedback. The evaluator computes rolling features and trading signals on a continuous trading calendar starting at the beginning of training, including intervening trading days when adjacent partitions have a gap. Labels, scoring, and portfolio trades are restricted to the relevant evaluation period.

The supplied tasks use backward-adjusted open, high, low, and close prices (`hfq`) and original volume in shares. For Ninebot (`sh689009`), daily adjusted quotes come directly from BaoStock and `backAdjustFactor` applies from its effective date. Other stocks use Sina. The data layer checks the adjusted close against the raw close and effective adjustment factor, and reconciles factor changes with distribution dates. Live runs fetch current provider records. Regression tests use constructed market data.

The default `v2.0-cn-full` snapshot stores one daily row per symbol and trading date with 19 fields.

| Group | Columns |
| --- | --- |
| Identity | `market`, `symbol`, `date` |
| Unadjusted quotes | `raw_open`, `raw_high`, `raw_low`, `raw_close` |
| Backward-adjusted quotes and multiplier | `hfq_open`, `hfq_high`, `hfq_low`, `hfq_close`, `hfq_factor` |
| Trading activity | `volume`, `amount` |
| Trading controls and status | `limit_up`, `limit_down`, `no_price_limit`, `suspended`, `source_row_missing` |

Four companion tables cover the calendar, historical index membership, suspensions and point-in-time security metadata. Adjusted VWAP is computed on request as `amount / volume * hfq_factor` and is undefined on suspended or zero-volume days. Default builds omit fundamentals, share counts, index weights, distribution records and Qlib binaries. Use `--with-qlib` to export Qlib binaries during a build. The reader still accepts legacy snapshots.

Set `snapshot_dir` in `run.yaml` to the directory containing `manifest.json`. Configure each type of research material separately. Relative paths start at the YAML file's directory.

```yaml
research:
  papers: research/papers/v1.0.sqlite
  news: research/news/v1.0.sqlite
  announcements: research/announcements/v1.0.sqlite
  reports: research/reports/v1.0.sqlite
  code: research/code/v1.0.sqlite
```

Tasks control the available sources. With `research` present, missing or null entries skip that local database and do not fall back to the combined or embedded corpus. The cache remains available. External lookup requires `research_online`. Both search and full text respect the task cutoff. Use `quant-bench mcp <task.yaml> --config run.yaml` for task MCP without a harness.

To migrate a combined database, run `quant-bench snapshot split-research --base research/old.sqlite --output research`. It leaves the input intact and prints a path for each type present, including `web` for historical web pages. Older configurations can still use `research_corpus`. An explicit `--research-corpus` argument or `QUANT_BENCH_RESEARCH_CORPUS` environment variable selects a combined database for replay.

Run `python scripts/collect_cctv.py --help` and `python scripts/collect_eastmoney.py --help` for the CCTV and Eastmoney bulk collectors. Keep collection checkpoints separate from frozen databases.

- **Factors.** The expression can use OHLCV, arithmetic, and the supported rolling or pointwise Qlib operators. Windows range from 1 to 252 trading days. `Rank` is a trailing percentile rank. Daily IC and RankIC use stocks with both a finite score and a finite return from the open on T+1 to the open on T+2. Both series must vary across those stocks. Stock-day coverage is reported without a minimum percentage. At least 90% of days with distinct returns must support a cross-sectional RankIC. Partial ties receive average ranks. All-tied days have undefined RankIC. The result includes eligibility, reasons, coverage counts, IC/IR, and factor-rank turnover. Four-window scores are grouped by the pinned library version within their evaluator group. The adjusted four-window evaluator is `factor-library-2-hfq` and its three-window counterpart is `factor-coverage-3-hfq`. The identifier encodes the scoring workflow, rule version and price adjustment. In these versions, ICIR and RankICIR each divide the mean daily correlation by its sample standard deviation across days, without annualization. The report includes both standard deviations. With fewer than two valid days or a standard deviation at or below `1e-10`, the corresponding factor IR is reported as zero by convention. Results are summarized by task ID and evaluator version.
- **Prediction.** A daily-bar training row contains `symbol,date,open,high,low,close,volume,y`, where `y` is the return following a decision after the close on T, `open(T+2) / open(T+1) - 1`. Both factor and prediction tasks require a close on T and valid opening prices on the next two trading days in the same partition. Missing opens are never skipped. The last two trading days in each partition have no label. Alpha158 tasks instead supply 158 Qlib factor columns plus identifiers and the label. Their adjusted VWAP uses raw turnover divided by raw volume, multiplied by the day's adjustment factor. During scoring, `predict(history, as_of, symbols)` receives only the history available through that decision. It returns one finite prediction per requested symbol. Maximize the mean signed daily Spearman correlation with realized returns. Each valid day needs at least three paired stocks and variation in both series. Zero valid days yield a null primary score. For decimal returns, one basis point (bp) is 0.0001. Validation and hidden results retain raw MSE (`mse`) and report `mse_bps2 = mse × 100,000,000` and `rmse_bps = sqrt(mse) × 10,000`. The evaluator versions `prediction-rankic-2-hfq` and `prediction-rankic-2-raw` group runs under the new objective.
- **Portfolios.** The strategy receives cash, current weights, constraints, a fixed negative five-day return signal, and up to 20 daily returns. It sets target weights after the close. Existing holdings earn the backward-adjusted overnight return. At the next open, targets use pre-fee opening NAV. Sells execute first and buys share available cash proportionally. Actual holdings then earn the backward-adjusted intraday return. Fees apply to executed value. Confirmed opening suspensions and zero-volume days prevent fills. With `price_limits: directional`, supplied upper and lower limits block buys and sells respectively. Missing limits leave the corresponding direction unrestricted. Unresolved missing opening quotes can produce a data error. Directional checks use the unadjusted opening price. The evaluator is `portfolio-weights-1-hfq`.

## Reference factors and batch publication

Factor mining reads the exact JSON snapshot named by `factor_library_path`, resolved from the task YAML directory. An omitted or null path selects ordinary factor scoring, even when admission dates are present. A snapshot alone enables reference lookup and validation similarity. Adding an `admission` date range also enables batch registration and publication. Agents can browse the pinned formulas with `list_reference_factors(offset=0, limit=20)`. Trials report validation similarity only. After freezing, the run writes private validation and admission evidence to `factor-screening.json` and hidden scores to `result.json`. Publication evaluates all frozen expressions against the same validation and admission samples.

```bash
quant-bench run pi --task examples/factor/cn_next_day_rank_001.yaml --factor-batch exp01
# Use the same batch for the other models, then publish once.
quant-bench library publish --batch exp01
```

The writable publication store is configured separately from the task input. A source checkout uses its `factor-library/` directory by default. An existing catalog in the user data directory takes precedence for compatibility. Installed distributions use `$XDG_DATA_HOME/quant-bench/factor-library` or `~/.local/share/quant-bench/factor-library`. Set `QUANT_BENCH_FACTOR_LIBRARY` or pass `--library-dir` to select a different root.

Each feature snapshot contains all its ordered factor definitions. The standard library is `alpha158.json`. Publications write `research/<selection-date>_<sha256>.json` or `smoke/<selection-date>_<sha256>.json` when membership changes. The initial library uses `seed_<sha256>.json`. The publication receipt contains the relative `snapshot_path`. Previous snapshots stay available and an unchanged membership reuses its version. The catalog indexes versions and each batch retains its admission evidence. Run `quant-bench library migrate --library-dir <directory>` to materialize older split manifests and definitions. Joining or publishing a batch also performs this migration. Existing files, version IDs and receipts remain usable.

The optional four-period factor example uses 6/3/3/3 calendar months for training, validation, admission and hidden testing. Its task ID is `factor_cn_next_day_rank_001` to keep scores separate from earlier windows. Edit the four date ranges in the task YAML for other schedules. Set `factor_library_rules.min_valid_days` to a positive integer. The benchmark factor task sets 50, and four-window tasks that omit it use 60. The batch pins this rule at creation. Both selection windows require eligibility, the configured minimum number of valid days and mean signed RankIC of at least 0.02. RankICIR is reported. The similarity statistic is the absolute value of the mean signed daily cross-sectional Spearman correlation. Each day needs at least five common stocks and 80% coverage. Similarity and paired upgrade comparisons both need the configured day minimum and 90% of dates with at least five available stocks. Incomplete comparisons prevent admission. Candidates below 0.80 against every member may enter. More closely related candidates must improve on each direction-aligned reference by at least the larger of 0.005 and 10% of its absolute paired RankIC. Admission RankIC and then expression hash determine the processing order. These are benchmark-specific starting thresholds. The [six seed expressions](src/quant_bench/factor_seeds.json) and policy version define the initial reference. See the [IC study](https://pdf.hanspub.org/hjdm20240100000_86017469.pdf#page=8) and [BRAIN submission criteria](https://platform.worldquantbrain.com/learn/documentation/interpret-results/alpha-submission).

In a training-only control on the previous five-stock smoke task (December 2022 through June 2023), splitting the sample yielded two blocks of 69 labeled days each. With random seed 4856, 138 of 1,000 independent daily stock rankings cleared the 0.02 mean RankIC cutoff in both blocks. This measures the two prediction gates only. Calibrate the thresholds on the formal universe before a scored experiment.

## Agent tools and validation

The native runner, Harbor and `quant-bench mcp <task.yaml>` share one MCP server. In a benchmark, daily bars cover the task stocks and training dates, including the final day. Use `get_market_bars` with `next_offset` for pagination. The tools `compute_result`, `aggregate_result` and `summarize_market_bars` operate on the complete result.

For standalone research without submission or grading tools, run the server over stdio. The decision day is excluded.

```bash
quant-bench gateway --cutoff 2025-01-01 --snapshot /path/to/snapshot --corpus /path/to/research.sqlite --cache-mode offline_only
```

Standalone research allows network access by default. Snapshot evaluations default to offline operation. Set `research_online: true` or pass `--research-online` to enable external document lookup while keeping benchmark prices and grading frozen. Set `research_cache` or pass `--research-cache` to use an optional SQLite cache.

For factor tasks and legacy portfolio tasks, `trial(source=...)` evaluates a candidate and returns its number, remaining trials, and validation metrics or an error. Freeze an existing candidate with `submit_final(candidate=N)`, or submit the source directly. Unused trials can be left unspent.

For prediction, `run_python(source)` executes in an offline CPU container. A fresh interpreter starts for each call and files persist under `/work`. Legacy tasks default to 15 Python calls. Daily tasks default to 30 calls, or 60 for end-to-end research. Set `max_python_calls` in the task YAML to override the default. Executed scripts count even if they fail. Replaying a recorded request ID returns its original receipt. The `remaining_python_calls` field reports the balance. Market queries, validation trials and final submission use no Python executions. The task provides `/data/train/bars.csv`, `/data/train/alpha158.csv`, or `/data/train/features.csv` according to its inputs. Place `predict.py` and all fitted assets in one directory under `/work`, then call `trial(bundle_dir="model")` for `/work/model`. Each validation uses an immutable snapshot. Freeze a directory directly with `submit_final(bundle_dir="model")` or select a successful full trial by candidate number. The container provides 1 CPU, 2 GiB of RAM and 128 MiB of workspace. Each bundle is limited to 32 MiB and 1,024 entries. Legacy inference allows 25 seconds per daily response and 120 seconds per evaluation. The new defaults are given in the [task guide](docs/tasks.md). See the [image definition](src/quant_bench/research/Dockerfile) for the pinned numerical libraries.

In a prediction task, select a feature snapshot by absolute path or a path relative to the task YAML. Omitting the path selects daily bars. For older YAML files, replace `prediction_inputs: alpha158` with the path to the standard JSON.

```yaml
factor_library_path: ../../factor-library/alpha158.json
```

Use the same field for a published snapshot or a custom JSON file. A custom file contains an ordered list of factors and a selection cutoff on or before the end of training. Factor names must be unique. The columns `symbol`, `date` and `y` are reserved. Formulas can use the mining expression subset or verbatim formulas from the pinned Alpha158 library.

```json
{"schema_version":1,"selected_through":"2023-06-30","factors":[
  {"id":"mom5","name":"momentum_5d","source":"$close / Ref($close, 5) - 1"}
]}
```

Training, validation and hidden testing use the same ordered features. Inference receives history only through the decision date. Each run saves `feature-library.json` and records its digest in `feature_library_hash`. Score summaries group runs by the feature library digest.

An independent host can connect over stdio:

```bash
quant-bench mcp examples/factor/cn_next_day_rank_001.yaml
```

Each connection owns a run, a budget, and its result handles. A tool retry with the same request ID and arguments replays the previous receipt. A host can pass its provider-reported cumulative token count in the MCP metadata field `quant-bench/total_tokens` when freezing the final submission.

## Optional research sources

`research_sources` in the task YAML enables `search_papers`, `search_news` and `browse_code` by source. `read_document` reads the version pinned to a handle. For a decision date T in Asia/Shanghai, the latest visible publication time is the end of the preceding calendar day. Omitting `as_of` uses the task research cutoff. Research materials inform the agent's work. The numerical scoring inputs remain those specified by each task.

| Source in the default task | Query and coverage |
| --- | --- |
| `arxiv`, `openreview` | Find papers using keywords. The offline arXiv collection supports full-text search, modern and legacy IDs, and paginated Markdown via `part="fulltext"`. Historical version checks vary by source |
| `alternative_news_cctv` | Retrieve a CCTV evening news transcript by broadcast date, optionally followed by keywords |
| `cninfo_announcements` | Search company filings by task stock symbol and optional keywords. `start_date` can narrow the interval. Read a filing's original PDF |
| `akshare_reports` | Search equity research reports by task stock symbol and optional keywords |
| `github` | Pass `repo` and `path` separately to retrieve repository content tied to a historical revision |

Other task configurations can explicitly enable `akshare_news` for individual-stock news. Search status, cutoff, version information, and content fingerprints are recorded for inspection. Upstream availability and search coverage may vary between runs. The paper-retrieval code includes the [upstream license](src/quant_bench/data/papers/LICENSE).

### Build a local arXiv collection

The screening script uses [Cornell's arXiv metadata snapshot 315](https://www.kaggle.com/datasets/Cornell-University/arxiv/versions/315). It selects 14,411 papers across q-fin.PM, TR, ST, CP and RM and additional papers that match quantitative topics in a financial context. The metadata snapshot defines membership. The evaluator uses the first version's title, authors, abstract and text. The visibility boundary is midnight in New York on the first day after the initial announcement month. The Shanghai decision cutoff still applies.

Set `research.papers` to an existing paper database or use `null` for a first build. This example uses the `research/` directory. Provide a [MinerU precision API token](https://mineru.net/apiManage/docs) through `MINERU_API_KEY` in the builder environment only. Keep credentials out of the repository.

```bash
python scripts/screen_arxiv.py /path/to/metadata.zip research/arxiv
quant-bench papers build
quant-bench papers status
quant-bench papers retry
```

Pass `--root research --base research/old.sqlite` to specify paths explicitly. The builder samples 100 papers across years and categories. It extracts HTML locally and sends PDFs to MinerU when HTML is missing or has broken structure or formulas. Once at least 95% of the sample succeeds with both routes represented, collection continues automatically. Four workers fetch metadata and HTML from export.arxiv.org and PDFs from arxiv.org. Requests start at least three seconds apart, with at least 15 seconds between PDF starts. Status reports lifetime and trailing ten-minute throughput and uses the latter for its ETA. The collector allows up to 200 outstanding MinerU files, with at most 50 per batch and eight upload workers. It keeps polling the original batches and frees one slot per completed file. Run build again to resume from cached files and outstanding batches. Run retry to reprocess failures.

The builder keeps originals, Markdown, progress, logs and `report.json` under `research/arxiv/`. The independent `research/papers/v2.0.sqlite` replaces arXiv records and retains OpenReview and Semantic Scholar papers. Further releases increment the minor version and keep earlier files. Pass `--activate` to run the Docker-enabled regression suite before publication and update only `research.papers` on success. For a long build, use tmux and put `TMPDIR` on a local disk with room for the working database. Evaluations only need the frozen SQLite file. Check each paper's license before sharing text or originals.

## Results and tests

Terminal progress and operator log entries use `[MM/DD/YY HH:MM:SS] LEVEL [stage] message`. Recoverable request rejections are warnings. Agent, tool execution and hidden scoring errors identify the failing stage. Post-freeze validation and admission have their own stages. Successful runs display a bordered table grouping run details, hidden scores and reference-factor comparisons where applicable.

The run directory and its log share the name `<task-type>_YYYYMMDD_HHMMSS` in the host’s local time, for example `prediction_20261202_213045`. If a name is already taken, the run waits for the next available second. The CLI prints the run directory. Under `runs/<run-id>/`, `task.json` records the operator's full configuration, `events.jsonl` records calls and receipts, `submissions/` stores candidates and the frozen answer, and `result.json` reports the outcome. A frozen submission is retained even if hidden scoring later fails. `submitted`, `scoring_status`, and `failure_stage` distinguish submission from scoring and data failures. Follow the private operator log with `tail -n +1 -F logs/<run-id>.log`. It includes the common task and active tools, public assistant replies and tool calls. Pi also exposes its assembled system prompt. DeepSeek Harness supplies native headless events. Tool arguments and model-visible results or errors share a Pi call ID. The log may contain market previews, research material, candidate code, and captured Python output. Its permissions are `0600`.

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

## Running the published Harbor tasks

Graded tasks live in `tasks/<kind>/`, examples live in `examples/<kind>/`, and each generated Harbor package lives in `harbor/tasks/<task-id>/`. After configuring the harness, research image and Quant Bench Python interpreter, run the shipped matrix **from the repository root**. Harbor resolves its relative paths against the working directory. Moving the checkout requires no regeneration.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export QB_PYTHON="$(command -v python)"
harbor run -c harbor/harbor-pi-portfolio.json --job-name pi-portfolio
# Full matrix; results are written under runs/ in this checkout.
harbor run -c harbor/harbor-matrix.json --job-name quantbench-60
```

After adding or editing a task YAML, run `quant-bench harbor prepare` to regenerate the task packages. Maintain the experiment separately in `harbor/harbor-matrix.json`. Select packages in `tasks`, list harness and model combinations in `agents`, and set parallelism with `n_concurrent_trials`. Harbor reads this file when the job starts. Each package’s `instruction.md` includes the stock universe, public dates, tools and submission rules. Harbor and standalone MCP use the published text verbatim by default. To include an additional public guide, pass `--skill` when preparing the packages.

The supplied configurations select the host verifier `quant_bench.harbor.verifier:QuantBenchVerifier`. For a custom job, set `verifier.import_path` to that value. The grader reads each trial’s frozen `quantbench/runs/<run>/submissions/final.json` and the selected submission bundle directly.

For another harness, select `quant_bench.harbor.agents:External` and set `kwargs.command` to its executable and argument list. It receives the published prompt on stdin, the model name in `QUANT_BENCH_MODEL`, and the stdio MCP server configuration (JSON with `command` and `args`) in `QUANT_BENCH_MCP`. Expose only the advertised tools to the model and exit after `submit_final`.
