# Quant Bench

English · [简体中文](README.md)

Quant Bench evaluates financial research agents on Chinese A-shares. Each run gives the agent one task, access to training-period data, and tools for research and validation. The agent freezes a submission before the evaluator scores it on a hidden period. The seven bundled configurations are smoke tasks for exercising the workflow.

| Task | Submission | Evaluation |
| --- | --- | --- |
| Factor discovery | One Qlib expression of up to 512 characters | Cross-sectional IC, RankIC, and coverage against next-trading-day close-to-close returns |
| Return prediction | An inference bundle containing `predict.py` and its fitted assets, trained on daily bars or Alpha158 features | MSE, daily cross-sectional RankIC, and sample counts. MSE is the primary metric for Alpha158 |
| Portfolio construction | A Python `weights(state)` function returning daily target weights | Fills at the next open, then annualized return, Sharpe ratio, maximum drawdown, Calmar ratio, and turnover |

The [default factor task](tasks/factor/cn_001_research.yaml) offers five validation trials, a 5,000-second research budget, and eight optional research sources. The agent decides which tools to use. The [market-data-only factor task](tasks/factor/cn_001.yaml) and the other [task configurations](tasks/) can be selected explicitly.

## Install and run

Use Linux with libseccomp, Python 3.11.5 or newer, and a tmpfs mounted at `/dev/shm`. Live market data comes from AKTools through its `aktools-mcp` executable. For the DataElf entry point, install and configure DataElf separately with its Finance domain, a Pi runtime that supports extension tools, and a working model provider. Clients that speak MCP can launch Quant Bench directly over stdio. Prediction tasks also require a Linux Docker Engine that can bind-mount local files.

On the configured `jiangs-dev` machine, run:

```bash
/mnt/shared-storage-user/evobox-share/liujiang/quant-bench/run.sh
```

The launcher defines the project root, default task, run directory, activation script, model, DataElf binary, and research image at the top. Its first positional argument can override the task. The two environments live under `/mnt/shared-storage-user/evobox-share/liujiang/envs/quant-bench/` and `/mnt/shared-storage-user/evobox-share/liujiang/envs/dataelf/`.

On another Linux host, start in the checkout root with the intended Python environment active:

```bash
repo_dir="$(pwd -P)"
python -m pip install -e "$repo_dir"
quant-bench run "$repo_dir/tasks/factor/cn_001_research.yaml"

# Run a portfolio task.
quant-bench run "$repo_dir/tasks/portfolio/cn_001.yaml"

# Build the image before running either prediction task.
docker build -t quant-bench-research:1 "$repo_dir/src/quant_bench/research"
quant-bench run "$repo_dir/tasks/prediction/cn_001.yaml"
quant-bench run "$repo_dir/tasks/prediction/alpha158_cn_001.yaml"
```

| Setting | Purpose |
| --- | --- |
| `DATAELF_BIN` | Path to the configured DataElf CLI. The direct CLI defaults to `dataelf` on the executable search path |
| `DATAELF_PI_MODEL` | Model identifier configured in DataElf |
| `AKTOOLS_MCP` | Override the default `aktools-mcp` executable next to the benchmark's Python interpreter |
| `QUANT_BENCH_IMAGE` | Local image to use for prediction research and inference |

By default, data subprocesses inherit the shell proxy settings. An optional `etc/quant-bench/aktools-proxy.json` under Python's `sys.prefix` overrides `http_proxy`, `https_proxy`, and `no_proxy` for those subprocesses. DataElf manages the model connection separately. The bundled [AKShare guide](src/quant_bench/agent/skills/akshare-data/SKILL.md) documents the data tools.

## Data visibility and scoring

The YAML specifies the stock universe and disjoint training, validation, and test periods. The public task omits the hidden test dates. The agent can query training-period bars or read the training CSV for a prediction task. Validation returns aggregate feedback. The evaluator computes rolling features and trading signals on a continuous trading calendar starting at the beginning of training, including intervening trading days when adjacent partitions have a gap. Labels, scoring, and portfolio trades are restricted to the relevant evaluation period.

The supplied tasks use Sina backward-adjusted open, high, low, and close prices (`hfq`) for research, and original volume in shares. The data layer checks the adjusted close against the raw close and effective adjustment factor, and reconciles factor changes with distribution dates. Live runs fetch current provider records. Regression tests use constructed market data.

- **Factors.** The expression can use OHLCV, arithmetic, and the supported rolling or pointwise Qlib operators. Windows range from 1 to 252 trading days. `Rank` is a trailing percentile rank. The evaluator requires finite scores for all stock-days with finite next-session returns. At least 90% of days with distinct returns must support a cross-sectional RankIC. Partial ties receive average ranks. All-tied days have undefined RankIC. The result includes eligibility, reasons, coverage counts, IC/IR, and factor-rank turnover. The current adjusted factor evaluator is `factor-coverage-2-hfq`. Results are summarized by task ID and evaluator version.
- **Prediction.** A daily-bar training row contains `symbol,date,open,high,low,close,volume,y`, where `y` is the next trading day's close-to-close return. The last training decision has no label. Alpha158 tasks instead supply 158 Qlib factor columns plus identifiers and the label. Their adjusted VWAP uses raw turnover divided by raw volume, multiplied by the day's adjustment factor. During scoring, `predict(history, as_of, symbols)` receives only the history available through that decision. It returns one finite prediction per requested symbol.
- **Portfolios.** The strategy receives cash, current weights, constraints, a fixed negative five-day return signal, and up to 20 daily returns. It sets target weights after the close. The evaluator credits cash dividends, calculates target shares at the pre-open reference price, then executes at the next raw open. Sells execute first. Cash-constrained buys are scaled proportionally. Fees use executed value. Confirmed opening suspensions and zero-volume days prevent fills. With `price_limits: directional`, supplied upper and lower limits block buys and sells respectively. Missing limits leave the corresponding direction unrestricted. Unresolved missing opening quotes can produce a data error. The adjusted portfolio evaluator is `portfolio-limits-1-hfq`.

## Agent tools and validation

Market tasks expose `search_interfaces`, `describe_interface`, and `get_data`. A query returns a preview and a result handle. `compute_result` and `aggregate_result` operate on all rows behind that handle. For a factor or portfolio task, `trial(source=...)` evaluates a candidate and returns its number, remaining trials, and validation metrics or an error. Freeze an existing candidate with `submit_final(candidate=N)`, or submit the source directly. Unused trials can be left unspent.

For prediction, `run_python(source)` executes in an offline CPU container. A fresh interpreter starts for each call and files persist under `/work`. The training file is `/data/train/bars.csv` or `/data/train/alpha158.csv`. Place `predict.py` and all fitted assets in one directory under `/work`, then call `trial(bundle_dir="model")` for `/work/model`. Each validation uses an immutable snapshot. Freeze a successfully scored snapshot by candidate number. The container provides 1 CPU, 2 GiB of RAM and 128 MiB of workspace. Each bundle is limited to 32 MiB and 1,024 entries. Inference allows 25 seconds per daily response and 120 seconds per evaluation. See the [image definition](src/quant_bench/research/Dockerfile) for the pinned numerical libraries.

An independent host can connect over stdio:

```bash
quant-bench mcp "$repo_dir/tasks/factor/cn_001_research.yaml"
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

The CLI prints the run directory. Under `runs/<run-id>/`, `task.json` records the operator's full configuration, `events.jsonl` records calls and receipts, `submissions/` stores candidates and the frozen answer, and `result.json` reports the outcome. A frozen submission is retained even if hidden scoring later fails. `submitted`, `scoring_status`, and `failure_stage` distinguish submission from scoring and data failures. Private operator logs live in the adjacent `logs/` directory and may include candidate source code and error output.

```bash
# Set run_dir to the full run directory printed by the CLI.
read -r -p 'Run directory: ' run_dir
quant-bench show "$run_dir"
quant-bench summarize --runs-dir "$repo_dir/runs"
python -m unittest discover -s "$repo_dir/tests" -v

# Include the real prediction-container and MCP integration tests.
QUANT_BENCH_DOCKER_TESTS=1 python -m unittest discover -s "$repo_dir/tests" -v
```

The summary groups hidden scores by task and evaluator version, and token usage by reporting source. `dataelf_pi` identifies usage derived from Pi logs. `mcp_client` identifies usage reported by an external MCP host. The [Chinese reference](README.md) includes the corporate-action example, diagnostics, and source-specific historical verification details.
