# QuantBench

QuantBench evaluates financial research agents on 60 tasks covering factor mining, strategy diagnosis, return prediction, portfolio construction, end-to-end research and strategy improvement. Harbor schedules each attempt. Agents use MCP tools to inspect permitted data, test candidates and submit an answer. A deterministic verifier scores the submission on held-out data.

Published tasks declare `kind` and `difficulty` at the top level. Use `diagnosis` for bug diagnosis and `strategy_improvement` for improving a working strategy. Seven momentum tasks supply a working strategy and its source training log. Agents may change signals, selection, sizing and execution. Strategies must pass a directional momentum test before receiving their median net Sharpe improvement across three independent quarters. Three rebalancing tasks accept a scalar adjustment fraction. Standalone portfolio tasks supply a required list at easy difficulty, ranks at medium difficulty and the current universe at hard difficulty. Rebalancing intervals count trading sessions. NAV is marked daily.

Each family has ten tasks under `tasks/`. The previous 70 tasks are archived in `Legacy/tasks/`. Hard factor tasks evaluate one frozen expression across three hidden quarters.

## Run the first window with Pi

On Linux, install Docker, Python 3.12 or later, and Pi. Check your authenticated provider and model with `pi --list-models`. Install the QuantBench package in the Python environment Harbor uses. From the source checkout run

```sh
python -m pip install . 'harbor==0.27.0'
docker build -t quant-bench-research:2 src/quant_bench/research/images/cpu
cp collect.example.yaml collect.yaml
quant-bench collect --config collect.yaml
cp run.example.yaml run.yaml
export QUANT_BENCH_PI_MODEL='provider/model'
quant-bench run --config run.yaml
```

Set `output` in `collect.yaml` to the snapshot directory and point `snapshots.cn` in `run.yaml` there. Relative paths resolve from the configuration file. Each entry in `data` selects a provider or an existing input. Market data is required. Papers, news and financial statements are optional. See `collect.example.yaml` for sources and parameters.

Set `provider/model` to the actual model. Collection fetches index membership, the trading calendar and price data from BaoStock. The example runs one easy factor-mining task. The experiment directory contains a summary and the fixed task packages. Each trial retains its final answer in `submission/` and its score in `verifier/result.json`.

## Matrices and grading retries

For every task type, the task YAML selects its research sources. For example, `research_sources: [arxiv, akshare_news]` enables papers and stock news. An omitted or empty list disables research materials. Use the databases bundled with the snapshot or configure external database paths under `research` in the run configuration. All 60 tasks authorize papers, news, announcements, analyst reports, historical code and financial statements. The financial statement tool requires a bundled database or an explicit `research.financials` path.

New experiments enable online retrieval by default. Set `research_online: false` to search only local databases. With a GPU backend configured, factor mining, return prediction, portfolio optimization, strategy improvement and end-to-end research offer GPU jobs by default. Blind diagnosis uses CPU. Set `gpu.enabled: false` for CPU-only runs. All methods share the experiment’s retrieval mode, databases and task-specific research deadlines. Experiment records, scores and summaries identify the retrieval mode so offline and online scores can be compared separately.

Each quarter averages its configured attempts before the three quarters are combined with equal weight. All attempts must have a valid score. Hard factor tasks use one frozen expression in every quarter and group before applying the stability penalty.

Each matrix group runs the product of `tasks`, `windows` and `methods`. Set `repeats` to request independent attempts. Task paths are relative to the configuration file. Each method names a trusted client configured under `harnesses`. To rescore a submitted trial after an infrastructure failure, use its original directory.

```sh
quant-bench grade --trial runs/<experiment>/<group>/<trial>
```

Each experiment pins both the market file digest and the cutoff date. A retry fails if the original cutoff was never recorded. After a score has been published, an infrastructure failure preserves it in QuantBench and Harbor and writes the failed attempt to `verifier/last_failed_retry.json`.

[中文](README.md)

Use `quant-bench factor-returns --trial <factor-trial> --trading-task <same-market-portfolio-task.yaml>` to compute net, equal-weight benchmark and active returns. Five-day factors include both daily and five-session rebalancing.
