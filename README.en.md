# QuantBench

QuantBench evaluates financial research agents on 66 tasks covering factor mining, strategy diagnosis, return prediction, portfolio construction and end-to-end research. Harbor schedules each attempt. Agents use MCP tools to inspect permitted data, test candidates and submit an answer. A deterministic verifier scores the submission on held-out data.

## Run the first window with Pi

On Linux, install Docker, Python 3.12 or later, and Pi. Check your authenticated provider and model with `pi --list-models`. Install the QuantBench package in the Python environment Harbor uses. From the source checkout run

```sh
python -m pip install . 'harbor==0.27.0'
docker build -t quant-bench-research:2 src/quant_bench/research/images/cpu
quant-bench snapshot build --market cn --universe csi300+csi500 \
  --start 2023-01-01 --end 2025-09-30 --output data/cn-wf1
cp run.example.yaml run.yaml
export QUANT_BENCH_PI_MODEL='provider/model'
quant-bench run --config run.yaml
```

Set `provider/model` to the actual model. Collection fetches index membership, the trading calendar and price data from BaoStock. The example runs one easy factor-mining task. The experiment directory contains a summary and the fixed task packages. Each trial retains its final answer in `submission/` and its score in `verifier/result.json`.

## Matrices and grading retries

Each matrix group runs the product of `tasks`, `windows` and `methods`. Set `repeats` to request independent attempts. Task paths are relative to the configuration file. Each method names a trusted client configured under `harnesses`. To rescore a submitted trial after an infrastructure failure, use its original directory.

```sh
quant-bench grade --trial runs/<experiment>/<group>/<trial>
```

[中文](README.md)

Use `quant-bench factor-returns --trial <factor-trial> --trading-task <same-market-portfolio-task.yaml>` to compute net, equal-weight benchmark and active returns. Five-day factors include both daily and five-session rebalancing.
