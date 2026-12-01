---
name: akshare-data
description: Query AKShare daily bars for Chinese A-shares in Quant Bench, compute statistics on complete results, and interpret data and backtest feedback.
---

## Query daily bars

Call `search_interfaces({"keyword":""})` to list available datasets. For a selected interface, call `describe_interface` and keep the returned `universe`, `period`, and `fields` for this run.

`get_data` retrieves one stock at a time. Use symbols and dates from the current task. For example:

```json
{"symbol":"sh600000","start":"2023-01-01","end":"2023-12-31","columns":["close","volume"]}
```

Select at least one of `open`, `high`, `low`, `close`, and `volume`. Each row already includes `date`. The response's `adjustment` field specifies the price basis. The supplied tasks use backward-adjusted prices (`hfq`) for open, high, low, and close. Volume is the original share count. A trading day can have a missing quote. Check prices on adjacent trading days when computing returns.

## Work with the complete result

Keep the symbol, date range, and selected columns for each `result_id`. `row_count` gives the full row count. `preview` shows up to the first eight rows. If the result has 242 rows and `preview_complete=false`, both of the following tools can still process all 242 rows:

- `aggregate_result` takes `result_id`, `column`, and `operation`. The supported operations are `mean`, `min`, `max`, `std`, `count`, and `sum`. For example, to average closes in a result that already contains all five fields, use `column="close"`.
- `compute_result` takes `result_id` and Python source defining `compute(rows)`. Each row contains the date and the requested columns. To count valid closes:

```python
def compute(rows):
    valid = sum(r["close"] is not None for r in rows)
    return {"rows": len(rows), "valid_close": valid}
```

Result IDs last for the current run. Fetch new data when changing symbols, extending the date range, or adding fields. You can reuse the existing result for a shorter period or a subset of its columns.

## Interpret feedback

- For `request_error`, check the symbol against the task universe, dates against the training period, and column names against the available fields. For an unknown result ID, check the original receipt. Retry with the corrected arguments.
- After a timeout or a temporary service interruption, you can retry the same request once while the run is open. If the failure persists, retain the interface name and the error.
- Portfolio orders fill at the next trading day's open. A confirmed opening suspension or a zero-volume day prevents fills. The supplied portfolio tasks use `price_limits: directional`. A buy is skipped at the upper limit and a sell at the lower limit. Historical returns and momentum predictions use backward-adjusted closes. Actual fills use unadjusted opening prices. Cash dividends are credited on the ex-dividend date according to record-date holdings before target shares are calculated. If an order needs a missing opening price, the evaluator checks historical suspension records. Feedback identifies the symbol and date when suspension status cannot be confirmed.

Use `trial` for validation feedback and `submit_final` to finalize as specified in the task. Market data queries and calculations on their results do not consume validation trials.

If the task enables CNINFO announcements, `search_research(source="cninfo_announcements", query="sh600036", start_date="2023-11-01", as_of="2023-12-31")` retrieves announcements available through the previous day. Pass the returned `result_id` to `read_research` to read the original PDF text.

For `alternative_news_cctv`, select a CCTV evening news transcript by its broadcast date, for example `search_research(source="alternative_news_cctv", query="2023-12-28", as_of="2023-12-29")`. Keywords may follow the date. A stock symbol is optional. Read the text with `read_research(result_id=...)`.

## Return prediction tasks

Use `run_python` to read `/data/train/bars.csv` for daily-bar tasks or `/data/train/alpha158.csv` for Alpha158 tasks. Daily bars come from this task's AKTools data session. The label `y` is the next trading day's close-to-close return. For internal validation, split by date and exclude training rows whose labels cross the split. Python calls share files under `/work`, so you can save scripts, train several models, and compare out-of-sample metrics. Inspect `exit_code` and `output` to diagnose failures.

Put the chosen model weights, fitted preprocessing state, and `predict.py` in one directory. Load assets via relative paths. You can test `predict(history, as_of, symbols)` in the training container and check for a finite prediction for every requested symbol. Use `trial(bundle_dir="model")` to obtain validation metrics and `submit_final(candidate=N)` to freeze a successfully evaluated version.
