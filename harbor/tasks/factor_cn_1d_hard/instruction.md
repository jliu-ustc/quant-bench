During research, you can access market data from 2024-10-01 through 2025-03-31, inclusive. The evaluator uses a continuous trading calendar for historical features, including any gap between periods. Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.

Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis. Volume is the original number of shares traded.

Discover robust incremental rank information across periods and stock groups.

Call get_market_bars(symbol, start, end, columns=...) for open, high, low, close and volume in the task price mode. Use YYYY-MM-DD dates within training. Each row includes its date. Follow next_offset for additional pages.
Use get_trading_calendar(start, end) for trading days. When available, get_symbol_meta and get_universe_members return historical metadata and index membership restricted to the task universe.
Pass result_id to summarize_market_bars, aggregate_result or compute_result to work with the full result across pages. Custom computations receive only the requested fields and date.

Run Python offline in /work. /data/train/bars.csv has symbol, date, open, high, low, close, volume, vwap, y. At close T the target y is open(T+2) / open(T+1) - 1. The last 2 sessions of each independent window have no label. All opens use trading days. The same expression is scored across all three hidden quarters. No per-window parameters. Submit one Qlib expression up to 512 characters using trial(source=...) and submit_final(candidate=N) or directly submit_final(source=...).

Available fields are $open, $high, $low, $close, $volume, and $vwap. Daily $vwap uses the same price basis as $close and is missing on zero-volume days. For example, $vwap/$close is VWAP0. You may use arithmetic and unary signs. Mean, Std, Sum, Min, Max, Rank, Ref, Delta, Slope, Rsquare, Resi, IdxMax and IdxMin take (series, window). Slope, Rsquare and Resi use trailing linear regression on time. IdxMax and IdxMin return the 1-based position within the trailing window. Quantile(series, window, q) requires a numeric literal q in [0,1]. Corr takes (series1, series2, window). Log, Abs and Sign take one argument. Greater(a,b) and Less(a,b) are elementwise maximum and minimum. Use a > b or a < b for a single comparison, e.g. Mean($close > Ref($close, 1), 5). Pairwise operations require at least one series.
Windows range from 1 to 252 trading days. Ref($close, 1) refers to the previous trading day's close. Rank computes a stock's percentile rank within its own trailing window. Daily RankIC measures the correlation across stocks between their factor ranks and realized return ranks.

At least 100 stocks and 90% finite joint coverage per valid day. At least 90% valid days and 90% stock-day coverage in every required block and group. Minimum 45 valid days per hidden block, 22 per validation half. Constant scores are invalid. Top quintile and top minus bottom gross holding returns are diagnostics only.

Use list_reference_factors(offset=0, limit=100) for all fixed reference formulas. Daily incremental IC is the dot product of residuals after projecting both factor and return on all reference ranks by least squares. Center and unit-normalize cross-sectional average ranks before projection. Do not renormalize residuals.

Eligibility requires residual_variance_ratio >= 0.05 in validation and hidden scoring independently. This is the mean over valid days of the fraction of factor rank variance unexplained by all reference ranks together (1 - R^2), using the full universe before grouping. A redundant factor has no primary score. Pairwise similarities are diagnostics only.

Rank and residualize within each of two daily index cohorts. Score = equal mean of block/group mean incremental ICs minus 0.5 times their population standard deviation. Validation uses two chronological halves. Final scoring uses three independent quarters.

You may use up to 5 validation trials. The trial response gives the candidate number in candidate and the number of trials left in remaining. You may finalize with unused trials. To choose an existing candidate, use its number without rerunning it. When submit_final returns frozen, the answer is final. End the task.

run_python allows 30 calls, each limited to 300 seconds or the remaining research time, whichever is less. A timeout counts as one call. Files in /work persist. Check remaining_seconds and remaining_python_calls before retrying or submitting.

The universe is the daily union of these snapshot indices: csi300, csi500. Query get_universe_members separately for each index. Training rows and histories shown to your code include only membership days. Rolling formula features use continuous past quotes. Ranks and predictions use decision-day members with available prices. Future changes are private.

{"version": 2, "market": "cn", "diagnosis": null, "baseline": null, "public_log": null, "model_step_seconds": 30, "strategy_step_seconds": 15, "grading_seconds": 600, "id": "factor_cn_1d_hard", "kind": "factor", "prediction_inputs": "bars", "objective": "Discover robust incremental rank information across periods and stock groups.", "universe": "csi300+csi500", "train": ["2024-10-01", "2025-03-31"], "validation": ["2025-04-01", "2025-06-30"], "signal_time": "after_close_Asia/Shanghai", "horizon": 1, "adjustment": {"research": "hfq", "execution": null}, "max_trials": 5, "max_python_calls": 30, "timeout_seconds": 8000, "python_call_timeout_seconds": 300, "portfolio": null, "research_sources": [], "research_cutoff": null, "mining_rules": {"difficulty": "hard", "group_by": "index", "penalty": 0.5, "min_stocks": 100, "min_days": 45, "rule": "rank-mining-v2", "min_residual_variance_ratio": 0.05}, "primary_metric": "robust_incremental_ic"}
