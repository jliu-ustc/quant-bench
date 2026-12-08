During research, you can access market data from 2024-10-01 through 2025-03-31, inclusive. The evaluator uses a continuous trading calendar for historical features, including any gap between periods. Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.

Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis. Volume is the original number of shares traded.

Build a model forecasting absolute stock returns. Maximize mean daily cross-sectional RankIC.

Call get_market_bars(symbol, start, end, columns=...) for open, high, low, close and volume in the task price mode. Use YYYY-MM-DD dates within training. Each row includes its date. Follow next_offset for additional pages.
Use get_trading_calendar(start, end) for trading days. When available, get_symbol_meta and get_universe_members return historical metadata and index membership restricted to the task universe.
Pass result_id to summarize_market_bars, aggregate_result or compute_result to work with the full result across pages. Custom computations receive only the requested fields and date.

Use run_python up to 30 times. Read /data/train/features.csv with symbol, date, open, high, low, close, volume, Relative trading volume, Twenty-day momentum, Twenty-day return volatility, Open-to-close return, Five-day reversal, Close location in daily range and y. Missing data are possible. y is open(T+2) / open(T+1) - 1, the absolute return in decimal units for a decision at close T. Each evaluation period excludes its last two decision dates. Save files under /work. Each call starts a fresh interpreter. NumPy, pandas, SciPy, scikit-learn, PyTorch, LightGBM, XGBoost, CVXPY, OSQP, Clarabel and SCS are available offline.

Use list_reference_factors(offset=0, limit=20) to inspect the supplied factor definitions.

Supply predict.py and fitted assets relative to that module. Implement predict(history, as_of, symbols) returning a complete finite symbol-to-return dictionary. history is a pandas DataFrame of the same input features through as_of, with symbol and ISO date, without y. Forecast the T+1 to T+2 open return in decimal units. Reported metrics include RankIC, RankICIR, MSE (bp²), RMSE (bp). Each prediction has 30 seconds.

Use trial(bundle_dir="submission") to validate a directory relative to /work. Use submit_final(bundle_dir="submission") directly or submit_final(candidate=N) after a valid full trial. The bundle limit is 32 MiB. Each scoring pass starts fresh isolated processes with read-only assets.

You may use up to 5 validation trials. The trial response gives the candidate number in candidate and the number of trials left in remaining. You may finalize with unused trials. To choose an existing candidate, use its number without rerunning it. When submit_final returns frozen, the answer is final. End the task.

run_python allows 30 calls, each limited to 300 seconds or the remaining research time, whichever is less. A timeout counts as one call. Files in /work persist. Check remaining_seconds and remaining_python_calls before retrying or submitting.

Optional research sources. Use read_document(result_id=...) to read a returned version.
as_of is the decision date in Asia/Shanghai. Only material available by the end of the previous calendar day is visible. Omitting as_of uses the task's research cutoff.
Use search_papers(query, source='all') for papers.
Use search_news(query, source=...) for announcements, reports and news.
Use browse_code(repo, path) for historical repository files.
- arxiv: Research papers on arXiv. Search first versions by keyword or ID. Frozen collections also search indexed full text and support legacy IDs. Use read_document with part='fulltext' to read available text.
- openreview: Public paper submissions on OpenReview. Search by keywords.
- github: Historical repository files on GitHub. Pass 'owner/repo' and the file path separately.
- akshare_news: Stock news from AKShare. Use a task stock symbol followed by optional keywords.
- akshare_reports: Equity research reports from AKShare. Use a task stock symbol followed by optional keywords.
- cninfo_announcements: Company announcements filed with CNINFO. Use a task stock symbol followed by optional keywords. You may set start_date (YYYY-MM-DD).
- alternative_news_cctv: CCTV evening news transcripts. Use the broadcast date (YYYY-MM-DD) followed by optional keywords.

{"version": 2, "market": "cn", "diagnosis": null, "baseline": null, "public_log": null, "model_step_seconds": 30, "strategy_step_seconds": 15, "grading_seconds": 600, "id": "prediction_cn_daily_001", "kind": "prediction", "prediction_inputs": "mixed", "objective": "Build a model forecasting absolute stock returns. Maximize mean daily cross-sectional RankIC.", "universe": ["sh600000", "sh600036", "sh601601", "sh600030", "sh600600", "sz000858", "sh600887", "sh600660", "sh600066", "sh600276", "sz000538", "sh600309", "sh601899", "sh601088", "sh600028", "sh600900", "sh601006", "sh600009", "sh600104", "sz002415"], "train": ["2024-10-01", "2025-03-31"], "validation": ["2025-04-01", "2025-06-30"], "signal_time": "after_close_Asia/Shanghai", "horizon": 1, "adjustment": {"research": "hfq", "execution": null}, "max_trials": 5, "max_python_calls": 30, "timeout_seconds": 8000, "python_call_timeout_seconds": 300, "portfolio": null, "research_sources": ["arxiv", "openreview", "github", "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv"], "research_cutoff": null, "primary_metric": "rank_ic"}
