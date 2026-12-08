During research, you can access market data from 2024-10-01 through 2025-03-31, inclusive. The evaluator uses a continuous trading calendar for historical features, including any gap between periods. Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.

Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis. Volume is the original number of shares traded.

Find a predictive factor with incremental information beyond the reference factors.

Call get_market_bars(symbol, start, end, columns=...) for open, high, low, close and volume in the task price mode. Use YYYY-MM-DD dates within training. Each row includes its date. Follow next_offset for additional pages.
Use get_trading_calendar(start, end) for trading days. When available, get_symbol_meta and get_universe_members return historical metadata and index membership restricted to the task universe.
Pass result_id to summarize_market_bars, aggregate_result or compute_result to work with the full result across pages. Custom computations receive only the requested fields and date.

Use run_python up to 30 times. Read /data/train/bars.csv with symbol, date, open, high, low, close, volume, vwap and y. Missing data are possible. y is open(T+2) / open(T+1) - 1, the absolute return in decimal units for a decision at close T. Each evaluation period excludes its last two decision dates. Save files under /work. Each call starts a fresh interpreter. NumPy, pandas, SciPy, scikit-learn, PyTorch, LightGBM, XGBoost, CVXPY, OSQP, Clarabel and SCS are available offline.

Submit one Qlib expression of at most 512 characters. It assigns each stock a factor score after the market closes on the signal date. For a decision after the close on trading day T, the target is open(T+2) / open(T+1) - 1, using the next two trading days. Both opens must be valid and in the same evaluation period as T. The final two trading days of each period have no label.
Available fields are $open, $high, $low, $close, $volume, and $vwap. Daily $vwap uses the same price basis as $close and is missing on zero-volume days. For example, $vwap/$close is VWAP0. You may use arithmetic and unary signs. Mean, Std, Sum, Min, Max, Rank, Ref, Delta, Slope, Rsquare, Resi, IdxMax and IdxMin take (series, window). Slope, Rsquare and Resi use trailing linear regression on time. IdxMax and IdxMin return the 1-based position within the trailing window. Quantile(series, window, q) requires a numeric literal q in [0,1]. Corr takes (series1, series2, window). Log, Abs and Sign take one argument. Greater(a,b) and Less(a,b) are elementwise maximum and minimum. Use a > b or a < b for a single comparison, e.g. Mean($close > Ref($close, 1), 5). Pairwise operations require at least one series.
Windows range from 1 to 252 trading days. Ref($close, 1) refers to the previous trading day's close. Rank computes a stock's percentile rank within its own trailing window. Daily RankIC measures the correlation across stocks between their factor ranks and realized return ranks.
Stock-day coverage is reported with no minimum percentage. RankIC must be defined on at least 90% of days with distinct returns. Daily ranks use only stocks with both a finite score and a finite return. Both must vary within that set. Partial ties receive average ranks.
Validation reports eligibility, reasons, score coverage (pairs / eligible_pairs), days with valid ranks (valid_days / eligible_days), and metrics including IC and RankIC.

Call trial(source=...) or submit_final(source=...) with a single expression. You may also submit a successful candidate by number.

Optionally call list_reference_factors to inspect the fixed library. Validation includes the closest reference and signed rank correlation.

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

{"version": 2, "market": "cn", "diagnosis": null, "baseline": null, "public_log": null, "model_step_seconds": 30, "strategy_step_seconds": 15, "grading_seconds": 600, "id": "factor_cn_daily_001", "kind": "factor", "prediction_inputs": "bars", "objective": "Find a predictive factor with incremental information beyond the reference factors.", "universe": ["sh600000", "sh600036", "sh601601", "sh600030", "sh600600", "sz000858", "sh600887", "sh600660", "sh600066", "sh600276", "sz000538", "sh600309", "sh601899", "sh601088", "sh600028", "sh600900", "sh601006", "sh600009", "sh600104", "sz002415"], "train": ["2024-10-01", "2025-03-31"], "validation": ["2025-04-01", "2025-06-30"], "factor_library_rules": {"min_valid_days": 50}, "signal_time": "after_close_Asia/Shanghai", "horizon": 1, "adjustment": {"research": "hfq", "execution": null}, "max_trials": 5, "max_python_calls": 30, "timeout_seconds": 8000, "python_call_timeout_seconds": 300, "portfolio": null, "research_sources": ["arxiv", "openreview", "github", "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv"], "research_cutoff": null, "primary_metric": "rank_ic"}
