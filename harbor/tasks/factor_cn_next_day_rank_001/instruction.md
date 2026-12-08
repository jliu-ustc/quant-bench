During research, you can access market data from 2024-07-01 through 2024-12-31, inclusive. The evaluator uses a continuous trading calendar for historical features, including any gap between periods. Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.

Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis. Volume is the original number of shares traded.

Call get_market_bars(symbol, start, end, columns=...) for open, high, low, close and volume in the task price mode. Use YYYY-MM-DD dates within training. Each row includes its date. Follow next_offset for additional pages.
Use get_trading_calendar(start, end) for trading days. When available, get_symbol_meta and get_universe_members return historical metadata and index membership restricted to the task universe.
Pass result_id to summarize_market_bars, aggregate_result or compute_result to work with the full result across pages. Custom computations receive only the requested fields and date.

Submit one Qlib expression of at most 512 characters. It assigns each stock a factor score after the market closes on the signal date. For a decision after the close on trading day T, the target is open(T+2) / open(T+1) - 1, using the next two trading days. Both opens must be valid and in the same evaluation period as T. The final two trading days of each period have no label.
Available fields are $open, $high, $low, $close, $volume, and $vwap. Daily $vwap uses the same price basis as $close and is missing on zero-volume days. For example, $vwap/$close is VWAP0. You may use arithmetic and unary signs. Mean, Std, Sum, Min, Max, Rank, Ref, Delta, Slope, Rsquare, Resi, IdxMax and IdxMin take (series, window). Slope, Rsquare and Resi use trailing linear regression on time. IdxMax and IdxMin return the 1-based position within the trailing window. Quantile(series, window, q) requires a numeric literal q in [0,1]. Corr takes (series1, series2, window). Log, Abs and Sign take one argument. Greater(a,b) and Less(a,b) are elementwise maximum and minimum. Use a > b or a < b for a single comparison, e.g. Mean($close > Ref($close, 1), 5). Pairwise operations require at least one series.
Windows range from 1 to 252 trading days. Ref($close, 1) refers to the previous trading day's close. Rank computes a stock's percentile rank within its own trailing window. Daily RankIC measures the correlation across stocks between their factor ranks and realized return ranks.
Stock-day coverage is reported with no minimum percentage. RankIC must be defined on at least 90% of days with distinct returns. Daily ranks use only stocks with both a finite score and a finite return. Both must vary within that set. Partial ties receive average ranks.
Validation reports eligibility, reasons, score coverage (pairs / eligible_pairs), days with valid ranks (valid_days / eligible_days), and metrics including IC and RankIC.

You may call list_reference_factors(offset=0, limit=20) to inspect the fixed reference formulas. Validation trials report the closest reference, signed mean daily rank correlation and comparable days on validation data. Each comparison requires at least 50 valid days and 90% of comparable days. If library admission is enabled, only the final frozen expression is considered.

You may call trial(source=...) to evaluate a candidate on the validation period. To finalize a previously evaluated version, call submit_final(candidate=N). To finalize source directly, call submit_final(source=...). Supply exactly one of these arguments.

You may use up to 5 validation trials. The trial response gives the candidate number in candidate and the number of trials left in remaining. You may finalize with unused trials. To choose an existing candidate, use its number without rerunning it. When submit_final returns frozen, the answer is final. End the task.

Optional research sources. Use read_document(result_id=...) to read a returned version.
as_of is the decision date in Asia/Shanghai. Only material available by the end of the previous calendar day is visible. Omitting as_of uses the task's research cutoff.
Use search_papers(query, source='all') for papers.
Use search_news(query, source=...) for announcements, reports and news.
Use browse_code(repo, path) for historical repository files.
- arxiv: Research papers on arXiv. Search first versions by keyword or ID. Frozen collections also search indexed full text and support legacy IDs. Use read_document with part='fulltext' to read available text.
- openreview: Public paper submissions on OpenReview. Search by keywords.
- github: Historical repository files on GitHub. Pass 'owner/repo' and the file path separately.
- cninfo_announcements: Company announcements filed with CNINFO. Use a task stock symbol followed by optional keywords. You may set start_date (YYYY-MM-DD).
- akshare_reports: Equity research reports from AKShare. Use a task stock symbol followed by optional keywords.
- alternative_news_cctv: CCTV evening news transcripts. Use the broadcast date (YYYY-MM-DD) followed by optional keywords.

{"version": 1, "id": "factor_cn_next_day_rank_001", "kind": "factor", "prediction_inputs": "bars", "objective": "Construct one daily price-and-volume factor that ranks the task stocks after the close by their return from the next trading day's open to the following trading day's open. A higher score should predict a higher return. The primary metric is mean daily cross-sectional RankIC.", "universe": ["sh600000", "sh600036", "sh601601", "sh600030", "sh600600", "sz000858", "sh600887", "sh600660", "sh600066", "sh600276", "sz000538", "sh600309", "sh601899", "sh601088", "sh600028", "sh600900", "sh601006", "sh600009", "sh600104", "sz002415"], "train": ["2024-07-01", "2024-12-31"], "validation": ["2025-01-01", "2025-03-31"], "factor_library_rules": {"min_valid_days": 50}, "signal_time": "after_close_Asia/Shanghai", "horizon": 1, "adjustment": {"research": "hfq", "execution": null}, "max_trials": 5, "timeout_seconds": 5000, "portfolio": null, "research_sources": ["arxiv", "openreview", "github", "cninfo_announcements", "akshare_reports", "alternative_news_cctv"], "research_cutoff": null}
