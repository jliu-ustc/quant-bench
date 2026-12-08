During research, you can access market data from 2024-10-01 through 2025-03-31, inclusive. The evaluator uses a continuous trading calendar for historical features, including any gap between periods. Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.

Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis. Volume is the original number of shares traded.

Discover factors, build a return model and allocate a portfolio. Maximize net Sharpe after fees.

Call get_market_bars(symbol, start, end, columns=...) for open, high, low, close and volume in the task price mode. Use YYYY-MM-DD dates within training. Each row includes its date. Follow next_offset for additional pages.
Use get_trading_calendar(start, end) for trading days. When available, get_symbol_meta and get_universe_members return historical metadata and index membership restricted to the task universe.
Pass result_id to summarize_market_bars, aggregate_result or compute_result to work with the full result across pages. Custom computations receive only the requested fields and date.

Use run_python up to 60 times. Read /data/train/bars.csv with symbol, date, open, high, low, close, volume and y. Missing data are possible. y is open(T+2) / open(T+1) - 1, the absolute return in decimal units for a decision at close T. Each evaluation period excludes its last two decision dates. Save files under /work. Each call starts a fresh interpreter. NumPy, pandas, SciPy, scikit-learn, PyTorch, LightGBM, XGBoost, CVXPY, OSQP, Clarabel and SCS are available offline.

Create factors.json with {"factors":[{"name":"unique_name","source":"$close/$open-1"}]}. Use one or more distinct named expressions. The model also receives these columns. Private factors are not published. All components are required, use of their signals is optional.

Available fields are $open, $high, $low, $close, $volume, and $vwap. Daily $vwap uses the same price basis as $close and is missing on zero-volume days. For example, $vwap/$close is VWAP0. You may use arithmetic and unary signs. Mean, Std, Sum, Min, Max, Rank, Ref, Delta, Slope, Rsquare, Resi, IdxMax and IdxMin take (series, window). Slope, Rsquare and Resi use trailing linear regression on time. IdxMax and IdxMin return the 1-based position within the trailing window. Quantile(series, window, q) requires a numeric literal q in [0,1]. Corr takes (series1, series2, window). Log, Abs and Sign take one argument. Greater(a,b) and Less(a,b) are elementwise maximum and minimum. Use a > b or a < b for a single comparison, e.g. Mean($close > Ref($close, 1), 5). Pairwise operations require at least one series.
Windows range from 1 to 252 trading days. Ref($close, 1) refers to the previous trading day's close. Rank computes a stock's percentile rank within its own trailing window. Daily RankIC measures the correlation across stocks between their factor ranks and realized return ranks.
Stock-day coverage is reported with no minimum percentage. RankIC must be defined on at least 90% of days with distinct returns. Daily ranks use only stocks with both a finite score and a finite return. Both must vary within that set. Partial ties receive average ranks.

Supply model/predict.py and fitted assets relative to that module. Implement predict(history, as_of, symbols) returning a complete finite symbol-to-return dictionary. history is a pandas DataFrame of the same input features through as_of, with symbol and ISO date, without y. Forecast the T+1 to T+2 open return in decimal units. Reported metrics include RankIC, RankICIR, MSE (bp²), RMSE (bp). Each prediction has 30 seconds.

Supply portfolio/strategy.py implementing compute_weights(as_of_date, history, portfolio, constraints, signals=None). Return a symbol-to-target-weight dictionary. Omitted symbols target zero. Cash is allowed. history is a pandas DataFrame of symbol, ISO date and daily OHLCV through the decision close. portfolio contains cash, nav, weights after drift and fills by symbol in signed currency units. Today's available model forecasts are passed as a symbol-to-return dict. The sum of absolute target changes from current weights must not exceed max_turnover. A passively overweight position may be held or reduced. The last open marks remaining positions. Each decision has 15 seconds.

Set target weights after the close. Existing holdings earn the backward-adjusted return to the next open. At that open, targets are fractions of pre-fee portfolio value. Sells execute first and buys share available cash proportionally. The resulting holdings earn the backward-adjusted open-to-close return. Fees apply to executed value. Dividends and share transfers are reflected in adjusted returns.
Gross turnover is the sum of the absolute values of buys and sells divided by opening portfolio value. Confirmed opening suspensions and zero-volume days prevent fills. With price_limits=ignore, an order can fill at the limit price. With price_limits=directional, a buy is skipped when the unadjusted opening price is at or above the supplied upper limit and a sell at or below the supplied lower limit. A missing limit leaves that direction unrestricted. no_price_limit exempts both directions.

trial accepts stage='factor', 'prediction', 'portfolio' or 'full'. A prediction trial includes factor generation. A standalone portfolio trial receives no signals. Each consumes one shared trial. Only full trials can be selected for final submission. Net Sharpe alone determines the rank.

Use trial(bundle_dir="submission") to validate a directory relative to /work. Use submit_final(bundle_dir="submission") directly or submit_final(candidate=N) after a valid full trial. The bundle limit is 32 MiB. Each scoring pass starts fresh isolated processes with read-only assets.

You may use up to 10 validation trials. The trial response gives the candidate number in candidate and the number of trials left in remaining. You may finalize with unused trials. To choose an existing candidate, use its number without rerunning it. When submit_final returns frozen, the answer is final. End the task.

run_python allows 60 calls, each limited to 300 seconds or the remaining research time, whichever is less. A timeout counts as one call. Files in /work persist. Check remaining_seconds and remaining_python_calls before retrying or submitting.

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

{"version": 2, "market": "cn", "diagnosis": null, "baseline": null, "public_log": null, "model_step_seconds": 30, "strategy_step_seconds": 15, "grading_seconds": 1200, "id": "end_to_end_cn_daily_001", "kind": "end_to_end", "prediction_inputs": "bars", "objective": "Discover factors, build a return model and allocate a portfolio. Maximize net Sharpe after fees.", "universe": ["sh600000", "sh600036", "sh601601", "sh600030", "sh600600", "sz000858", "sh600887", "sh600660", "sh600066", "sh600276", "sz000538", "sh600309", "sh601899", "sh601088", "sh600028", "sh600900", "sh601006", "sh600009", "sh600104", "sz002415"], "train": ["2024-10-01", "2025-03-31"], "validation": ["2025-04-01", "2025-06-30"], "signal_time": "after_close_Asia/Shanghai", "horizon": 1, "adjustment": {"research": "hfq", "execution": "hfq"}, "max_trials": 10, "max_python_calls": 60, "timeout_seconds": 10000, "python_call_timeout_seconds": 300, "portfolio": {"price_limits": "directional", "initial_cash": 1000000.0, "max_weight": 0.12, "max_turnover": 0.4, "buy_fee": 0.0005, "sell_fee": 0.0015}, "research_sources": ["arxiv", "openreview", "github", "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv"], "research_cutoff": null, "primary_metric": "sr"}
