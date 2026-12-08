During research, you can access market data from 2024-10-01 through 2025-03-31, inclusive. The evaluator uses a continuous trading calendar for historical features, including any gap between periods. Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.

Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis. Volume is the original number of shares traded.

Call search_interfaces(keyword="") to list available datasets. describe_interface(interface=...) returns the fields and date range for a dataset.
get_data(symbol=..., start=..., end=..., columns=[...]) retrieves one stock from the task universe. Use YYYY-MM-DD dates. Each row includes the date automatically.
preview contains up to the first 8 rows. row_count is the size of the full result. Pass result_id to compute_result or aggregate_result to work with all rows.

Submit a pure Python function weights(state) that maps stock symbols to target portfolio weights. An omitted symbol has target weight zero. You may hold cash and use Python built-ins and the preloaded math module.
state includes date, cash, weights, limits, predictions (the negative trailing five-trading-day return), and history (the most recent 20 daily returns through the signal date). Both predictions and history use research closing prices.
Set target weights after the close. Existing holdings earn the backward-adjusted return to the next open. At that open, targets are fractions of pre-fee portfolio value. Sells execute first and buys share available cash proportionally. The resulting holdings earn the backward-adjusted open-to-close return. Fees apply to executed value. Dividends and share transfers are reflected in adjusted returns.
Gross turnover is the sum of the absolute values of buys and sells divided by opening portfolio value. Confirmed opening suspensions and zero-volume days prevent fills. With price_limits=ignore, an order can fill at the limit price. With price_limits=directional, a buy is skipped when the unadjusted opening price is at or above the supplied upper limit and a sell at or below the supplied lower limit. A missing limit leaves that direction unrestricted. no_price_limit exempts both directions.
Validation reports annualized return (arr), Sharpe ratio (sr), maximum drawdown (mdd), Calmar ratio (cr), and mean daily gross turnover (mean_turnover).

You may call trial(source=...) to evaluate a candidate on the validation period. To finalize a previously evaluated version, call submit_final(candidate=N). To finalize source directly, call submit_final(source=...). Supply exactly one of these arguments.

You may use up to 5 validation trials. The trial response gives the candidate number in candidate and the number of trials left in remaining. You may finalize with unused trials. To choose an existing candidate, use its number without rerunning it. When submit_final returns frozen, the answer is final. End the task.

Optional research sources
You may consult any of the sources listed below. Choose whether they are useful for your factor, strategy, or model.
Call search_research(query=..., source=...) to find material. Pass a returned result_id to read_research(result_id=...) to read that version.
as_of is the decision date in Asia/Shanghai. Only material available by the end of the previous calendar day is visible. Omitting as_of uses the task's research cutoff.
- arxiv: Research papers on arXiv. Search first versions by keyword or ID. Frozen collections also search indexed full text and support legacy IDs. Use read_research with part='fulltext' to read available text.
- semantic_scholar: Research papers indexed by Semantic Scholar. Search by keywords.
- openreview: Public paper submissions on OpenReview. Search by keywords.
- github: Historical repository files on GitHub. Use 'owner/repo path/to/file'.
- cninfo_announcements: Company announcements filed with CNINFO. Use a task stock symbol followed by optional keywords. You may set start_date (YYYY-MM-DD).
- akshare_reports: Equity research reports from AKShare. Use a task stock symbol followed by optional keywords.
- alternative_news_cctv: CCTV evening news transcripts. Use the broadcast date (YYYY-MM-DD) followed by optional keywords.
- duckduckgo: Publisher-dated articles found via DuckDuckGo. Search by keywords.

{"version": 1, "id": "portfolio_cn_reversal_allocation_001", "kind": "portfolio", "prediction_inputs": "bars", "objective": "Allocate a long-only portfolio after each close using the supplied five-day reversal signal, recent stock returns and current holdings. Seek high annualized portfolio return after trading costs. Set target weights within the position and turnover limits. Cash is allowed. Orders execute at the next trading day's open under the task's execution rules.", "universe": ["sh600000", "sh600036", "sh601601", "sh600030", "sh600600", "sz000858", "sh600887", "sh600660", "sh600066", "sh600276", "sz000538", "sh600309", "sh601899", "sh601088", "sh600028", "sh600900", "sh601006", "sh600009", "sh600104", "sz002415"], "train": ["2024-10-01", "2025-03-31"], "validation": ["2025-04-01", "2025-06-30"], "signal_time": "after_close_Asia/Shanghai", "horizon": 1, "adjustment": {"research": "hfq", "execution": "hfq"}, "max_trials": 5, "timeout_seconds": 5000, "portfolio": {"price_limits": "directional", "initial_cash": 1000000.0, "max_weight": 0.12, "max_turnover": 0.4, "buy_fee": 0.0005, "sell_fee": 0.0015}, "research_sources": ["arxiv", "semantic_scholar", "openreview", "github", "cninfo_announcements", "akshare_reports", "alternative_news_cctv", "duckduckgo"], "research_cutoff": null}
