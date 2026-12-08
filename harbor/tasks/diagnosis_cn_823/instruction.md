During research, you can access market data from 2024-10-01 through 2025-03-31, inclusive. The evaluator uses a continuous trading calendar for historical features, including any gap between periods. Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.

Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis. Volume is the original number of shares traded.

Audit the following strategy. For each symbol, raw momentum is today's close divided by the trailing four-close arithmetic mean including today, minus one. Cap today's momentum at the 90th percentile of that symbol's raw momentum observations from the first valid day through today. Use linear interpolation at zero-based sorted position 0.9*(n-1), including n=1. Rank capped values descending, breaking ties by ascending symbol. Aim for 40% per top-two name subject to max_weight and zero elsewhere. Move from current weights toward these goals by the largest common step allowed by max_turnover, keeping residual cash.

Call get_market_bars(symbol, start, end, columns=...) for open, high, low, close and volume in the task price mode. Use YYYY-MM-DD dates within training. Each row includes its date. Follow next_offset for additional pages.
Use get_trading_calendar(start, end) for trading days. When available, get_symbol_meta and get_universe_members return historical metadata and index membership restricted to the task universe.
Pass result_id to summarize_market_bars, aggregate_result or compute_result to work with the full result across pages. Custom computations receive only the requested fields and date.

Use run_python up to 30 times. Read /data/train/bars.csv with symbol, date, open, high, low, close, volume and y. Missing data are possible. y is open(T+2) / open(T+1) - 1, the absolute return in decimal units for a decision at close T. Each evaluation period excludes its last two decision dates. Save files under /work. Each call starts a fresh interpreter. NumPy, pandas, SciPy, scikit-learn, PyTorch, LightGBM, XGBoost, CVXPY, OSQP, Clarabel and SCS are available offline.

Audit the program in /data/baseline/ (features.py, strategy.py and training.log). It may be correct. Infer the verdict from the design, code and observations. Submit diagnosis.json with verdict equal to logic, leakage or clean. Optional location and reason are strings. For clean, only diagnosis.json is needed. Otherwise include witness.json and the two repaired modules, copying any unchanged module. Do not submit executable test code.

features.py: compute_features(closes) takes a dict mapping symbols to equally long lists of positive daily closing prices, oldest first. Return the same keys and lengths, None on the first three days, then one finite score per close. The score at T must use only data through T.

strategy.py implements compute_weights(scores, weights, constraints). The scores and weights dictionaries cover all eligible symbols on the decision day, so set(scores) == set(weights). Use scores[s] for the score of symbol s and weights[s] for its current portfolio weight. Unheld symbols have weight 0 and are eligible for purchase. Membership can change between calls. Match the dictionaries by symbol, regardless of order. The constraints dictionary contains the portfolio rules.

Return target weights for eligible symbols only. Only the output may omit symbols. An omitted symbol has target weight 0, even if currently held. Gross turnover is the sum of absolute weight changes over all eligible symbols. A position above the cap due to drift may be kept or reduced.

witness.json must contain only data with exactly three fields (closes, weights, cutoff). Use 3-12 distinct synthetic symbols of 1-16 ASCII letters, digits or ._-. For each symbol, closes supplies the same number of daily prices (6-32), each from 0.0001 to 10000000. The keys must satisfy set(closes) == set(weights). Include every symbol exactly once in weights, including zero positions, with no extra symbols. Weights must be nonnegative and sum to at most 1. If closes covers AAA, BBB and CCC and only BBB is held at 20%, use "weights": {"AAA": 0, "BBB": 0.2, "CCC": 0}. The integer cutoff counts known closes per symbol (4 to length minus one). With cutoff=4, the decision uses the fourth close (index 3). The fifth close is in the future. Each JSON file is limited to 64 KiB and must have unique keys.

Demonstrate a wrong trade at that close or a changed earlier signal after truncating or perturbing later prices. Validation checks format and public trading legality only. A valid trial does not confirm the verdict, reproduction or repair. Final credit for a faulty program is divided equally among verdict, reproduction, fix and preservation. Correct programs are scored on the verdict alone.

Use trial(bundle_dir="submission") to validate a directory relative to /work. Use submit_final(bundle_dir="submission") directly or submit_final(candidate=N) after a valid full trial. The bundle limit is 32 MiB. Each scoring pass starts fresh isolated processes with read-only assets.

You may use up to 5 validation trials. The trial response gives the candidate number in candidate and the number of trials left in remaining. You may finalize with unused trials. To choose an existing candidate, use its number without rerunning it. When submit_final returns frozen, the answer is final. End the task.

run_python allows 30 calls, each limited to 300 seconds or the remaining research time, whichever is less. A timeout counts as one call. Files in /work persist. Check remaining_seconds and remaining_python_calls before retrying or submitting.

The universe is the daily union of these snapshot indices: csi300, csi500. Query get_universe_members separately for each index. Training rows and histories shown to your code include only membership days. Rolling formula features use continuous past quotes. Ranks and predictions use decision-day members with available prices. Future changes are private.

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

{"version": 2, "market": "cn", "diagnosis": "audit", "model_step_seconds": 30, "strategy_step_seconds": 15, "grading_seconds": 600, "id": "diagnosis_cn_823", "kind": "diagnosis", "prediction_inputs": "bars", "objective": "Audit the following strategy. For each symbol, raw momentum is today's close divided by the trailing four-close arithmetic mean including today, minus one. Cap today's momentum at the 90th percentile of that symbol's raw momentum observations from the first valid day through today. Use linear interpolation at zero-based sorted position 0.9*(n-1), including n=1. Rank capped values descending, breaking ties by ascending symbol. Aim for 40% per top-two name subject to max_weight and zero elsewhere. Move from current weights toward these goals by the largest common step allowed by max_turnover, keeping residual cash.", "universe": "csi300+csi500", "train": ["2024-10-01", "2025-03-31"], "validation": ["2025-04-01", "2025-06-30"], "signal_time": "after_close_Asia/Shanghai", "horizon": 1, "adjustment": {"research": "hfq", "execution": "hfq"}, "max_trials": 5, "max_python_calls": 30, "timeout_seconds": 5000, "python_call_timeout_seconds": 300, "portfolio": {"price_limits": "directional", "initial_cash": 1000000.0, "max_weight": 0.4, "max_turnover": 0.4, "buy_fee": 0.0005, "sell_fee": 0.0015}, "research_sources": ["arxiv", "openreview", "github", "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv"], "research_cutoff": null, "primary_metric": "audit_score"}
