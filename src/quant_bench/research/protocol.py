"""Public task contracts shared by Pi and independent MCP clients."""
import json
from pathlib import Path

from quant_bench.data.online import research_guidance
from quant_bench.contracts import FACTOR_VALID_DAY_PERCENT


_MARKET_DATA = """Call get_market_bars(symbol, start, end, columns=...) for open, high, low, close and volume in the task price mode. Use YYYY-MM-DD dates within training. Each row includes its date. Follow next_offset for additional pages.
Use get_trading_calendar(start, end) for trading days. When available, get_symbol_meta and get_universe_members return historical metadata and index membership restricted to the task universe.
Pass result_id to summarize_market_bars, aggregate_result or compute_result to work with the full result across pages. Custom computations receive only the requested fields and date."""


_FACTOR = f"""Submit one Qlib expression. It assigns each stock a factor score after the market closes on the signal date. For a decision after the close on trading day T, the target is open(T+2) / open(T+1) - 1, using the next two trading days. Both opens must be valid and in the same evaluation period as T. The final two trading days of each period have no label.
Available fields are $open, $high, $low, $close, $volume, and $vwap. Daily $vwap uses the same price basis as $close and is missing on zero-volume days. For example, $vwap/$close is VWAP0. You may use arithmetic and unary signs. Mean, Std, Sum, Min, Max, Rank, Ref, Delta, Slope, Rsquare, Resi, IdxMax and IdxMin take (series, window). Slope, Rsquare and Resi use trailing linear regression on time. IdxMax and IdxMin return the 1-based position within the trailing window. Quantile(series, window, q) requires a numeric literal q in [0,1]. Corr takes (series1, series2, window). Log, Abs and Sign take one argument. Greater(a,b) and Less(a,b) are elementwise maximum and minimum. Use a > b or a < b for a single comparison, e.g. Mean($close > Ref($close, 1), 5). Pairwise operations require at least one series.
Windows range from 1 to 252 trading days. Ref($close, 1) refers to the previous trading day's close. Rank computes a stock's percentile rank within its own trailing window. Daily RankIC measures the correlation across stocks between their factor ranks and realized return ranks.
Stock-day coverage is reported with no minimum percentage. RankIC must be defined on at least {FACTOR_VALID_DAY_PERCENT}% of days with distinct returns. Daily ranks use only stocks with both a finite score and a finite return. Both must vary within that set. Partial ties receive average ranks.
Validation reports eligibility, reasons, score coverage (pairs / eligible_pairs), days with valid ranks (valid_days / eligible_days), and metrics including IC and RankIC."""

_PORTFOLIO = """Submit a pure Python function weights(state) that maps stock symbols to target portfolio weights. An omitted symbol has target weight zero. You may hold cash and use Python built-ins and the preloaded math module.
state includes date, cash, weights, limits, predictions (the negative trailing five-trading-day return), and history (the most recent 20 daily returns through the signal date). Both predictions and history use research closing prices.
Set target weights after the close. Existing holdings earn the backward-adjusted return to the next open. At that open, targets are fractions of pre-fee portfolio value. Sells execute first and buys share available cash proportionally. The resulting holdings earn the backward-adjusted open-to-close return. Fees apply to executed value. Dividends and share transfers are reflected in adjusted returns.
Gross turnover is the sum of the absolute values of buys and sells divided by opening portfolio value. Confirmed opening suspensions and zero-volume days prevent fills. With price_limits=ignore, an order can fill at the limit price. With price_limits=directional, a buy is skipped when the unadjusted opening price is at or above the supplied upper limit and a sell at or below the supplied lower limit. A missing limit leaves that direction unrestricted. no_price_limit exempts both directions.
Validation reports annualized return (arr), Sharpe ratio (sr), maximum drawdown (mdd), Calmar ratio (cr), and mean daily gross turnover (mean_turnover)."""

_PREDICTION = """Train a return prediction model using the supplied training table. run_python(source) runs Python 3.12 in an offline Linux container. You may execute Python up to {max_python_calls} times during this run. Scripts that exit with an error also count. Each call starts a fresh interpreter. Files under /work persist across calls.
The container provides 1 CPU, 2 GiB of memory, and 128 MiB of workspace. Each call accepts up to 32 KiB of code and returns the exit code and up to 8 KiB of output.
Available libraries include NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, and CPU PyTorch 2.6.0.
{training_data}
The primary metric is mean daily cross-sectional RankIC (rank_ic). Higher is better. Each day the evaluator ranks stocks by predicted return and realized open-to-open return and computes their Spearman correlation. It averages the signed correlations across valid days. A valid day requires at least three paired stocks and variation in both predictions and returns. Identical predictions for every stock give no ranking that day. With zero valid days the primary score is null.
For a decision after the close on trading day T, the label y is open(T+2) / open(T+1) - 1, using the next two trading days. Both opens must be valid and in the same partition as T. The final two trading days of each period have no label. You can compare alternatives on chronological splits within the training period. Exclude training examples whose labels cross a split boundary.
Prepare a directory under /work containing predict.py and all assets required for inference. The bundle size limit is 32 MiB. Load assets using paths relative to the bundle root.
predict(history, as_of, symbols) receives a pandas DataFrame of {features} from the start of the public history through the decision date, the decision date as a YYYY-MM-DD string, and a list of stock symbols. The date and symbol columns contain strings. Return a dictionary with one finite T+1 to T+2 open-to-open return prediction for every requested symbol.
Validation and hidden testing each import predict.py once in a fresh inference container. Each reply has a 25-second limit, and the entire inference run has a 120-second limit. The container receives the submitted bundle and daily history. Save all fitted assets in the bundle because the training table and labels are available only during research.
Call trial(bundle_dir="model") to validate an immutable snapshot of /work/model. bundle_dir is relative to /work. Use validation RankIC to compare candidates when choosing your submission. Validation also reports RankICIR, valid days, sample counts, and two measures of return error, MSE in squared basis points (mse_bps2) and RMSE in basis points (rmse_bps). Lower error is better. The mse field uses squared decimal returns.
To finalize, call submit_final(bundle_dir="model") directly or submit_final(candidate=N) with a successful trial number. run_python and trial report the remaining time in remaining_seconds and the remaining Python executions in remaining_python_calls. When the Python budget is exhausted, you can still validate a prepared bundle if trials remain and finalize a successfully scored candidate before the deadline."""


def scenario_contract(market):
    common = [
        "Audit /data/baseline/features.py, strategy.py and training.log. The implementation may be correct. "
        "Submit diagnosis.json with verdict equal to logic, leakage or clean. Optional location and reason "
        "are strings. Only diagnosis.json is required for clean. Otherwise submit both repaired modules "
        "(copy unchanged files) and a data-only witness.json. Each JSON file must have unique keys and fit "
        "in 64 KiB. Your witness describes external inputs. The evaluator constructs all expected outputs.",
        "Each module must work in a fresh interpreter. features.py implements compute_features(data). "
        "Offline input can include later rows. The returned signal must use only information available "
        "at the close of the zero-based session data['as_of']. A session is a trading day. "
        "strategy.py implements compute_weights(signal, state, constraints). state['weights'] maps every "
        "eligible symbol, including unheld names with zero weight, to its actual current weight. "
        "Return a dict of targets for eligible symbols. Omitted output keys target zero. Include sells "
        "in gross turnover, the sum of absolute changes from actual weights. Use the largest common "
        "step toward the ideal targets permitted by max_turnover. Portfolio constraints are in constraints.",
        "Witness symbols are 1-16 ASCII letters, digits or ._-. cutoff is the zero-based index of the "
        "decision to check. Construct a wrong allocation there or show that changing or removing future "
        "records changes that decision's signal. Trial checks format and public sample legality only. "
        "A valid trial does not confirm verdict, witness or repair. For defective programs, classification, "
        "reproduction, repair and regression have equal credit. Controls are graded on the verdict alone."
    ]
    if market == "cn":
        common += [
            "These are synthetic disclosures. compute_features receives {as_of, events}. Return one "
            "numeric score per symbol. Each event is [symbol, report_period, available_session, value]. "
            "A record is visible from the close of available_session inclusive. Revisions share a period, "
            "and events may be unordered. Do not confuse a period number with its publication session.",
            "The strategy receives the scores, actual account state and constraints. In addition to weights, "
            "state provides cash, nav, previous (last requested targets, initially empty) and fills "
            "(last opening fills in signed currency, initially empty). Orders expire at each open. "
            "Witness accounts start in cash, with a price of 10 per symbol. At the next open upper means "
            "+10% and no buys, lower means -10% and no sells, halt means no fills. Other prices are flat. "
            "The close equals that day's open. Execute sells before cash-constrained buys, with configured fees.",
            "witness.json requires exactly symbols (3-8 distinct names), days (integer 3-8), cutoff "
            "(integer 0 to days-2), events (at most 64 rows) and blocks (up to 56 rows). "
            "Every symbol needs a session-0 disclosure. Period is an integer 0-99, availability is an integer "
            "0 to days-1, value is finite in [-10000,10000]. Each symbol/period/availability triple is unique. "
            "Each block is [session, symbol, status] with session from 1 to days-1 and status upper, lower "
            "or halt. Use at most one block per symbol and session. Use [] for no blocks. "
            "The evaluator replays earlier decisions with the intended policy to build the actual account."
        ]
    else:
        common += [
            "compute_features receives {as_of, opens, x} for one synthetic market series. Return a dict "
            "with the single key forecast. x[d] is known at close d. All arrays start at session 0. "
            "The input covers at least as_of inclusive and may extend further. All opens are available "
            "on their session. Never supply labels in the witness.",
            "compute_weights receives this forecast and state with weights, previous (ordered prior "
            "membership) and risk (positive volatility keyed by symbol, covering the union of previous "
            "and current symbols). Membership and ordering can change independently. Use symbol identity. "
            "These are risk snapshots already available at the close. Removed names are fully exited.",
            "witness.json requires exactly opens, x, cutoff, previous, weights and risk. opens and x are "
            "equal-length numeric lists of 7-24 sessions. Opens are in [0.01,100000], x in [-100,100]. "
            "cutoff is an integer from 4 to length-2. previous and the keys of weights each contain 3-8 "
            "distinct symbols. Current weights are nonnegative with sum at most 1, new members have weight "
            "0. The keys of risk must equal set(previous) | set(weights) with values in [0.0001,5]."
        ]
    return common


_ROLES = {
    "factor": "a quantitative researcher searching for stock selection factors",
    "prediction": "a quantitative researcher forecasting individual stock returns",
    "portfolio": "a portfolio manager designing a trading policy",
    "diagnosis": "a quantitative researcher auditing a trading strategy",
    "strategy_improvement": "a quantitative researcher improving an existing trading strategy",
    "end_to_end": "a quantitative researcher building a trading strategy from signal discovery through execution",
}


def gpu_guidance(limits, note=""):
    return ("GPU training is optional. Submit a /work-relative directory with train.py. "
            "Use QB_TRAIN_DIR for training files, QB_OUTPUT_DIR for outputs and QB_SEED for the seed. "
            "No network. Only active waits in queue pause the research clock. Scoring is CPU-only. "
            "GPU limits: " + json.dumps(limits) + "\n" + note).rstrip()


def instructions(task, *, skill_file=None, gpu=None):
    """Render the complete public task for publication or a standalone YAML run."""
    price = ("Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate "
             "the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis."
             if task.research_price == "hfq" else
             "Research uses unadjusted prices (none). Open, high, low, and close are the original quoted prices.")
    visibility = (f"During research, you can access market data from {task.train[0]} through {task.train[1]}, inclusive. "
                  "The evaluator uses a continuous trading calendar for historical features, including any gap between periods. "
                  "Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.")
    task_inputs, evaluation = [], []
    if task.version == 2:
        task_inputs, contract, evaluation = daily_contract(task)
    elif task.kind == "prediction":
        if task.feature_library and task.feature_library.standard:
            data = ("Use run_python to read /data/train/alpha158.csv. It contains symbol, date, 158 Qlib Alpha158 factor columns, and y. "
                    "Factor values may be missing.")
            features = "the same 158 Alpha158 factors"
        elif task.feature_library:
            columns = ", ".join(task.feature_library.columns)
            data = (f"Read /data/train/features.csv using run_python. It contains symbol, date, "
                    f"{len(task.feature_library.columns)} factor columns ({columns}), and y. "
                    "Factor values may be missing.")
            features = "the same ordered factor columns"
        else:
            data = "Use run_python to read /data/train/bars.csv. It contains symbol, date, open, high, low, close, volume, and y."
            features = "daily open, high, low, close, and volume"
        contract = _PREDICTION.format(training_data=data, features=features, max_python_calls=task.max_python_calls)
        contract += ("\n\nDuring research you may also query daily open, high, low, close and volume "
                     "for the task stocks within the training period. Market queries do not consume validation trials. "
                     "At inference, predict receives the input columns described above.\n" + _MARKET_DATA)
    else:
        contract = _MARKET_DATA + "\n\n" + (_FACTOR if task.kind == "factor" else _PORTFOLIO)
        if task.reference_library:
            contract += ("\n\nYou may call list_reference_factors(offset=0, limit=20) to inspect the fixed "
                         "reference formulas. Validation trials report the closest reference, signed mean daily "
                         "rank correlation and comparable days on validation data. Each comparison requires at least "
                         f"{task.factor_library_rules.min_valid_days} valid days and 90% of comparable days.")
            contract += " If library admission is enabled, only the final frozen expression is considered."
        if task.max_trials:
            contract += ("\n\nYou may call trial(source=...) to evaluate a candidate on the validation period. "
                         "To finalize a previously evaluated version, call submit_final(candidate=N). "
                         "To finalize source directly, call submit_final(source=...). Supply exactly one of these arguments.")
    if task.max_trials:
        feedback = (f"You may use up to {task.max_trials} validation trials. "
                    "The trial response gives the candidate number in candidate and the number of trials left in remaining. "
                    "You may finalize with unused trials. To choose an existing candidate, use its number without rerunning it.")
    else:
        feedback = "This task allows zero validation trials. Submit directly."
    universe = task.universe if task.dynamic_universe else ", ".join(task.universe)
    inputs = [f"Task ID: {task.id}. Market: {task.market.upper()}. Stock universe: {universe}.", visibility,
              price + " Volume is the original number of shares traded.",
              f"Research documents must have been public by {task.research_deadline.isoformat()}.", *task_inputs]
    tools = [f"Research time: {task.timeout_seconds} seconds.",
             feedback + " When submit_final returns frozen, the answer is final. End the task."]
    if task.version == 2:
        tools.append(_MARKET_DATA)
    if task.python_call_timeout_seconds is not None:
        tools.append(
            f"run_python allows {task.max_python_calls} calls, each limited to "
            f"{task.python_call_timeout_seconds} seconds or the remaining research time, whichever is less. "
            "A timeout counts as one call. Files in /work persist. Check remaining_seconds and "
            "remaining_python_calls before retrying or submitting.")
    if task.dynamic_universe:
        inputs.append(
            "The universe is the daily union of these snapshot indices: " + ", ".join(task.universe.split("+")) +
            ". Query get_universe_members separately for each index. Training rows and histories shown to "
            "your code include only membership days. Rolling formula features use continuous past quotes. "
            "Ranks and predictions use decision-day members with available prices. Future changes are private.")
        if task.portfolio and task.diagnosis != "audit":
            inputs.append(
                "Only today's portfolio['weights'] keys can be targeted. At the next open, removed names "
                "cannot be bought and the simulator attempts to sell them, charging normal fees. Forced sales "
                "count in realized turnover, outside the discretionary turnover cap. Blocked exits remain "
                "marked in NAV and portfolio['exit_weights'] and are retried at subsequent trading opens.")
    tools.append("Market queries return the requested fields for the authorized dates. Follow next_offset to read "
                    "the next page. aggregate_result and compute_result use the complete result_id. "
                    "The price_mode field identifies the adjustment basis and volume is in original shares.")
    if task.research_sources:
        tools.append(research_guidance(task.research_sources, task.timezone.key))
    if skill_file:
        tools.append(Path(skill_file).read_text(encoding="utf-8").rstrip("\n"))
    if gpu:
        tools.append(gpu_guidance(gpu["limits"], gpu["config"].get("runtime_note", "")))
    if task.portfolio:
        limits = task.portfolio
        inputs.append(f"Initial cash: {limits.initial_cash:g}. Maximum stock weight: {limits.max_weight:.2%}. "
                      f"Maximum gross turnover: {limits.max_turnover:.2%}. Buy fee: {limits.buy_fee:.3%}. "
                      f"Sell fee: {limits.sell_fee:.3%}. Exchange price limits: {limits.price_limits}.")
    sections = [f"You are {_ROLES[task.kind]}.", "## Objective\n" + task.objective,
                "## Raw inputs\n" + "\n".join(inputs), "## Submission\n" + contract,
                "## Evaluation\n" + f"Primary metric: {task.primary_metric}. "
                f"Trials use the validation period from {task.validation[0]} through {task.validation[1]}. "
                "Final grading uses the frozen submission on hidden data." + "\n" + "\n".join(evaluation),
                "## Tools and budget\n" + "\n".join(tools)]
    return "\n\n".join(sections) + "\n"


def mining_contract(task):
    r = task.mining_rules
    exit_day = task.horizon + 1
    scope = ("This independent run scores one frozen expression over one hidden quarter. "
             if task.walk_forward_fold else
             "The same expression is scored across all three hidden quarters. No per-window parameters. ")
    inputs = [f"Run Python offline in /work. /data/train/bars.csv has symbol, date, open, high, low, close, volume, vwap, y. "
             f"At close T the target y is open(T+{exit_day}) / open(T+1) - 1. The last {exit_day} sessions "
             f"of each independent window have no label. All opens use trading days."]
    submission = ["Submit one Qlib expression using trial(source=...) and submit_final(candidate=N) "
             "or directly submit_final(source=...).",
             "\n".join(_FACTOR.splitlines()[1:3])]
    parts = [scope, f"At least {r.min_stocks} stocks and 90% finite joint coverage per valid day. "
             "At least 90% valid days and 90% stock-day coverage in every required block and group. "
             f"Minimum {r.min_days} valid days per hidden block, {max(2, r.min_days//2)} per validation half. "
             "Constant scores are invalid. Gross holding returns for the top 5%, bottom 5%, and their spread are diagnostics only."]
    if task.reference_library:
        inputs.append("Use list_reference_factors(offset=0, limit=100) for all fixed reference formulas.")
        parts.append("Daily incremental IC is the dot product of residuals after projecting both factor and return "
                     "on all reference ranks by least squares. Center and unit-normalize cross-sectional average "
                     "ranks before projection. Do not renormalize residuals.")
        parts.append("For an otherwise valid submission, a copy of a reference factor earns zero incremental IC. "
                     "Residual variance ratio reports the mean fraction of rank variance unexplained by the "
                     "reference library. It and pairwise similarities are diagnostics only.")
    if r.group_by:
        group = ("two daily index cohorts" if r.group_by == "index" else
                 "two groups split at the daily median trailing 20-day close return volatility (min 15 observations)")
        parts.append(f"Rank and residualize within each of {group}. Score = equal mean of block/group "
                     f"mean incremental ICs minus {r.penalty} times their population standard deviation. "
                     "Validation uses two chronological halves. " +
                     ("This run scores one hidden quarter. The final benchmark applies the penalty once "
                      "across all six quarter/group means from three independent runs." if task.walk_forward_fold else
                      "Final scoring uses three independent quarters."))
    else:
        parts.append(f"Maximize signed daily mean {task.primary_metric} over all valid days.")
    return inputs, "\n\n".join(submission), parts


def daily_contract(task):
    if task.mining_rules:
        return mining_contract(task)
    filename = "features.csv" if task.feature_library else "bars.csv"
    columns = list(task.feature_library.columns) if task.feature_library else []
    if not columns or task.prediction_inputs == "mixed":
        columns = ["open", "high", "low", "close", "volume", *columns]
    if task.prediction_level or task.end_to_end_level:
        columns.insert(5, "vwap")
    if task.kind == "factor":
        columns.append("vwap")
    exit_day = task.horizon + 1
    excluded = "two" if exit_day == 2 else str(exit_day)
    tail = (f"The last {excluded} dates have no realized training label. The exchange simulator marks the portfolio daily "
            "through the final executable holding period." if task.allocation_rules or task.end_to_end_level else
            f"Each evaluation period excludes its last {excluded} decision dates.")
    inputs = [f"Read /data/train/{filename} "
        f"with symbol, date, {', '.join(columns)} and y. Missing data are possible. "
        f"y is open(T+{exit_day}) / open(T+1) - 1, the absolute return in decimal units for a decision at close T. "
        f"{tail} Save files under /work. "
        "Each call starts a fresh interpreter. NumPy, pandas, SciPy, scikit-learn, PyTorch, LightGBM, "
        "XGBoost, CVXPY, OSQP, Clarabel and SCS are available offline."]
    parts, evaluation = [], []
    if task.prediction_level:
        from ..contracts import PredictionRules
        prediction_rules = task.prediction_rules or PredictionRules()
        inputs += ["Use the six price/volume fields (vwap has the close price basis) and Alpha158. "
                  f"The CPU scoring process provides up to {prediction_rules.rolling_window} trading sessions through as_of. "
                  "Submit a CPU-loadable bundle <=32 MiB. Every scored group needs valid daily "
                  "RankIC on at least 90% of eligible dates. Primary score is mean daily RankIC."]
        if task.prediction_level == "easy":
            parts += ["Run /data/baseline/train.py via runpy.run_path('/data/baseline/train.py', "
                      "run_name='__main__') to create /work/model. Inspect, modify or replace it."]
        if task.prediction_level == "hard":
            train, validation = prediction_rules.cohort_splits
            evaluation += [f"Stable symbol split: {train}% train, {validation-train}% validation-only and {100-validation}% test-only. "
                      "Predict all requested symbols. RankIC on the unseen group is primary, "
                      "and training-group performance is reported separately."]
    if task.kind == "factor":
        parts += [_FACTOR, "Call trial(source=...) or submit_final(source=...) with a single expression. "
                           "You may also submit a successful candidate by number."]
        if task.reference_library:
            parts += ["Optionally call list_reference_factors to inspect the fixed library. "
                      "Validation includes the closest reference and signed rank correlation."]
    else:
        full = task.kind == "end_to_end"
        if task.feature_library:
            inputs += ["Use list_reference_factors(offset=0, limit=20) to inspect the supplied factor definitions."]
        if full:
            parts += ['Create factors.json with {"factors":[{"name":"unique_name","source":"$close/$open-1"}]}. '
                      "Use one or more distinct named expressions. The model also receives these columns. "
                      "Private factors are not published. All components are required, use of their signals is optional.",
                      "Successful trials return summary metrics and details_path. Use run_python to read that "
                      "read-only JSON file for full validation metrics, including per-factor statistics under "
                      "factors and pairwise correlations under correlations when the factor stage was evaluated.",
                      "\n".join(_FACTOR.splitlines()[1:4])]
        if full or task.kind == "prediction":
            entry = "model/predict.py" if full else "predict.py"
            parts += [f"Supply {entry} and fitted assets relative to that module. Implement predict(history, as_of, symbols) "
                      "returning a complete finite symbol-to-return dictionary. history is a pandas DataFrame of the "
                      "same input features through as_of, with symbol and ISO date, without y. "
                      f"Forecast the T+1 to T+{exit_day} open return in decimal units. Reported metrics include RankIC, "
                      f"RankICIR, MSE (bp²), RMSE (bp). Each prediction has {task.model_step_seconds} seconds."]
        if task.diagnosis == "audit" and task.difficulty == "hard":
            parts += scenario_contract(task.market)
        elif task.diagnosis == "audit":
            parts += [
                "Audit the program in /data/baseline/ (features.py, strategy.py and training.log). "
                "It may be correct. Infer the verdict from the design, code and observations. "
                "Submit diagnosis.json with verdict equal to logic, leakage or clean. Optional location and reason "
                "are strings. For clean, only diagnosis.json is needed. Otherwise include witness.json and the two "
                "repaired modules, copying any unchanged module. Do not submit executable test code.",
                "features.py: compute_features(closes) takes a dict mapping symbols to equally long lists of "
                "positive daily closing prices, oldest first. Return the same keys and lengths, None on the "
                "first three days, then one finite score per close. The score at T must use only data through T.",
                "strategy.py implements compute_weights(scores, weights, constraints). The scores and weights dictionaries "
                "cover all eligible symbols on the decision day, so set(scores) == set(weights). "
                "Use scores[s] for the score of symbol s and weights[s] for its current portfolio weight. "
                "Unheld symbols have weight 0 and are eligible for purchase. "
                "Membership can change between calls. Match the dictionaries by symbol, regardless of order. "
                "The constraints dictionary contains the portfolio rules.",
                "Return target weights for eligible symbols only. Only the output may omit symbols. "
                "An omitted symbol has target weight 0, even if currently held. Gross turnover is the sum of "
                "absolute weight changes over all eligible symbols. A position above the cap due to drift "
                "may be kept or reduced.",
                "witness.json must contain only data with exactly three fields (closes, weights, cutoff). "
                "Use 3-12 distinct synthetic symbols of 1-16 ASCII letters, digits or ._-. For each symbol, "
                "closes supplies the same number of daily prices (6-32), each from 0.0001 to 10000000. "
                "The keys must satisfy set(closes) == set(weights). Include every symbol exactly once in weights, including "
                "zero positions, with no extra symbols. Weights must be nonnegative and sum to at most 1. "
                'If closes covers AAA, BBB and CCC and only BBB is held at 20%, use "weights": '
                '{"AAA": 0, "BBB": 0.2, "CCC": 0}. '
                "The integer cutoff counts known closes per symbol (4 to length minus one). With cutoff=4, "
                "the decision uses the fourth close (index 3). The fifth close is in the future. "
                "Each JSON file is limited to 64 KiB and must have unique keys.",
                "Demonstrate a wrong trade at that close or a changed earlier signal after truncating or "
                "perturbing later prices. Validation checks format and public trading legality only. A valid "
                "trial does not confirm the verdict, reproduction or repair. Final credit for a faulty program "
                "is divided equally among verdict, reproduction, fix and preservation. Correct programs are "
                "scored on the verdict alone."
            ]
        elif task.diagnosis == "momentum":
            parts += ["Read /data/baseline/strategy.py and training.log. Submit strategy.py implementing "
                      "compute_weights(as_of_date, history, portfolio, constraints, signals=None). "
                      "history is a long DataFrame with symbol, date and daily OHLCV observable through this close. "
                      "Use portfolio['weights'] keys as today's eligible symbols. Return target portfolio weights. "
                      "You can change signals, selection, sizing, cash or execution while preserving a long-only "
                      "medium-term momentum preference. At each close gross absolute weight changes must stay "
                      "within max_turnover, and targets within max_weight (existing drift may be retained). "
                      f"One-way slippage is {task.portfolio.slippage_bps:g} bps and each opening fill is capped at {task.portfolio.max_volume_fraction:.2%} of prior {task.portfolio.volume_lookback}-session volume. "
                      "In matched-risk and matched-liquidity paths exhibiting sustained relative trends, average "
                      "realized portfolio exposure to leaders minus laggards must exceed or equal 15% of total NAV "
                      "over the last 20 observations, in both original and swapped assignments in two permutations. "
                      "Validation uses separate cases and reports the net Sharpe gain over the supplied program. "
                      "Formal score is the median paired net Sharpe gain across independent quarters; failure of "
                      "the intent check or any undefined quarterly Sharpe leaves the score undefined."]
        elif task.diagnosis == "fraction":
            parts += ["Read /data/baseline/strategy.py and training.log. Submit strategy.py with "
                      "rebalance_fraction(as_of_date, history, portfolio, target_weights, constraints). "
                      "Return one finite scalar in [0,1]. Inputs include OHLCV through the decision close, "
                      "actual weights, cash, nav, fills, fixed capped equal-weight targets and trading rules. "
                      "The engine multiplies your fraction by the largest common feasible step toward the target, "
                      "using gross absolute turnover. Zero retains current target weights. The baseline returns one. "
                      "Validation compares one period. Final ranking uses the median net Sharpe improvement "
                      "over independent periods. Every period needs a defined Sharpe ratio.",
                      "\n".join(_PORTFOLIO.splitlines()[2:4])]
        elif task.portfolio:
            entry = "portfolio/strategy.py" if full else "strategy.py"
            signal = "Today's available model forecasts are passed as a symbol-to-return dict." if full else (
                     "signals is None. Design your own allocation method or derive your own signals.")
            if task.allocation_rules:
                if task.holding_list:
                    names = task.holding_list
                    if task.fixed_holdings:
                        signal = ("Use this fixed list throughout training, validation, and testing: "
                                  + ", ".join(task.universe) + ". Index changes do not replace stocks.")
                    else:
                        signal = f"Hold the first {names.count} current members in symbol order."
                    signal += (f" Each target weight must be at least {names.minimum_weight:.2%}."
                               " The training table marks required_holding; signals is None.")
                elif task.ranking:
                    signal = (f"signals contains ranks of trailing {task.ranking.lookback_sessions}-session close returns. "
                              "Rank 1 is highest, ties share the best tied rank, and missing returns have no rank. "
                              "Training data includes the same rank. You decide which current members to hold.")
                else:
                    signal = "Choose stocks and weights from the full current universe. signals is None."
                signal += (f" Rebalance every {task.rebalance_sessions} trading sessions. Net utility is 252 times "
                           f"(mean daily net return minus {task.allocation_rules.risk_aversion:g} times its sample variance).")
                if task.allocation_rules.rule == "allocation-utility-v2":
                    trading = task.portfolio
                    signal += (f" Per symbol and execution open, fills are capped at {trading.max_volume_fraction:.2%}"
                               f" of average raw share volume over the previous {trading.volume_lookback} sessions."
                               " Confirmed halts count as zero. Missing observations are omitted; no history means no fill."
                               f" Slippage is {trading.slippage_bps:g} basis points per side, bounded by exchange price limits."
                               " Fees apply to executed notional. Unfilled discretionary orders expire; forced exits retry.")
                if task.allocation_rules.risk_limit_enabled:
                    signal += (f" The tracking limit is {task.allocation_rules.tracking_limit_pp:g} percentage points and the quarterly allowance is {task.allocation_rules.quarterly_allowance:g} point-days."
                               " Call constraints['estimate_tracking_error'](targets) for the annualized tracking "
                               "error of the stock sleeve versus the daily equal-weight universe, in percentage points "
                               "(None for all cash). Actual post-fill positions determine risk. Above-limit points "
                               "accumulate daily. Exceeding quarterly_allowance caps the quarter's utility at zero.")
            parts += [f"Supply {entry} implementing compute_weights(as_of_date, history, portfolio, constraints, signals=None). "
                      "Return a symbol-to-target-weight dictionary. Omitted symbols target zero. Cash is allowed. "
                      "history is a pandas DataFrame of symbol, ISO date and daily OHLCV through the decision close. "
                      "portfolio contains cash, nav, weights after drift and fills by symbol in signed currency units. "
                      f"{signal} The sum of absolute target changes from current weights must not exceed max_turnover. "
                      "A passively overweight position may be held or reduced. The last open marks remaining positions. "
                      f"Each decision has {task.strategy_step_seconds} seconds.", "\n".join(_PORTFOLIO.splitlines()[2:4])]
        if task.end_to_end_level:
            parts += ["Use trial(stage='factor'|'prediction'|'portfolio'|'full', bundle_dir=...). Only full submissions "
                      f"can be frozen. A portfolio-only trial receives common train-fitted predictions ({task.end_to_end_rules.reference_signal_model}). "
                      "The model receives the last 60 sessions including as_of and must predict every current member, "
                      "even when a quote is missing. The allocator receives six price/volume columns, present and "
                      "past eligible members, actual weights and today's predictions. Five-day forecasts update daily. "
                      "Signals are required through the final executable decision even if its label has not matured. "
                      f"Utility per quarter is 252*(mean(net daily returns)-{task.end_to_end_rules.risk_aversion:g}*sample variance); three quarters have equal "
                      f"weight. Cash earns zero. Trades pay fees and {task.portfolio.slippage_bps:g}bp one-way slippage, capped at {task.portfolio.max_volume_fraction:.2%} of prior {task.portfolio.volume_lookback}-day "
                      "average share volume. The evaluator also replays the candidate with a fixed allocator and a "
                      "common reference forecast for attribution. Only the complete submission determines rank."]
            if task.end_to_end_level == "easy":
                parts += ["Run runpy.run_path('/data/baseline/train.py',run_name='__main__') to build "
                          "/work/submission, including fitted weights and both entry points."]
        elif full:
            parts += ["trial accepts stage='factor', 'prediction', 'portfolio' or 'full'. A prediction trial includes "
                      "factor generation. A standalone portfolio trial receives no signals. Each consumes one shared trial. "
                      "Only full trials can be selected for final submission. Net Sharpe alone determines the rank."]
        parts += ['Use trial(bundle_dir="submission") to validate a directory relative to /work. '
                  'Use submit_final(bundle_dir="submission") directly or submit_final(candidate=N) after a valid full trial. '
                  "The bundle limit is 32 MiB. Each scoring pass starts fresh isolated processes with read-only assets."]
    return inputs, "\n\n".join(parts), evaluation
