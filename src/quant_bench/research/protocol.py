"""Public task contracts shared by Pi and independent MCP clients."""
import json
from pathlib import Path

from quant_bench.data.research_material import research_guidance
from quant_bench.contracts import FACTOR_VALID_DAY_PERCENT


_MARKET_DATA = """Call search_interfaces(keyword="") to list available datasets. describe_interface(interface=...) returns the fields and date range for a dataset.
get_data(symbol=..., start=..., end=..., columns=[...]) retrieves one stock from the task universe. Use YYYY-MM-DD dates. Each row includes the date automatically.
preview contains up to the first 8 rows. row_count is the size of the full result. Pass result_id to compute_result or aggregate_result to work with all rows."""

_FACTOR = f"""Submit one Qlib expression of at most 512 characters. It assigns each stock a factor score after the market closes on the signal date. For a decision after the close on trading day T, the target is open(T+2) / open(T+1) - 1, using the next two trading days. Both opens must be valid and in the same evaluation period as T. The final two trading days of each period have no label.
Available fields are $open, $high, $low, $close, and $volume. You may use arithmetic and unary signs. Mean, Std, Sum, Min, Max, Rank, Ref, and Delta take (series, window). Corr takes (series1, series2, window). Log, Abs, and Sign take one argument.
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
To finalize, call submit_final(candidate=N) with the number of a candidate that returned status=ok. run_python and trial report the remaining time in remaining_seconds and the remaining Python executions in remaining_python_calls. When the Python budget is exhausted, you can still validate a prepared bundle if trials remain and finalize a successfully scored candidate before the deadline."""


def instructions(task, *, skill_file=None):
    """Render the complete public task for publication or a standalone YAML run."""
    price = ("Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate "
             "the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis."
             if task.research_price == "hfq" else
             "Research uses unadjusted prices (none). Open, high, low, and close are the original quoted prices.")
    visibility = (f"During research, you can access market data from {task.train[0]} through {task.train[1]}, inclusive. "
                  "The evaluator uses a continuous trading calendar for historical features, including any gap between periods. "
                  "Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.")
    if task.kind == "prediction":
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
        feedback = "This task allows zero validation trials. Call submit_final(source=...) to finalize your answer directly."
    sections = [visibility, price + " Volume is the original number of shares traded.", contract,
                feedback + " When submit_final returns frozen, the answer is final. End the task."]
    if task.research_sources:
        sections.append(research_guidance(task.research_sources))
    if skill_file:
        sections.append(Path(skill_file).read_text(encoding="utf-8").rstrip("\n"))
    sections.append(json.dumps(task.public_config(), ensure_ascii=False))
    return "\n\n".join(sections) + "\n"
