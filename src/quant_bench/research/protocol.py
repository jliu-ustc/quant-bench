"""Public task contracts shared by Pi and independent MCP clients."""
from quant_bench.contracts import FACTOR_PAIR_PERCENT, FACTOR_VALID_DAY_PERCENT


_MARKET_DATA = """Call search_interfaces(keyword="") to list available datasets. describe_interface(interface=...) returns the fields and date range for a dataset.
get_data(symbol=..., start=..., end=..., columns=[...]) retrieves one stock from the task universe. Use YYYY-MM-DD dates. Each row includes the date automatically.
preview contains up to the first 8 rows. row_count is the size of the full result. Pass result_id to compute_result or aggregate_result to work with all rows."""

_FACTOR = f"""Submit one Qlib expression of at most 512 characters. It assigns each stock a factor score after the market closes on the signal date. The target return is the next trading day's close divided by the signal day's close, minus one.
Available fields are $open, $high, $low, $close, and $volume. You may use arithmetic and unary signs. Mean, Std, Sum, Min, Max, Rank, Ref, and Delta take (series, window). Corr takes (series1, series2, window). Log, Abs, and Sign take one argument.
Windows range from 1 to 252 trading days. Ref($close, 1) refers to the previous trading day's close. Rank computes a stock's percentile rank within its own trailing window. Daily RankIC measures the correlation across stocks between their factor ranks and realized return ranks.
Provide finite factor scores for {FACTOR_PAIR_PERCENT}% of stock-days with finite return labels. RankIC must be defined on at least {FACTOR_VALID_DAY_PERCENT}% of days with distinct returns. Partial ties receive average ranks. RankIC is undefined when all factor scores on a day are tied.
Validation reports eligibility, reasons, score coverage (pairs / eligible_pairs), days with valid ranks (valid_days / eligible_days), and metrics including IC and RankIC."""

_PORTFOLIO = """Submit a pure Python function weights(state) that maps stock symbols to target portfolio weights. An omitted symbol has target weight zero. You may hold cash and use Python built-ins and the preloaded math module.
state includes date, cash, weights, limits, predictions (the negative trailing five-trading-day return), and history (the most recent 20 daily returns through the signal date). Both predictions and history use research closing prices.
Set target weights after the close. On the next trading day, the evaluator credits ex-date cash dividends on record-date holdings and sizes fractional shares using the pre-open reference price. Orders fill at the unadjusted opening price. Sells execute first. If available cash is insufficient, buys are scaled down proportionally.
Gross turnover is the sum of the absolute values of buys and sells divided by opening portfolio value. Confirmed opening suspensions and zero-volume days prevent fills. With price_limits=ignore, an order can fill at the limit price. With price_limits=directional, a buy is skipped at or above the supplied upper limit and a sell at or below the supplied lower limit. A missing limit leaves that direction unrestricted. no_price_limit exempts both directions.
Validation reports annualized return (arr), Sharpe ratio (sr), maximum drawdown (mdd), Calmar ratio (cr), and mean daily gross turnover (mean_turnover)."""

_PREDICTION = """Train a return prediction model using the supplied training table. run_python(source) runs Python 3.12 in an offline Linux container. Each call starts a fresh interpreter. Files under /work persist across calls.
The container provides 1 CPU, 2 GiB of memory, and 128 MiB of workspace. Each call accepts up to 32 KiB of code and returns the exit code and up to 8 KiB of output.
Available libraries include NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, and CPU PyTorch 2.6.0.
{training_data}
The training label y is the next trading day's close divided by today's close, minus one. You can compare alternatives on chronological splits within the training period. Exclude training examples whose labels cross a split boundary.
Prepare a directory under /work containing predict.py and all assets required for inference. The bundle size limit is 32 MiB. Load assets using paths relative to the bundle root.
predict(history, as_of, symbols) receives a pandas DataFrame of {features} from the start of the public history through the decision date, the decision date as a YYYY-MM-DD string, and a list of stock symbols. The date and symbol columns contain strings. Return a dictionary with one finite next-trading-day close-to-close return prediction for every requested symbol.
Validation and hidden testing each import predict.py once in a fresh inference container. Each reply has a 25-second limit, and the entire inference run has a 120-second limit. The container receives the submitted bundle and daily history. Save all fitted assets in the bundle because the training table and labels are available only during research.
Call trial(bundle_dir="model") to validate an immutable snapshot of /work/model. bundle_dir is relative to /work. Validation reports MSE, mean daily cross-sectional RankIC, RankICIR, the number of valid days, and the sample count.
To finalize, call submit_final(candidate=N) with the number of a candidate that returned status=ok. run_python and trial report the remaining research time in remaining_seconds."""


def instructions(task):
    price = ("Research uses backward-adjusted prices (hfq). Open, high, low, and close prices already incorporate "
             "the vendor's adjustment factors, so returns across ex-dividend and other corporate action dates use a common price basis."
             if task.research_price == "hfq" else
             "Research uses unadjusted prices (none). Open, high, low, and close are the original quoted prices.")
    visibility = (f"During research, you can access market data from {task.train[0]} through {task.train[1]}, inclusive. "
                  "The evaluator uses a continuous trading calendar for historical features, including any gap between periods. "
                  "Validation returns aggregate feedback. The evaluator runs the hidden test after you finalize your submission.")
    if task.kind == "prediction":
        if task.prediction_inputs == "alpha158":
            data = ("Use run_python to read /data/train/alpha158.csv. It contains symbol, date, 158 Qlib Alpha158 factor columns, and y. "
                    "Factor values may be missing. The primary metric is MSE, and lower is better.")
            features = "the same 158 Alpha158 factors"
        else:
            data = "Use run_python to read /data/train/bars.csv. It contains symbol, date, open, high, low, close, volume, and y."
            features = "daily open, high, low, close, and volume"
        contract = _PREDICTION.format(training_data=data, features=features)
    else:
        contract = _MARKET_DATA + "\n\n" + (_FACTOR if task.kind == "factor" else _PORTFOLIO)
        if task.admission:
            contract += ("\n\nYou may call list_reference_factors(offset=0, limit=20) to inspect the fixed "
                         "reference formulas. Validation trials report the closest reference, signed mean daily "
                         "rank correlation and comparable days on validation data. Library admission is evaluated "
                         "separately after freezing. Only the final frozen expression is considered.")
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
    return "\n\n".join((visibility, price + " Volume is the original number of shares traded.", contract,
                        feedback + " When submit_final returns frozen, the answer is final. End the task."))
