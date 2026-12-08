"""Verify frozen quarter artifacts and export comparable portfolio acceptance tables."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quant_bench.walk_forward import aggregate

METHODS = ("cash", "equal", "rank", "retain", "risk")
LEVELS = ("easy", "medium", "hard")


def summarize(folder):
    records = []
    quarters = []
    for market in ("cn", "us"):
        calibration = json.loads((folder / f"calibration-{market}.json").read_text())
        for horizon in (1, 5):
            for fold in (1, 2, 3):
                signal_hashes = set()
                for level in LEVELS:
                    task = f"portfolio_{market}_{horizon}d_{level}_wf{fold}"
                    for method in METHODS:
                        row = json.loads((folder / "formal" / task / method / "completed.json").read_text())
                        if row["task_id"] != task or row["method"] != method or row["snapshot_sha256"] != calibration["snapshot"]:
                            raise ValueError(f"{task} {method}: contract mismatch")
                        path = Path(row["run"])
                        metrics = row["metrics"]
                        nav = pd.read_parquet(path / "nav.parquet").nav.to_numpy()
                        daily = nav[1:] / nav[:-1] - 1.
                        raw = 252 * (np.mean(daily) - 2 * np.var(daily, ddof=1))
                        risk = pd.read_parquet(path / "allocation-risk.parquet")
                        excess = 0.
                        if level == "hard":
                            excess = float((risk.tracking_error_pp.fillna(0.) - calibration["tracking_limit_pp"]).clip(lower=0).sum())
                        passed = level != "hard" or excess <= calibration["quarterly_allowance"]
                        score = raw if passed else min(raw, 0.)
                        for name, value in [("portfolio_utility", score), ("raw_utility", raw), ("cumulative_excess_pp_days", excess)]:
                            if not math.isclose(metrics[name], value, abs_tol=1e-10):
                                raise ValueError(f"{task} {method}: inconsistent {name}")
                        if passed != metrics["risk_qualified"]:
                            raise ValueError(f"{task} {method}: inconsistent risk decision")
                        events = (json.loads(line) for line in (path / "events.jsonl").read_text().splitlines())
                        signal, = {e["sha256"] for e in events if e.get("interface") == "fixed_allocation_signals" and e["params"]["stage"] == "test"}
                        signal_hashes.add(signal)
                        trades = pd.read_parquet(path / "trades.parquet")
                        execution = {}
                        if "slippage_cost" in metrics:
                            fills = trades.loc[(trades.buy + trades.sell) > 0]
                            shares = (fills.buy + fills.sell) / fills.raw_fill_price.astype(float)
                            slip = (shares * (fills.raw_fill_price - fills.raw_open).abs()).sum()
                            count = int(trades.volume_limited.eq(True).sum())
                            if (not np.isfinite(shares).all() or not (shares <= fills.volume_cap_shares + 1e-7).all()
                                    or not math.isclose(slip, metrics["slippage_cost"], rel_tol=1e-8, abs_tol=1e-7)
                                    or count != metrics["volume_limited_orders"]):
                                raise ValueError(f"{task} {method}: inconsistent execution ledger")
                            execution = dict(slippage_cost=metrics["slippage_cost"], volume_limited_orders=count,
                                             filled_orders=len(fills))
                        target = trades.groupby("execution_date").target_weight.sum().mean()
                        # Terminal open has no order. Compare requested and executed exposures on order dates.
                        filled = risk.set_index("execution_date").stock_weight.reindex(trades.execution_date.unique()).mean()
                        quarters.append(dict(task_id=task, market=market, horizon=horizon, level=level,
                            fold=fold, method=method, score=score, raw_utility=raw, risk_qualified=passed, **execution,
                            mean_turnover=metrics["mean_turnover"], fees=metrics["fees"],
                            mean_target_stock_weight=target, mean_postfill_stock_weight=filled,
                            excess_pp_days=excess, breach_days=metrics["breach_days"], max_drawdown=metrics["mdd"],
                            snapshot_sha256=row["snapshot_sha256"], rules_sha256=row["rules_sha256"], signal_sha256=signal))
                        records.append(dict(row, harness="mechanical", model=method))
                if len(signal_hashes) != 1:
                    raise ValueError("strategies did not receive identical common forecasts")
    rows = pd.DataFrame(quarters)
    rows.to_csv(folder / "scores.csv", index=False)
    summaries = []
    for group in aggregate(records):
        if group["status"] != "scored":
            raise ValueError(f"incomplete WFO result: {group}")
        _, market, horizon, level = group["task_id"].split("_")
        selected = rows[(rows.market == market) & (rows.horizon == int(horizon[:-1])) &
                        (rows.level == level) & (rows.method == group["model"])]
        execution = {}
        if "slippage_cost" in selected and selected.slippage_cost.notna().all():
            execution = dict(avg_slippage_cost=selected.slippage_cost.mean(),
                             volume_limited_orders=int(selected.volume_limited_orders.sum()),
                             filled_orders=int(selected.filled_orders.sum()))
        summaries.append(dict(task_id=group["task_id"], market=market, horizon=int(horizon[:-1]), level=level, **execution,
            method=group["model"], score=group["score"], q1=group["quarters"][0],
            q2=group["quarters"][1], q3=group["quarters"][2], qualified_quarters=int(selected.risk_qualified.sum()),
            avg_turnover=selected.mean_turnover.mean(), avg_fees=selected.fees.mean(),
            avg_excess_pp_days=selected.excess_pp_days.mean()))
    pd.DataFrame(summaries).to_csv(folder / "summary.csv", index=False)
    print(f"{len(rows)} quarterly scores, {len(summaries)} three-quarter scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)

