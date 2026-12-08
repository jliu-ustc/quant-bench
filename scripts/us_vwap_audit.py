"""Read-only member-day VWAP gap inventory and optional unadjusted Tushare us_daily cross-check."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def gaps(snapshot, reasons, start, end):
    market = snapshot / "market"
    columns = ["symbol", "date", "raw_open", "raw_high", "raw_low", "raw_close", "volume", "amount"]
    bars = pd.read_parquet(market / "market_daily.parquet", columns=columns)
    bars["date"] = pd.to_datetime(bars.date)
    bars = bars[bars.date.between(start, end) & bars.volume.gt(0)]
    membership = pd.read_parquet(market / "universe_membership.parquet")
    daily = bars.merge(membership[["symbol", "start_date", "end_date"]], on="symbol")
    daily = daily[daily.date.between(pd.to_datetime(daily.start_date), pd.to_datetime(daily.end_date))]
    keys = ["symbol", "date"]
    if daily.duplicated(keys).any():
        raise ValueError("ambiguous membership intervals")
    missing = daily.loc[daily.amount.isna(), columns[:-1]].copy()
    report = pd.read_csv(reasons, parse_dates=["date"], usecols=keys + ["reason"])
    missing = missing.merge(report, on=keys, how="left", validate="one_to_one")
    if missing.reason.isna().any():
        raise ValueError("missing reason report is inconsistent with the snapshot")
    return len(daily), missing.sort_values(keys)


def compare(missing, vendor):
    """Keep disagreement visible. Never mix a foreign volume with the snapshot's amount."""
    fields = ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount", "vwap"]
    other = vendor[fields].rename(columns={"ts_code":"symbol", "trade_date":"date"}).copy()
    other["date"] = pd.to_datetime(other.date.astype(str), format="%Y%m%d")
    for key in fields[2:]:
        other[key] = pd.to_numeric(other[key], errors="coerce")
    out = missing.merge(other, on=["symbol","date"], how="left", validate="one_to_one", indicator=True)
    positive = (np.isfinite(out[fields[2:]]) & out[fields[2:]].gt(0)).all(axis=1)
    prices = np.logical_and.reduce([np.isclose(out[f"raw_{k}"], out[k], rtol=0, atol=.005)
                                    for k in ("open", "high", "low", "close")])
    implied = out.amount / out.vol.where(out.vol.gt(0))
    out["check"] = np.select(
        [out._merge.eq("left_only"), ~positive, ~prices, out.volume.ne(out.vol),
         ~np.isclose(implied, out.vwap, atol=.0051, rtol=0),
         ~implied.between(out.raw_low, out.raw_high)],
        ["missing", "invalid_vendor_bar", "price_mismatch", "volume_mismatch",
         "vwap_mismatch", "review_trade_scope"], default="matched_for_review")
    return out.drop(columns="_merge")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("reasons", type=Path, help="collector's member-day missing.csv")
    p.add_argument("output", type=Path)
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2026-03-31")
    p.add_argument("--us-daily", type=Path, help="unadjusted Tushare us_daily CSV export")
    args = p.parse_args()
    total, rows = gaps(args.snapshot, args.reasons, args.start, args.end)
    print("missing",len(rows),"of",total,rows.reason.value_counts().to_dict())
    if args.us_daily:
        rows = compare(rows, pd.read_csv(args.us_daily))
        print(rows.check.value_counts().to_dict())
    rows.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
