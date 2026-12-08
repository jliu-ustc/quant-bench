#!/usr/bin/env python3
"""Thin CLI entrypoint for CN and US market snapshots."""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from quant_bench.data.market.collector import (
    BAOSTOCK_WORKERS,
    DEFAULT_END,
    DEFAULT_START,
    DEFAULT_UNIVERSE,
    collect_snapshot,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect CN or US market snapshots (v2.0 Parquet schema)."
    )
    parser.add_argument("--market", choices=["cn", "us"], default="cn")
    parser.add_argument("--start", default=DEFAULT_START, help=f"Start date YYYY-MM-DD (default: {DEFAULT_START})")
    parser.add_argument("--end", default=DEFAULT_END, help=f"End date YYYY-MM-DD (default: {DEFAULT_END})")
    parser.add_argument(
        "--universe",
        default=None,
        help=f"Default CN: {DEFAULT_UNIVERSE}. Default US: sp500. Or comma-separated tickers.",
    )
    parser.add_argument("--output", required=True, help="Output snapshot directory path")
    parser.add_argument("--snapshot-id", default=None, help="Optional snapshot_id (defaults to output directory name)")
    parser.add_argument("--cache-dir", default=None, help="Optional directory for resumable source cache")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="CN: 1 (serial BaoStock), US: 4 by default",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directory if it already exists")
    parser.add_argument(
        "--no-official-notices",
        action="store_true",
        help="Disable local index_changes.json alignment for CSI300/CSI500",
    )
    parser.add_argument("--skip-verify", action="store_true", help="Skip final verify_snapshot() pass")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    collector = collect_snapshot
    options = {}
    if args.market == "us":
        from quant_bench.data.market.us_collector import collect_snapshot as collector
        workers = 4
        universe = "sp500"
    else:
        workers = BAOSTOCK_WORKERS
        universe = DEFAULT_UNIVERSE
        options["apply_official_notices"] = not args.no_official_notices
    collector(
        output_dir=Path(args.output),
        start_date=date.fromisoformat(args.start),
        end_date=date.fromisoformat(args.end),
        universe_spec=args.universe or universe,
        snapshot_id=args.snapshot_id,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        workers=workers if args.workers is None else args.workers,
        overwrite=args.overwrite,
        verify=not args.skip_verify,
        **options,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
