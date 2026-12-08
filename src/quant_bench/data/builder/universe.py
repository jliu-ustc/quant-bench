"""Point-in-time universe constituent loaders and float-cap benchmark weight reconstruction."""
from __future__ import annotations

import hashlib
import io
import os
import tarfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

from quant_bench.data.akshare_skill import data_proxy_env
from quant_bench.data.snapshot.schema import normalize_symbol

QLIB_COMMUNITY_LATEST_URL = "https://github.com/chenditc/investment_data/releases/latest"
QLIB_COMMUNITY_TAR_TEMPLATE = "https://github.com/chenditc/investment_data/releases/download/{tag}/qlib_bin.tar.gz"


@dataclass
class UniverseResolution:
    membership: pd.DataFrame  # columns: universe, market, symbol, start_date, end_date
    symbols: list[str]
    membership_mode: str
    provenance: dict[str, object]


def _requests_proxies() -> dict[str, str]:
    env = data_proxy_env()
    out = {}
    for k in ("http_proxy", "https_proxy"):
        v = env.get(k) or os.getenv(k) or os.getenv(k.upper())
        if v:
            out[k.split("_")[0]] = v
    return out


def parse_qlib_instruments_text(text: str, universe: str, *, market: str = "cn") -> pd.DataFrame:
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            parts = line.split()
        if len(parts) < 3:
            continue
        sym = normalize_symbol(parts[0], market=market)
        s_d = date.fromisoformat(parts[1][:10])
        e_d = date.fromisoformat(parts[2][:10])
        if s_d <= e_d:
            rows.append({"universe": universe, "market": market, "symbol": sym, "start_date": s_d, "end_date": e_d})
    return pd.DataFrame(rows, columns=["universe", "market", "symbol", "start_date", "end_date"])


def load_qlib_community_instruments(
    universes: list[str],
    cache_dir: Path,
    *,
    tag: str | None = None,
    market: str = "cn",
) -> UniverseResolution:
    """Download pinned or latest chenditc/investment_data release and extract instruments/*.txt."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    proxies = _requests_proxies() or None
    if tag is None:
        resp = requests.head(QLIB_COMMUNITY_LATEST_URL, allow_redirects=False, timeout=20, proxies=proxies)
        loc = resp.headers.get("location") or ""
        if "/tag/" not in loc:
            raise RuntimeError(f"cannot resolve latest chenditc/investment_data tag: status={resp.status_code} loc={loc}")
        tag = loc.rsplit("/tag/", 1)[-1].strip("/")

    wanted = {u: f"instruments/{u}.txt" for u in universes}
    cached_dir = cache_dir / f"qlib_community_{tag}"
    cached_dir.mkdir(parents=True, exist_ok=True)
    missing = {u: path for u, path in wanted.items() if not (cached_dir / f"{u}.txt").is_file()}

    tar_url = QLIB_COMMUNITY_TAR_TEMPLATE.format(tag=tag)
    tar_sha256 = None
    if missing:
        tar_path = cached_dir / "qlib_bin.tar.gz"
        if not tar_path.is_file():
            with requests.get(tar_url, stream=True, timeout=(15, 300), proxies=proxies) as r:
                r.raise_for_status()
                digest = hashlib.sha256()
                tmp = tar_path.with_suffix(".tmp")
                with tmp.open("wb") as out:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            out.write(chunk)
                            digest.update(chunk)
                tmp.replace(tar_path)
                tar_sha256 = digest.hexdigest()
        else:
            digest = hashlib.sha256()
            with tar_path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
            tar_sha256 = digest.hexdigest()

        with tarfile.open(tar_path, mode="r:gz") as archive:
            for member in archive:
                norm = member.name.lstrip("./")
                for uni, suffix in list(missing.items()):
                    if norm.endswith(suffix):
                        extracted = archive.extractfile(member)
                        if extracted is not None:
                            (cached_dir / f"{uni}.txt").write_bytes(extracted.read())
                            missing.pop(uni, None)
                if not missing:
                    break
        if missing:
            raise RuntimeError(f"instruments not found in {tar_url}: {sorted(missing)}")
        # Remove huge tarball after extracting instruments to save space
        tar_path.unlink(missing_ok=True)

    frames = []
    file_hashes = {}
    for uni in universes:
        f_path = cached_dir / f"{uni}.txt"
        raw = f_path.read_bytes()
        file_hashes[f"instruments/{uni}.txt"] = hashlib.sha256(raw).hexdigest()
        frames.append(parse_qlib_instruments_text(raw.decode("utf-8"), uni, market=market))
    membership = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["universe", "market", "symbol", "start_date", "end_date"]
    )
    symbols = sorted(membership["symbol"].unique().tolist())
    return UniverseResolution(
        membership=membership,
        symbols=symbols,
        membership_mode="point_in_time_qlib_community",
        provenance={
            "source": "chenditc/investment_data",
            "tag": tag,
            "url": tar_url,
            "tar_sha256": tar_sha256,
            "instrument_sha256": file_hashes,
        },
    )


def load_explicit_universe(
    symbols: list[str],
    start_date: date,
    end_date: date,
    *,
    universe_name: str = "custom",
    market: str = "cn",
) -> UniverseResolution:
    norm = sorted({normalize_symbol(s, market=market) for s in symbols})
    df = pd.DataFrame(
        [{"universe": universe_name, "market": market, "symbol": s, "start_date": start_date, "end_date": end_date} for s in norm],
        columns=["universe", "market", "symbol", "start_date", "end_date"],
    )
    return UniverseResolution(
        membership=df,
        symbols=norm,
        membership_mode="explicit_universe",
        provenance={"universe_name": universe_name, "symbols_count": len(norm)},
    )


def load_universe_from_file(
    path: str | Path,
    start_date: date,
    end_date: date,
    *,
    universe_name: str | None = None,
    market: str = "cn",
) -> UniverseResolution:
    p = Path(path).resolve()
    name = universe_name or p.stem
    if p.suffix.lower() in {".yaml", ".yml"}:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or "universe" not in cfg:
            raise ValueError(f"YAML file {p} does not define a 'universe' list")
        return load_explicit_universe(list(cfg["universe"]), start_date, end_date, universe_name=name, market=market)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        if {"symbol", "start_date", "end_date"}.issubset(df.columns):
            df = df.copy()
            df["universe"] = df["universe"].astype(str) if "universe" in df.columns else name
            df["market"] = df["market"].astype(str) if "market" in df.columns else market
            df["symbol"] = df["symbol"].map(lambda s: normalize_symbol(str(s), market=market))
            df["start_date"] = pd.to_datetime(df["start_date"]).dt.date
            df["end_date"] = pd.to_datetime(df["end_date"]).dt.date
            df = df[["universe", "market", "symbol", "start_date", "end_date"]]
            return UniverseResolution(
                membership=df,
                symbols=sorted(df["symbol"].unique().tolist()),
                membership_mode="point_in_time_custom",
                provenance={"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()},
            )
        col = "symbol" if "symbol" in df.columns else df.columns[0]
        return load_explicit_universe(df[col].astype(str).tolist(), start_date, end_date, universe_name=name, market=market)

    text = p.read_text(encoding="utf-8")
    first_nonempty = next((ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")), "")
    if "\t" in first_nonempty and len(first_nonempty.split("\t")) >= 3:
        df = parse_qlib_instruments_text(text, name, market=market)
        return UniverseResolution(
            membership=df,
            symbols=sorted(df["symbol"].unique().tolist()),
            membership_mode="point_in_time_custom",
            provenance={"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()},
        )
    syms = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return load_explicit_universe(syms, start_date, end_date, universe_name=name, market=market)


def published_index_changes():
    """Verified published changes, including issues no longer in the current index."""
    from importlib.resources import files
    import json

    source = files(__package__).joinpath("index_changes.json")
    rows = json.loads(source.read_text(encoding="utf-8"))
    return [(r["universe"], date.fromisoformat(r["effective"]), r["add"], r["drop"]) for r in rows]


def truncate_delisted_members(membership, trade_dates, delist_dates):
    """Membership ends on the last trading session before a known delisting."""
    from bisect import bisect_left

    out = membership.copy()
    if out.empty:
        return out
    days = sorted(trade_dates)
    keep = []
    for row in out.itertuples():
        delisted = delist_dates.get(row.symbol)
        if pd.notna(delisted) and delisted <= row.end_date:
            pos = bisect_left(days, delisted)
            if not pos or days[pos - 1] < row.start_date:
                continue
            out.at[row.Index, "end_date"] = days[pos - 1]
        keep.append(row.Index)
    return out.loc[keep].reset_index(drop=True)


def align_constituent_changes(membership, trade_dates, entries, notices=()):
    """Apply dated changes to the matching membership episode, moving exits with entries."""
    days = sorted(trade_dates)
    if not days or membership.empty:
        return membership.copy(), []
    previous = dict(zip(days[1:], days[:-1]))
    out = membership.copy()
    applied = []
    for universe, group in membership.groupby("universe", observed=True):
        active = group[group.end_date == days[-1]]
        # Each current admission describes only the current membership episode.
        known = {r.Index: entries[(universe, r.symbol)] for r in active.itertuples()
                 if (universe, r.symbol) in entries}
        for observed, incoming in group.groupby("start_date"):
            if observed not in previous:
                continue
            outgoing = group[group.end_date == previous[observed]]
            dates = {known[i] for i in incoming.index if i in known}
            # When coverage is incomplete, require the published roster for both sides.
            changes = []
            for uni, day, add, drop in notices:
                if uni != universe or set(add) != set(incoming.symbol):
                    continue
                # A merger successor can list after its predecessor has already left.
                former = group[group.symbol.isin(drop)]
                already_left = (outgoing.empty and not former.empty and
                                (former.end_date < day).all())
                if set(drop) == set(outgoing.symbol) or already_left:
                    changes.append(day)
            if len(changes) == 1:
                actual = changes[0]
                if dates and dates != {actual}:
                    continue
            elif len(incoming) == len(outgoing) and len(dates) == 1 and all(i in known for i in incoming.index):
                actual = next(iter(dates))
            else:
                continue
            if actual == observed or actual not in previous:
                continue
            lo, hi = sorted([actual, observed])
            # Do not move a roster across another membership change.
            if group.start_date.between(lo, hi, inclusive="neither").any():
                continue
            if (incoming.end_date < actual).any() or (outgoing.start_date >= actual).any():
                continue
            out.loc[incoming.index, "start_date"] = actual
            out.loc[outgoing.index, "end_date"] = previous[actual]
            applied.append({"universe": universe, "observed": observed.isoformat(),
                            "effective": actual.isoformat(), "additions": sorted(incoming.symbol),
                            "removals": sorted(outgoing.symbol)})
    return out, applied



def _akshare_constituent_entries(membership_df: pd.DataFrame, start_date: date, end_date: date):
    """Best-effort cross-check of latest active constituent entry dates against ak.index_stock_cons."""
    index_codes = {"csi300": "000300", "csi500": "000905"}
    report: dict[str, object] = {}
    entries = {}
    try:
        import akshare as ak
        env = data_proxy_env()
        for k, v in env.items():
            os.environ[k] = v
    except Exception:
        return entries, report

    for uni, code in index_codes.items():
        sub = membership_df.loc[membership_df["universe"] == uni]
        if sub.empty:
            continue
        try:
            cons = ak.index_stock_cons(symbol=code)
        except Exception as exc:
            report[uni] = {"status": f"skipped: {exc}"}
            continue
        if cons is None or cons.empty or "品种代码" not in cons.columns or "纳入日期" not in cons.columns:
            continue
        latest_start = sub.groupby("symbol")["start_date"].max().to_dict()
        checked = 0
        exact = 0
        mismatches = []
        for _, r in cons.iterrows():
            sym = normalize_symbol(str(r["品种代码"]), market="cn")
            raw_d = str(r["纳入日期"])[:10]
            try:
                inc_d = date.fromisoformat(raw_d)
            except ValueError:
                continue
            if not (start_date <= inc_d <= end_date):
                continue
            entries[(uni, sym)] = inc_d
            checked += 1
            got = latest_start.get(sym)
            if got == inc_d:
                exact += 1
            else:
                mismatches.append({"symbol": sym, "ak_in_date": raw_d, "bs_start_date": str(got)})
        report[uni] = {
            "checked_in_window": checked,
            "exact_matches": exact,
            "mismatch_count": len(mismatches),
            "sample_mismatches": mismatches[:10],
        }
    return entries, report


def load_baostock_exact_instruments(
    universes: list[str],
    start_date: date,
    end_date: date,
    trade_dates: list[date],
    cache_dir: Path,
    *,
    bs_client=None,
    market: str = "cn",
    progress_cb=None,
) -> UniverseResolution:
    """Resolve exact trading-day constituent intervals for csi300/csi500 via BaoStock binary search."""
    from quant_bench.data.builder.baostock_client import BaoStockClient

    own_client = bs_client is None
    client = BaoStockClient() if own_client else bs_client
    frames: list[pd.DataFrame] = []
    try:
        for uni in universes:
            df = client.resolve_exact_index_membership(
                uni,
                trade_dates,
                cache_dir=cache_dir,
                progress_cb=progress_cb,
            )
            frames.append(df)
    finally:
        if own_client:
            client.close()

    merged = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["universe", "market", "symbol", "start_date", "end_date"])
    )
    active = merged.loc[(merged["end_date"] >= start_date) & (merged["start_date"] <= end_date)].copy()
    symbols = sorted(active["symbol"].unique().tolist()) if not active.empty else []
    entries, cross_check = _akshare_constituent_entries(active, start_date, end_date)
    active, applied = align_constituent_changes(active, trade_dates, entries, published_index_changes())
    return UniverseResolution(
        membership=active,
        symbols=symbols,
        membership_mode="point_in_time_baostock_exact",
        provenance={
            "source": "baostock_binary_search",
            "universes": list(universes),
            "akshare_cons_cross_check": cross_check,
            "dated_constituent_changes": applied,
        },
    )


def _cap_weights(values: np.ndarray, cap: float | None) -> np.ndarray:
    total = float(values.sum())
    if total <= 0:
        return np.full(len(values), 1.0 / len(values), dtype=float)
    w = values / total
    if cap is None or cap >= 1.0 or len(w) * cap < 1.0 - 1e-9:
        return w
    for _ in range(20):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        rem = float(w[under].sum())
        if rem <= 0:
            break
        w[under] += excess * (w[under] / rem)
    return w / w.sum()


def reconstruct_float_cap_weights(
    daily_df: pd.DataFrame,
    membership_df: pd.DataFrame,
    *,
    caps: dict[str, float | None] | None = None,
) -> pd.DataFrame:
    """Reconstruct zero-lookahead daily benchmark weights using point-in-time raw_close * outstanding_share."""
    if daily_df.empty or membership_df.empty:
        return pd.DataFrame(columns=["universe", "date", "symbol", "weight"])
    cap_rules = {"csi300": 0.10, "csi500": 0.05, "csi1000": 0.05}
    if caps:
        cap_rules.update(caps)

    work = daily_df[["symbol", "date", "raw_close", "outstanding_share"]].copy()
    work["symbol"] = work["symbol"].astype(str)
    work["date"] = pd.to_datetime(work["date"]).dt.date
    work["circ_mv"] = work["raw_close"] * work["outstanding_share"]
    work = work.sort_values(["symbol", "date"])
    # Forward-fill last known point-in-time float market cap across temporary halts (never backward-fill!)
    work["circ_mv"] = work.groupby("symbol", sort=False)["circ_mv"].ffill()

    trade_dates = sorted(work["date"].unique())
    mv_lookup = work.set_index(["date", "symbol"])["circ_mv"]

    out_rows: list[dict] = []
    for uni, grp in membership_df.groupby("universe", sort=True):
        cap = cap_rules.get(str(uni), None)
        intervals = list(grp[["symbol", "start_date", "end_date"]].itertuples(index=False, name=None))
        for d in trade_dates:
            members = sorted({sym for sym, s_d, e_d in intervals if s_d <= d <= e_d})
            if not members:
                continue
            mvs = []
            for sym in members:
                val = mv_lookup.get((d, sym), np.nan)
                mvs.append(float(val) if pd.notna(val) and np.isfinite(val) and val > 0 else np.nan)
            arr = np.array(mvs, dtype=float)
            valid = np.isfinite(arr) & (arr > 0)
            if valid.any():
                med = float(np.median(arr[valid]))
                arr = np.where(valid, arr, med)
            else:
                arr = np.ones(len(members), dtype=float)
            weights = _cap_weights(arr, cap)
            for sym, wt in zip(members, weights):
                out_rows.append({"universe": str(uni), "date": d, "symbol": sym, "weight": float(wt)})
    return pd.DataFrame(out_rows, columns=["universe", "date", "symbol", "weight"])
