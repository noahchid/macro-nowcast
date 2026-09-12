from __future__ import annotations

"""
gdpnow_benchmark.py — Head-to-head vs Atlanta Fed GDPNow (Workstream A4)
========================================================================
Reconstructs GDPNow's intra-quarter trajectory from ALFRED vintages and compares
its MAE-by-horizon to our nowcast (results/backtest/nowcast_trajectory.csv), and to
an expanding AR(1) floor. All scored against the ADVANCE release on the same grid.

    PYTHONPATH=src python src/backtest/gdpnow_benchmark.py
"""

import os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT


def _gdpnow_asof_lookup(*, refresh=False, cache_dir=None) -> pd.DataFrame:
    """All GDPNow releases; cache supports new replay dates without another fetch."""
    from gdp.data.vintage_cache import load_releases
    return load_releases("GDPNOW", cache_dir, refresh=refresh)


def gdpnow_asof(allr: pd.DataFrame, period: pd.Timestamp, ref_date: pd.Timestamp):
    """GDPNow estimate for `period` as it stood on `ref_date` (latest vintage strictly before ref day)."""
    sub = allr[(allr["date"] == period) & (allr["realtime_start"] < ref_date)]
    if len(sub) == 0:
        return np.nan
    return float(sub.sort_values("realtime_start").iloc[-1]["value"])


def ar1_forecast(advance: pd.Series, period: pd.Timestamp, release_dates=None, ref_date=None) -> float:
    """Expanding AR(1) forecast of `period` using advance history strictly before it."""
    hist = advance[advance.index < period].dropna()
    if release_dates is not None and ref_date is not None:
        hist = hist[release_dates.reindex(hist.index) < ref_date]
    if len(hist) < 8:
        return float(hist.mean()) if len(hist) else np.nan
    y = hist.values[1:]
    x = hist.values[:-1]
    A = np.vstack([np.ones_like(x), x]).T
    c, phi = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(c + phi * hist.values[-1])


def _bucket(days: pd.Series) -> pd.Categorical:
    bins = [-1, 7, 21, 45, 75, 1000]
    labels = ["0-7d (≈release)", "8-21d", "22-45d", "46-75d", ">75d (early)"]
    return pd.cut(days, bins=bins, labels=labels)


def score_cached_benchmarks(trajectory: pd.DataFrame, cached: pd.DataFrame, allow_missing: bool = False) -> pd.DataFrame:
    """Refresh model columns, reusing only benchmark values on identical dated rows."""
    keys = ["quarter", "ref_date"]
    for frame in (trajectory, cached):
        if frame.duplicated(keys).any():
            raise ValueError("Duplicate quarter/reference-date benchmark keys")
    columns = keys + ["actual_advance", "gdpnow", "ar1"]
    joined = trajectory.merge(cached[columns], on=keys, how="left",
                              suffixes=("", "_cached"), validate="one_to_one", indicator=True)
    matched = joined["_merge"] == "both"
    if not allow_missing and (~matched).any():
        raise ValueError("Cached benchmarks do not cover every replay date; refresh benchmark vintages")
    if not np.allclose(joined.loc[matched, "actual_advance"], joined.loc[matched, "actual_advance_cached"], equal_nan=False):
        raise ValueError("Advance outcomes differ from cached benchmark outcomes")
    joined = joined.drop(columns=["actual_advance_cached", "_merge"])
    for name, forecast in (("ours", "nowcast"), ("gdpnow", "gdpnow"), ("ar1", "ar1")):
        joined[f"err_{name}"] = joined[forecast] - joined.actual_advance
    return joined


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--advance-path", type=Path, help="Explicit first-release target snapshot")
    ap.add_argument("--traj", default="gdp_nowcast_trajectory.csv")
    ap.add_argument("--cached-benchmarks", help="Reuse dated GDPNow/AR1 columns from an existing scored CSV")
    ap.add_argument("--allow-missing-benchmarks", action="store_true", help="Keep unmatched dates with unavailable benchmark values")
    ap.add_argument("--refresh-vintages", action="store_true", help="Refresh durable ALFRED cache")
    ap.add_argument("--out", default="gdp_nowcast_trajectory_scored.csv")
    args = ap.parse_args()
    from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates

    traj = pd.read_csv(ROOT / "results" / "backtest" / args.traj,
                       parse_dates=["ref_date"])
    advance = load_advance_gdp(args.advance_path)
    release_dates = load_advance_release_dates(args.advance_path)
    q_start = {f"{ts.year}-Q{(ts.month-1)//3+1}": ts for ts in advance.index}

    if args.cached_benchmarks:
        cached = pd.read_csv(ROOT / "results" / "backtest" / args.cached_benchmarks, parse_dates=["ref_date"])
        traj = score_cached_benchmarks(traj, cached, allow_missing=args.allow_missing_benchmarks)
    else:
        print("Fetching GDPNow vintage history from ALFRED ...")
        allr = _gdpnow_asof_lookup(refresh=args.refresh_vintages)

        gdpnow_vals, ar1_vals = [], []
        for _, r in traj.iterrows():
            period = q_start.get(r["quarter"])
            gdpnow_vals.append(gdpnow_asof(allr, period, r["ref_date"]) if period is not None else np.nan)
            ar1_vals.append(ar1_forecast(advance, period, release_dates, r["ref_date"]) if period is not None else np.nan)
        traj["gdpnow"] = gdpnow_vals
        traj["ar1"] = ar1_vals
        traj["err_ours"] = traj["nowcast"] - traj["actual_advance"]
        traj["err_gdpnow"] = traj["gdpnow"] - traj["actual_advance"]
        traj["err_ar1"] = traj["ar1"] - traj["actual_advance"]

    covid = {"2020-Q1", "2020-Q2", "2020-Q3"}
    d = traj[~traj["quarter"].isin(covid)].copy()
    # only rows where GDPNow had an estimate (fair head-to-head)
    d = d[d["gdpnow"].notna()]
    d["bucket"] = _bucket(d["days_to_release"])

    def mae(col):
        return d.groupby("bucket", observed=True)[col].apply(lambda e: e.abs().mean())

    table = pd.DataFrame({
        "ours_mae": mae("err_ours"),
        "gdpnow_mae": mae("err_gdpnow"),
        "ar1_mae": mae("err_ar1"),
        "n": d.groupby("bucket", observed=True).size(),
    }).round(2)
    table["ours_minus_gdpnow"] = (table["ours_mae"] - table["gdpnow_mae"]).round(2)

    overall = pd.DataFrame({
        "ours_mae": [d["err_ours"].abs().mean()],
        "gdpnow_mae": [d["err_gdpnow"].abs().mean()],
        "ar1_mae": [d["err_ar1"].abs().mean()],
        "n": [len(d)],
    }, index=["OVERALL (ex-COVID)"]).round(2)

    print("\n=== MAE by horizon vs ADVANCE — ours vs GDPNow vs AR(1) (ex-COVID) ===")
    print(table.to_string())
    print("\n" + overall.to_string())

    out = ROOT / "results" / "backtest" / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    traj.to_csv(out, index=False)
    source = ROOT / "results" / "backtest" / args.traj
    out.with_suffix(".manifest.json").write_text(json.dumps({
        "source_trajectory": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scored_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "rows": len(traj),
        "bridge_missing": int(traj.bridge.isna().sum()),
        "gdpnow_missing": int(traj.gdpnow.isna().sum()),
        "benchmark_source": args.cached_benchmarks or "durable ALFRED release cache",
        "gdpnow_cache_sha256": (hashlib.sha256((ROOT / "data/processed/gdp_vintages/GDPNOW.csv").read_bytes()).hexdigest()
                                 if not args.cached_benchmarks else None),
        "advance_sha256": hashlib.sha256((args.advance_path or ROOT / "data/processed/gdp_quarterly_advance.csv").read_bytes()).hexdigest(),
        "gdpnow_policy": "strictly before forecast date; no intraday timestamps",
        "ar1_policy": "legacy cached" if args.cached_benchmarks else "advance history released strictly before forecast date",
    }, indent=2))
    print(f"\nSaved scored trajectory -> {out}")


if __name__ == "__main__":
    main()
