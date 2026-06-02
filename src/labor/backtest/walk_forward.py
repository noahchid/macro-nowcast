"""
walk_forward.py — Walk-Forward Backtesting for Labor Market Models
====================================================================
Backtests claims (weekly), unemployment (monthly), and NFP (monthly).
Computes threshold probabilities via bootstrap for trading backtest integration.

Usage:
    cd /Users/noahc/projects/labor
    PYTHONPATH=src python3 src/backtest/walk_forward.py
    PYTHONPATH=src python3 src/backtest/walk_forward.py --start 2019-01-01
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from labor.models.claims_model import ClaimsModel
from labor.models.bridge_model import BridgeModel
from labor.models.ensemble_model import EnsembleNFPModel
from labor.models.model_registry import TargetConfig

from shared.paths import ROOT, DATA_PROC

COVID_START = "2020-03-01"
COVID_END = "2020-06-30"

NFP_THRESHOLDS = [0, 50, 100, 150, 200]


def backtest_nfp(
    monthly_df: pd.DataFrame,
    config: TargetConfig,
    oos_start: str = "2019-01-01",
    n_boot: int = 1000,
    no_ensemble: bool = False,
    residual_scale: float = 1.0,
) -> pd.DataFrame:
    """Walk-forward backtest for NFP with ensemble model.

    COVID exclusion is always on. 3-month average columns always computed.

    Args:
        no_ensemble: If True, use single OLS BridgeModel (debugging only).
    """
    target_col = config.key
    df = monthly_df.copy()

    dates = df.loc[oos_start:].index
    results = []
    t0 = time.time()

    # We re-instantiate the model each iteration (expanding window),
    # but carry forward the OOS error history for weighting
    ols_errors = []
    ridge_errors = []

    for i, date in enumerate(dates):
        if i == 0:
            continue
        train_end = str(dates[i - 1])[:10]

        if no_ensemble:
            model = BridgeModel(config, exclude_covid=True)
            if not model.fit(df.loc[:train_end], train_end=train_end):
                continue
            fc = model.forecast_one(df.loc[:train_end], date)
        else:
            model = EnsembleNFPModel(config)
            # Replay OOS error history for weighting
            for ols_e, ridge_e in zip(ols_errors, ridge_errors):
                model.record_oos_error(ols_e, ridge_e)
            if not model.fit(df.loc[:train_end], train_end=train_end):
                continue
            # Get component forecasts for error tracking
            components = model.forecast_components(df.loc[:train_end], date)
            fc = model.forecast_one(df.loc[:train_end], date)

        if np.isnan(fc):
            continue

        actual = df.loc[date, target_col] if target_col in df.columns else np.nan
        if np.isnan(actual):
            continue

        # Track per-model errors for inverse-MSE weighting
        if not no_ensemble:
            ols_fc = components["ols"]
            ridge_fc = components["ridge"]
            if not np.isnan(ols_fc):
                ols_errors.append(ols_fc - actual)
            if not np.isnan(ridge_fc):
                ridge_errors.append(ridge_fc - actual)

        # Bootstrap threshold probabilities
        rng = np.random.default_rng(int(date.timestamp()))
        samples = model.bootstrap_samples(fc, n_boot=n_boot, rng=rng,
                                          residual_scale=residual_scale)

        probs = {}
        for t in NFP_THRESHOLDS:
            probs[f"prob_gt_{t}"] = float(np.mean(samples > t))
        probs["prob_lt_0"] = float(np.mean(samples < 0))

        ci_lower = float(np.percentile(samples, 5))
        ci_upper = float(np.percentile(samples, 95))

        # 3-month average (post-hoc): forecast_T + actual_{T-1} + actual_{T-2}
        prev_dates = [d for d in dates[:i] if d < date]
        if len(prev_dates) >= 2:
            actual_t1 = df.loc[prev_dates[-1], target_col] if target_col in df.columns else np.nan
            actual_t2 = df.loc[prev_dates[-2], target_col] if target_col in df.columns else np.nan
            forecast_3m = (fc + actual_t1 + actual_t2) / 3
            actual_3m = (actual + actual_t1 + actual_t2) / 3
            error_3m = forecast_3m - actual_3m
        else:
            forecast_3m = np.nan
            actual_3m = np.nan
            error_3m = np.nan

        row = {
            "date": date,
            "forecast": fc,
            "actual": actual,
            "error": fc - actual,
            "abs_error": abs(fc - actual),
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "forecast_3m": forecast_3m,
            "actual_3m": actual_3m,
            "error_3m": error_3m,
        }
        row.update(probs)
        results.append(row)

        elapsed = time.time() - t0
        if (i + 1) % 24 == 0 or i == len(dates) - 1:
            print(f"  NFP [{i}/{len(dates)-1}] date={str(date)[:10]}  ({elapsed:.1f}s)")

    return pd.DataFrame(results)


def backtest_claims(
    weekly_df: pd.DataFrame,
    config: TargetConfig,
    oos_start: str = "2019-01-01",
) -> dict:
    """Walk-forward claims backtest (returns summary metrics only)."""
    actuals, forecasts = [], []
    dates = weekly_df.loc[oos_start:].index
    for i, date in enumerate(dates):
        if i == 0:
            continue
        train_end = str(dates[i - 1])[:10]
        model = ClaimsModel(config)
        train_data = weekly_df.loc[:train_end]
        if not model.fit(train_data, train_end=train_end):
            continue
        fc = model.forecast_one(train_data, date)
        actual = weekly_df.loc[date, config.key] if config.key in weekly_df.columns else np.nan
        if np.isnan(fc) or np.isnan(actual):
            continue
        actuals.append(actual)
        forecasts.append(fc)
    return _compute_metrics(np.array(actuals), np.array(forecasts), dates[1:len(actuals)+1])


def backtest_bridge(
    monthly_df: pd.DataFrame,
    config: TargetConfig,
    oos_start: str = "2019-01-01",
) -> dict:
    """Walk-forward bridge model backtest (returns summary metrics only)."""
    actuals, forecasts = [], []
    dates = monthly_df.loc[oos_start:].index
    for i, date in enumerate(dates):
        if i == 0:
            continue
        train_end = str(dates[i - 1])[:10]
        model = BridgeModel(config)
        train_data = monthly_df.loc[:train_end]
        if not model.fit(train_data, train_end=train_end):
            continue
        fc = model.forecast_one(train_data, date)
        actual = monthly_df.loc[date, config.key] if config.key in monthly_df.columns else np.nan
        if np.isnan(fc) or np.isnan(actual):
            continue
        actuals.append(actual)
        forecasts.append(fc)
    return _compute_metrics(np.array(actuals), np.array(forecasts), dates[1:len(actuals)+1])


def _compute_metrics(actuals: np.ndarray, forecasts: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    if len(actuals) == 0:
        return {"n": 0}
    errors = forecasts - actuals
    abs_errors = np.abs(errors)
    full = {"n": len(actuals), "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "mae": float(np.mean(abs_errors)), "bias": float(np.mean(errors))}
    if len(actuals) > 1:
        actual_dir = np.diff(actuals) > 0
        fc_dir = np.diff(forecasts) > 0
        full["directional_accuracy"] = float(np.mean(actual_dir == fc_dir))
    if len(actuals) > 1:
        naive_errors = np.diff(actuals)
        full["naive_rmse"] = float(np.sqrt(np.mean(naive_errors ** 2)))
    mask_dates = pd.to_datetime(dates[:len(actuals)])
    non_covid = ~((mask_dates >= COVID_START) & (mask_dates <= COVID_END))
    if non_covid.sum() > 0:
        nc_errors = errors[non_covid]
        full["ex_covid_rmse"] = float(np.sqrt(np.mean(nc_errors ** 2)))
        full["ex_covid_mae"] = float(np.mean(np.abs(nc_errors)))
        full["ex_covid_n"] = int(non_covid.sum())
    return full


def format_backtest_report(results: dict[str, dict], nfp_df: pd.DataFrame | None = None) -> str:
    lines = ["=" * 60, " WALK-FORWARD BACKTEST RESULTS", "=" * 60]
    for target, metrics in results.items():
        lines.append(f"\n  {target.upper()}")
        lines.append(f"    N obs:               {metrics.get('n', 0)}")
        lines.append(f"    RMSE:                {metrics.get('rmse', 'N/A'):.1f}")
        lines.append(f"    MAE:                 {metrics.get('mae', 'N/A'):.1f}")
        lines.append(f"    Bias:                {metrics.get('bias', 'N/A'):+.1f}")
        if "directional_accuracy" in metrics:
            lines.append(f"    Directional Acc:     {metrics['directional_accuracy']:.1%}")
        if "ex_covid_rmse" in metrics:
            lines.append(f"    Ex-COVID RMSE:       {metrics['ex_covid_rmse']:.1f}")

    if nfp_df is not None and len(nfp_df) > 0:
        lines.append(f"\n  NFP WALK-FORWARD (with probabilities)")
        lines.append(f"    N months:            {len(nfp_df)}")
        lines.append(f"    MAE:                 {nfp_df['abs_error'].mean():.1f}K")
        lines.append(f"    RMSE:                {np.sqrt((nfp_df['error'] ** 2).mean()):.1f}K")
        lines.append(f"    Bias:                {nfp_df['error'].mean():+.1f}K")

        # Bootstrap calibration: 90% CI coverage
        if "ci_lower" in nfp_df.columns and "ci_upper" in nfp_df.columns:
            in_ci = (nfp_df["actual"] >= nfp_df["ci_lower"]) & (nfp_df["actual"] <= nfp_df["ci_upper"])
            coverage = in_ci.mean()
            lines.append(f"    90% CI coverage:     {coverage:.1%} (target: 90%)")

            # Ex-COVID coverage
            nc = nfp_df[~((pd.to_datetime(nfp_df["date"]) >= COVID_START) &
                          (pd.to_datetime(nfp_df["date"]) <= COVID_END))]
            if len(nc) > 0:
                nc_in_ci = (nc["actual"] >= nc["ci_lower"]) & (nc["actual"] <= nc["ci_upper"])
                lines.append(f"    Ex-COVID coverage:   {nc_in_ci.mean():.1%}")

        # Ex-COVID metrics
        nc = nfp_df[~((pd.to_datetime(nfp_df["date"]) >= COVID_START) &
                      (pd.to_datetime(nfp_df["date"]) <= COVID_END))]
        if len(nc) > 0:
            lines.append(f"\n    Ex-COVID (N={len(nc)}):")
            lines.append(f"      MAE:               {nc['abs_error'].mean():.1f}K")
            lines.append(f"      Bias:              {nc['error'].mean():+.1f}K")

        # 3-month average metrics
        if "error_3m" in nfp_df.columns:
            nc_3m = nc.dropna(subset=["error_3m"]) if len(nc) > 0 else pd.DataFrame()
            if len(nc_3m) > 0:
                lines.append(f"\n    3-Month Average (ex-COVID, N={len(nc_3m)}):")
                lines.append(f"      MAE:               {nc_3m['error_3m'].abs().mean():.1f}K")
                lines.append(f"      Bias:              {nc_3m['error_3m'].mean():+.1f}K")

        # Threshold accuracy table
        nc = nfp_df[~((pd.to_datetime(nfp_df["date"]) >= COVID_START) &
                      (pd.to_datetime(nfp_df["date"]) <= COVID_END))]
        if len(nc) > 0:
            lines.append(f"\n    Threshold accuracy (ex-COVID, N={len(nc)}):")
            for t in NFP_THRESHOLDS:
                col = f"prob_gt_{t}"
                if col in nc.columns:
                    pred = nc[col] > 0.5
                    actual_above = nc["actual"] > t
                    acc = (pred == actual_above).mean()
                    lines.append(f"      NFP > {t:>3d}K:  {acc:.1%}")
            if "prob_lt_0" in nc.columns:
                pred = nc["prob_lt_0"] > 0.5
                actual_below = nc["actual"] < 0
                acc = (pred == actual_below).mean()
                lines.append(f"      NFP <   0K:  {acc:.1%}")

    lines.append(f"\n{'=' * 60}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Labor walk-forward backtest")
    parser.add_argument("--start", type=str, default="2019-01-01")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--no-ensemble", action="store_true",
                        help="Use single OLS model instead of ensemble (debugging)")
    parser.add_argument("--residual-scale", type=float, default=1.0,
                        help="Scale factor for bootstrap residuals (>1 widens CIs)")
    args = parser.parse_args()

    from labor.models.model_registry import load_config, build_target_configs

    config = load_config()
    target_configs = build_target_configs(config)

    monthly = pd.read_csv(DATA_PROC / "macro_monthly.csv", index_col="date", parse_dates=True)

    from labor.data.transforms import compute_all_transforms
    monthly = compute_all_transforms(monthly)

    print(f"Labor Walk-Forward Backtest")
    print(f"  Start: {args.start}")
    print(f"  Bootstrap draws: {args.n_boot}")
    print(f"  Ensemble: {not args.no_ensemble}")
    print(f"  Data: {monthly.index[0].date()} to {monthly.index[-1].date()}")
    print()

    # Run summary backtests for claims and unemployment
    summary_results = {}

    # Claims (if weekly data available)
    from labor.data.weekly_fetcher import load_weekly_hf, compute_weekly_transforms, load_weekly_config
    weekly_config = load_weekly_config()
    weekly = load_weekly_hf()
    if weekly is not None and not weekly.empty:
        weekly = compute_weekly_transforms(weekly, weekly_config)
        claims_cfg = target_configs.get("claims")
        if claims_cfg:
            print("Running claims backtest...")
            summary_results["claims"] = backtest_claims(weekly, claims_cfg, oos_start=args.start)

    # Unemployment
    unemp_cfg = target_configs.get("unemployment")
    if unemp_cfg:
        print("Running unemployment backtest...")
        summary_results["unemployment"] = backtest_bridge(monthly, unemp_cfg, oos_start=args.start)

    # NFP with probabilities (main output for trading backtest)
    nfp_cfg = target_configs.get("nfp")
    nfp_df = None
    if nfp_cfg:
        print("Running NFP backtest with bootstrap probabilities...")
        nfp_df = backtest_nfp(monthly, nfp_cfg, oos_start=args.start, n_boot=args.n_boot,
                              no_ensemble=args.no_ensemble, residual_scale=args.residual_scale)

    # Report
    report = format_backtest_report(summary_results, nfp_df)
    print(report)

    # Save results
    results_dir = ROOT / "results" / "backtest"
    results_dir.mkdir(parents=True, exist_ok=True)

    if nfp_df is not None and len(nfp_df) > 0:
        csv_path = results_dir / "walkforward_nfp.csv"
        nfp_df.to_csv(csv_path, index=False)
        print(f"\nSaved: {csv_path} ({len(nfp_df)} rows)")

    report_path = ROOT / "results" / "reports"
    report_path.mkdir(parents=True, exist_ok=True)
    (report_path / "backtest_walkforward.txt").write_text(report)
    print(f"Saved: {report_path / 'backtest_walkforward.txt'}")


if __name__ == "__main__":
    main()
