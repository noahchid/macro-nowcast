#!/usr/bin/env python3
"""
lag_optimizer.py — AIC/BIC Lag Grid Search for Item-Level Predictors
=====================================================================
For each CPI item that has exogenous predictors, tests every lag from
0 to max_lag months and reports AIC/BIC optimal lags vs current config.

Does NOT modify config — produces a diagnostic report only.

Usage:
    cd /Users/noahc/projects/fed-inflation-forecast
    PYTHONPATH=src python3 src/backtest/lag_optimizer.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from inflation.data.transforms import compute_all_residuals
from inflation.models.model_registry import load_config, build_item_configs


def grid_search_lags(
    macro: pd.DataFrame,
    config: dict,
    max_lag: int = 12,
    train_end: str = None,
) -> pd.DataFrame:
    """
    For each item-predictor pair, fit OLS at every lag from 0..max_lag,
    keeping AR terms and other predictors at their configured lags.
    Records AIC, BIC, R², coefficient, and t-stat for each lag.

    Returns DataFrame with one row per (item, predictor, lag) combination.
    """
    if train_end is None:
        train_end = config.get("meta", {}).get("train_end", "2022-12-01")

    items = config.get("items", {})
    item_configs = build_item_configs(config)
    results = []

    for key, item_spec in items.items():
        model_spec = item_spec.get("model", {})
        predictors = model_spec.get("predictors", [])
        target_col = item_spec.get("target_col", "")

        if target_col not in macro.columns:
            continue

        # Find exogenous predictors (not AR terms)
        exog_preds = [p for p in predictors if not p["name"].startswith("_")]
        ar_preds = [p for p in predictors if p["name"].startswith("_")]

        if not exog_preds:
            continue

        # Test each exogenous predictor independently
        for pred in exog_preds:
            pred_name = pred["name"]
            current_lag = pred["lag"]

            # Check if predictor exists in macro
            if pred_name not in macro.columns:
                continue

            for test_lag in range(0, max_lag + 1):
                # Build feature matrix: target + AR terms (fixed) + this predictor at test_lag
                df = macro[[target_col]].copy()

                feature_cols = []

                # AR terms at their configured lags
                for ar in ar_preds:
                    ar_name = ar["name"]
                    ar_lag = ar["lag"]
                    col = f"{key}_{ar_name[1:]}"
                    df[col] = macro[target_col].shift(ar_lag)
                    feature_cols.append(col)

                # Other exogenous predictors at their configured lags (hold fixed)
                for other in exog_preds:
                    if other["name"] == pred_name:
                        continue
                    other_col = f"{other['name']}_lag{other['lag']}"
                    if other["name"] in macro.columns:
                        df[other_col] = macro[other["name"]].shift(other["lag"])
                        feature_cols.append(other_col)

                # This predictor at the test lag
                test_col = f"{pred_name}_lag{test_lag}"
                df[test_col] = macro[pred_name].shift(test_lag)
                feature_cols.append(test_col)

                # Drop NaN, restrict to training window
                df = df.dropna()
                tr = df[df.index <= train_end]

                if len(tr) < 24:
                    continue

                y = tr[target_col]
                X = sm.add_constant(tr[feature_cols])

                try:
                    ols = sm.OLS(y, X).fit()

                    # Extract coefficient and t-stat for the test predictor
                    coef = ols.params.get(test_col, np.nan)
                    tstat = ols.tvalues.get(test_col, np.nan)
                    pval = ols.pvalues.get(test_col, np.nan)

                    results.append({
                        "item": key,
                        "item_label": item_spec.get("label", key),
                        "predictor": pred_name,
                        "lag": test_lag,
                        "current_lag": current_lag,
                        "is_current": test_lag == current_lag,
                        "aic": ols.aic,
                        "bic": ols.bic,
                        "r2": ols.rsquared,
                        "r2_adj": ols.rsquared_adj,
                        "coef": coef,
                        "tstat": tstat,
                        "pval": pval,
                        "n_obs": len(tr),
                    })
                except Exception:
                    continue

    return pd.DataFrame(results)


def analyze_lag_results(results: pd.DataFrame) -> pd.DataFrame:
    """
    For each item-predictor pair, find AIC-optimal and BIC-optimal lags
    and compare to current configuration.
    """
    summary = []

    for (item, pred), group in results.groupby(["item", "predictor"]):
        current_lag = group["current_lag"].iloc[0]
        item_label = group["item_label"].iloc[0]

        aic_best_idx = group["aic"].idxmin()
        bic_best_idx = group["bic"].idxmin()

        aic_best = group.loc[aic_best_idx]
        bic_best = group.loc[bic_best_idx]
        current = group[group["lag"] == current_lag]

        if current.empty:
            continue
        current = current.iloc[0]

        # AIC improvement vs current
        aic_delta = current["aic"] - aic_best["aic"]
        bic_delta = current["bic"] - bic_best["bic"]

        # Is there a meaningful difference?
        # Rule of thumb: delta > 2 is "substantial", > 6 is "strong"
        if aic_delta < 2 and bic_delta < 2:
            verdict = "CURRENT LAG OK"
        elif aic_best["lag"] == bic_best["lag"] and aic_delta > 2:
            verdict = f"CHANGE TO LAG {int(aic_best['lag'])}"
        elif aic_delta > 6:
            verdict = f"STRONG: AIC prefers lag {int(aic_best['lag'])}"
        else:
            verdict = "MARGINAL"

        summary.append({
            "item": item,
            "item_label": item_label,
            "predictor": pred,
            "current_lag": int(current_lag),
            "aic_best_lag": int(aic_best["lag"]),
            "bic_best_lag": int(bic_best["lag"]),
            "aic_delta": aic_delta,
            "bic_delta": bic_delta,
            "current_r2": current["r2"],
            "best_r2": aic_best["r2"],
            "current_tstat": current["tstat"],
            "best_tstat": aic_best["tstat"],
            "verdict": verdict,
        })

    return pd.DataFrame(summary)


def format_lag_report(results: pd.DataFrame, summary: pd.DataFrame) -> str:
    """Generate text report of lag optimization results."""
    sep = "=" * 78
    thin = "-" * 78

    lines = [
        sep,
        "  LAG OPTIMIZATION REPORT (AIC/BIC Grid Search)",
        sep,
        "",
        "  Interpretation:",
        "    AIC/BIC delta > 2:  Substantial evidence for a different lag",
        "    AIC/BIC delta > 6:  Strong evidence",
        "    AIC/BIC delta < 2:  Current lag is fine",
        "    When AIC and BIC agree on a different lag: strong case to change",
        "",
    ]

    # Summary table
    lines += [thin, "  SUMMARY BY ITEM-PREDICTOR PAIR", thin]
    lines.append(
        f"  {'Item':<24} {'Predictor':<22} {'Curr':>4} "
        f"{'AIC*':>4} {'BIC*':>4} {'ΔAIC':>6} {'ΔBIC':>6}  Verdict"
    )

    for _, row in summary.iterrows():
        lines.append(
            f"  {row['item_label']:<24} {row['predictor']:<22} "
            f"{row['current_lag']:>4} {row['aic_best_lag']:>4} "
            f"{row['bic_best_lag']:>4} {row['aic_delta']:>+5.1f} "
            f"{row['bic_delta']:>+5.1f}  {row['verdict']}"
        )

    lines.append("")

    # Detail for items where change is recommended
    changes = summary[~summary["verdict"].str.startswith("CURRENT")]
    if len(changes) > 0:
        lines += [thin, "  DETAILED ANALYSIS (items where change may help)", thin]

        for _, row in changes.iterrows():
            item = row["item"]
            pred = row["predictor"]
            sub = results[(results["item"] == item) & (results["predictor"] == pred)]
            sub = sub.sort_values("lag")

            lines.append(f"\n  {row['item_label']} — {pred}")
            lines.append(f"  Current lag: {row['current_lag']}  |  "
                         f"AIC-best: {row['aic_best_lag']}  |  "
                         f"BIC-best: {row['bic_best_lag']}")
            lines.append(
                f"  {'Lag':>5} {'AIC':>10} {'BIC':>10} {'R²':>8} "
                f"{'t-stat':>8} {'p-val':>8}  Note"
            )

            for _, r in sub.iterrows():
                note = ""
                if r["lag"] == row["current_lag"]:
                    note = "← current"
                if r["lag"] == row["aic_best_lag"]:
                    note += " ← AIC best"
                if r["lag"] == row["bic_best_lag"]:
                    note += " ← BIC best"
                sig = "***" if r["pval"] < 0.01 else "**" if r["pval"] < 0.05 else "*" if r["pval"] < 0.10 else ""
                lines.append(
                    f"  {int(r['lag']):>5} {r['aic']:>10.1f} {r['bic']:>10.1f} "
                    f"{r['r2']:>7.4f} {r['tstat']:>+7.2f}{sig:<3} "
                    f"{r['pval']:>7.4f}  {note}"
                )

    lines.append("")

    # Items where current lag is fine
    ok = summary[summary["verdict"].str.startswith("CURRENT")]
    if len(ok) > 0:
        lines += [thin, "  VALIDATED (current lag is optimal or near-optimal)", thin]
        for _, row in ok.iterrows():
            lines.append(
                f"  ✓ {row['item_label']:<24} {row['predictor']:<22} "
                f"lag={row['current_lag']} (ΔAIC={row['aic_delta']:+.1f})"
            )

    lines += ["", sep, ""]
    return "\n".join(lines)


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("Lag Optimization — AIC/BIC Grid Search", flush=True)

    data_path = ROOT / "data" / "processed" / "inflation_monthly.csv"
    if not data_path.exists():
        print(f"ERROR: {data_path} not found.")
        sys.exit(1)

    macro = pd.read_csv(data_path, index_col="date", parse_dates=True)
    config = load_config()

    # Load external data
    try:
        from inflation.data.external_loaders import load_all_external
        macro = load_all_external(macro)
    except Exception:
        pass

    # Compute residual series
    macro = compute_all_residuals(macro, config)

    # Bridge daily ICSA to monthly if available
    try:
        parquet_path = ROOT / "data" / "processed" / "inflation_daily_hf.parquet"
        if parquet_path.exists():
            daily = pd.read_parquet(parquet_path)
            for series in ["icsa", "ccsa"]:
                if series in daily.columns and series not in macro.columns:
                    monthly_avg = daily[series].resample("MS").mean()
                    macro[series] = monthly_avg
                    yoy_col = f"{series}_yoy"
                    if yoy_col not in macro.columns:
                        macro[yoy_col] = macro[series].pct_change(12) * 100
    except Exception:
        pass

    train_end = config.get("meta", {}).get("train_end", "2022-12-01")
    print(f"Training window: up to {train_end}", flush=True)
    print(f"Testing lags 0-12 for all exogenous predictors...\n", flush=True)

    results = grid_search_lags(macro, config, max_lag=12, train_end=train_end)

    if results.empty:
        print("No results — check data availability.")
        sys.exit(1)

    summary = analyze_lag_results(results)
    report = format_lag_report(results, summary)
    print(report)

    # Save
    results_dir = ROOT / "results" / "backtest"
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "lag_optimization_detail.csv", index=False)
    summary.to_csv(results_dir / "lag_optimization_summary.csv", index=False)

    report_path = ROOT / "results" / "reports" / "lag_optimization.txt"
    report_path.write_text(report)

    print(f"Saved: {results_dir / 'lag_optimization_detail.csv'}", flush=True)
    print(f"Saved: {results_dir / 'lag_optimization_summary.csv'}", flush=True)
    print(f"Saved: {report_path}", flush=True)


if __name__ == "__main__":
    main()
