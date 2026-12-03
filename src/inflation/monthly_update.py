#!/usr/bin/env python3
"""
monthly_update.py — Inflation Forecast Model Refresh (v2: 17-Item)
===================================================================
Run on the 15th of each month (after CPI + jobs report releases).
Pulls latest FRED data, refits all 17 item-level models, and prints
a performance report.

Usage:
    # from the repo root
    PYTHONPATH=src python src/inflation/monthly_update.py              # full refresh + fit
    PYTHONPATH=src python src/inflation/monthly_update.py --no-refresh # use cached data
"""

import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── paths ─────────────────────────────────────────────────────────────────────
from shared.paths import ROOT
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# ── backward-compatible exports (legacy bundle interface) ────────────────────
from inflation.compat import W, W_TOTAL, LAG, TRAIN_END  # noqa: E402,F401

# ── new system imports ───────────────────────────────────────────────────────
from inflation.data.fred_fetcher import fetch_all, save_macro, _load_config
from inflation.data.external_loaders import load_all_external
from inflation.data.transforms import compute_all_residuals
from inflation.models.model_registry import load_config
from inflation.models.aggregator import Aggregator
from inflation.models.item_model import ItemModel
from inflation.forecast.forecaster import Forecaster


# ===========================================================================
# DATA FUNCTIONS (backward-compatible names)
# ===========================================================================

def refresh_fred() -> pd.DataFrame:
    """Pull all FRED data (config-driven) and return DataFrame."""
    config = load_config()
    df = fetch_all(config)
    # CSV is saved in main() after external columns are joined.
    return df


def load_macro() -> pd.DataFrame:
    """Load cached macro data from CSV."""
    return pd.read_csv(
        DATA_PROC / "inflation_monthly.csv", index_col="date", parse_dates=True
    )


def load_external(macro: pd.DataFrame) -> pd.DataFrame:
    """Load active external data (Manheim) and join to macro."""
    return load_all_external(macro)


# ===========================================================================
# MODEL FITTING (new 17-item system, with backward-compatible wrapper)
# ===========================================================================

def fit_all_models(macro: pd.DataFrame, config: dict | None = None, *,
                   purpose: str = "live", asof=None):
    """
    Fit all 17 item-level models.

    Returns: (models_dict, macro)
      - models_dict has two layers:
        1. 'items': dict[str, ItemModel]  -- the 17 item models
        2. 'aggregator': Aggregator       -- for headline/core computation
        3. Legacy keys ('shelter', 'supercore', etc.) for backward compat

    Args:
      config: optional pre-loaded config dict; when None, loads via load_config().
              Lets callers (e.g. shadow run) build a custom config without
              monkey-patching the loader.
    """
    if config is None:
        config = load_config()

    # Compute residual series (other_shelter, other_services, other_core_goods)
    macro = compute_all_residuals(macro, config)

    # Live policy is independent of the frozen evaluation cutoff. Only CPI
    # observations eligible at this refit can determine the fitting origin.
    from inflation.data.calendar import available_cpi
    from inflation.models.training_policy import policy_spec, fit_with_policy
    from inflation.models.model_registry import build_item_configs
    asof = pd.Timestamp.now(tz='America/New_York') if asof is None else asof
    targets = [m.target_col for m in build_item_configs(config).values()]
    macro = available_cpi(macro, targets+['cpi_yoy','core_cpi_yoy'], asof)
    known = macro.get('cpi_yoy', pd.Series(dtype=float)).dropna()
    if known.empty:
        raise ValueError('Cannot select a live inflation training origin without CPI actuals')
    spec = policy_spec(config, purpose)
    item_models, training = fit_with_policy(config, macro, known.index[-1], spec)
    train_end = training['requested_end']

    # Build aggregator
    item_configs = build_item_configs(config)
    groups = config.get("groups", {})
    aggregator = Aggregator(item_configs, groups)

    # Package results
    result = {
        "items": item_models,
        "aggregator": aggregator,
        "config": config,
        "train_end": train_end,
        "training": {**training, "purpose": purpose},
        "training_policy_id": training["policy_id"],
        "model_version": training["model_version"],
    }

    # === Legacy backward-compat keys (pre item-level interface) ===
    # Map new item models to old 5-component structure
    _build_legacy_compat(result, item_models, aggregator, macro)

    return result, macro


def _build_legacy_compat(result, item_models, aggregator, macro):
    """
    Build legacy-style fitted series for backward compatibility.
    Maps 17 items back to 5 groups with weighted fitted values.
    """
    groups_map = {
        "shelter": ["oer", "rent", "other_shelter"],
        "supercore": [
            "medical_services", "transport_services", "airfares",
            "mv_insurance", "education_comm", "recreation_services",
            "other_services", "used_vehicles", "new_vehicles",
            "apparel", "other_core_goods",
        ],
        "energy": ["energy"],
        "food_home": ["food_home"],
        "food_away": ["food_away"],
    }

    for legacy_name, item_keys in groups_map.items():
        # Collect fitted values from constituent items
        fitted_parts = []
        weight_sum = 0.0
        for k in item_keys:
            m = item_models.get(k)
            if m and len(m.fitted_values) > 0:
                fitted_parts.append((m.config.weight, m.fitted_values))
                weight_sum += m.config.weight

        if fitted_parts and weight_sum > 0:
            # Weighted average of fitted values
            combined = None
            for wt, fv in fitted_parts:
                scaled = fv * wt / weight_sum
                if combined is None:
                    combined = scaled
                else:
                    combined = combined.add(scaled, fill_value=0)

            result[legacy_name] = {
                "model": item_models.get(item_keys[0], {}).model if len(item_keys) == 1 else None,
                "fitted": combined,
            }
        else:
            result[legacy_name] = None


# ===========================================================================
# FORECAST GENERATION
# ===========================================================================

def generate_forecasts(macro: pd.DataFrame, models: dict, horizon: int = 12) -> pd.DataFrame:
    """
    Generate horizon-month forward forecasts using the 17-item system.

    For backward compatibility, the returned DataFrame includes:
      - headline_fc, core_fc (aggregated)
      - {item_key}_fc for each of the 17 items
      - shelter_fc, supercore_fc, energy_fc, food_home_fc, food_away_fc
        (legacy group-level columns, computed as weighted averages)
    """
    item_models = models.get("items", {})
    aggregator = models.get("aggregator")

    if not item_models or aggregator is None:
        return pd.DataFrame()

    forecaster = Forecaster(item_models, aggregator)
    fc = forecaster.forecast_with_intervals(macro, horizon=horizon)

    # Add legacy group columns if not present
    _add_legacy_fc_columns(fc, models)

    return fc


def _add_legacy_fc_columns(fc: pd.DataFrame, models: dict):
    """Add old-style group columns (shelter_fc, supercore_fc, etc.) to forecast."""
    groups_map = {
        "shelter_fc": ["oer", "rent", "other_shelter"],
        "supercore_fc": [
            "medical_services", "transport_services", "airfares",
            "mv_insurance", "education_comm", "recreation_services",
            "other_services", "used_vehicles", "new_vehicles",
            "apparel", "other_core_goods",
        ],
        "energy_fc": ["energy"],
        "food_home_fc": ["food_home"],
        "food_away_fc": ["food_away"],
    }

    item_models = models.get("items", {})

    for col_name, item_keys in groups_map.items():
        if col_name in fc.columns:
            continue

        weight_sum = sum(
            item_models[k].config.weight
            for k in item_keys
            if k in item_models
        )
        if weight_sum == 0:
            fc[col_name] = np.nan
            continue

        series = None
        for k in item_keys:
            fc_col = f"{k}_fc"
            if fc_col in fc.columns and k in item_models:
                scaled = fc[fc_col] * item_models[k].config.weight / weight_sum
                if series is None:
                    series = scaled
                else:
                    series = series + scaled

        fc[col_name] = series if series is not None else np.nan


# ===========================================================================
# PERFORMANCE EVALUATION
# ===========================================================================

def compute_oos_accuracy(macro: pd.DataFrame, models: dict) -> dict:
    """Compute OOS accuracy for the 17-item system vs a matched benchmark.

    The benchmark is a one-month-ahead persistence forecast (last published CPI
    YoY), which shares the fitted curve's horizon. The Cleveland Fed 1Y series is
    a twelve-month-ahead expectation and is no longer compared here: that
    comparison was horizon-mismatched (item #28).
    """
    item_models = models.get("items", {})
    aggregator = models.get("aggregator")
    train_end = models.get("train_end", TRAIN_END)

    if not item_models or aggregator is None:
        return {}

    # Build fitted headline series by aggregating item fitted values
    hist = macro[["cpi_yoy", "core_cpi_yoy"]].copy()

    # For each month, compute weighted headline from item fitted values
    all_dates = hist.index
    headline_fit = pd.Series(np.nan, index=all_dates, name="headline_fit")

    # Get intersection of all fitted value indices
    for dt in all_dates:
        item_fcs = {}
        for key, model in item_models.items():
            if len(model.fitted_values) > 0 and dt in model.fitted_values.index:
                item_fcs[key] = float(model.fitted_values.loc[dt])
        if item_fcs:
            headline_fit.loc[dt] = aggregator.headline(item_fcs)

    hist["headline_fit"] = headline_fit
    oos = hist[hist.index > train_end].dropna(subset=["cpi_yoy", "headline_fit"])

    if len(oos) < 3:
        return {}

    model_err = (oos["cpi_yoy"] - oos["headline_fit"]).abs()
    baseline_err = (oos["cpi_yoy"] - hist["cpi_yoy"].shift(1)[oos.index]).abs().dropna()
    common_idx = model_err.index.intersection(baseline_err.index)

    return {
        "model_mae": model_err.mean(),
        "model_rmse": np.sqrt((model_err ** 2).mean()),
        "baseline_name": "one-month persistence (last published CPI YoY)",
        "baseline_mae": baseline_err[common_idx].mean() if len(common_idx) else None,
        "beat_rate": (
            (model_err[common_idx] < baseline_err[common_idx]).mean()
            if len(common_idx) else None
        ),
        "net_edge": (
            (baseline_err[common_idx] - model_err[common_idx]).mean()
            if len(common_idx) else None
        ),
        "n_months": len(oos),
        "last_actual": oos["cpi_yoy"].iloc[-1],
        "last_actual_date": oos.index[-1],
        "last_fitted": oos["headline_fit"].iloc[-1],
        "last_miss": oos["cpi_yoy"].iloc[-1] - oos["headline_fit"].iloc[-1],
    }


# ===========================================================================
# REPORT
# ===========================================================================

def print_report(macro: pd.DataFrame, fc: pd.DataFrame, accuracy: dict,
                 models: dict = None) -> str:
    """Print and return the full performance report string."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    cpi_now = macro["cpi_yoy"].dropna()
    clev_now = macro["exp_cleveland_1y"].dropna()
    mich_now = macro["exp_michigan"].dropna()
    be5_now = macro["breakeven_5y"].dropna()
    be10_now = macro["breakeven_10y"].dropna()
    ahe_now = macro["wages_ahe_yoy"].dropna()

    m12 = fc["headline_fc"].iloc[min(11, len(fc) - 1)]
    m6 = fc["headline_fc"].iloc[min(5, len(fc) - 1)]
    m3 = fc["headline_fc"].iloc[min(2, len(fc) - 1)]
    c12 = fc["core_fc"].iloc[min(11, len(fc) - 1)]

    # Prediction intervals (if available)
    def _get_ci(row_idx, prefix):
        r = fc.iloc[min(row_idx, len(fc) - 1)]
        lo = r.get(f"{prefix}_lower", np.nan)
        hi = r.get(f"{prefix}_upper", np.nan)
        if pd.notna(lo) and pd.notna(hi):
            return f"[{lo:.2f}% — {hi:.2f}%]"
        return ""

    m3_ci = _get_ci(2, "headline_fc")
    m6_ci = _get_ci(5, "headline_fc")
    m12_ci = _get_ci(11, "headline_fc")

    gap_clev = m12 - clev_now.iloc[-1]
    gap_be5 = m12 - be5_now.iloc[-1]

    THRESHOLD = 0.30
    if gap_clev > THRESHOLD:
        signal = "HAWKISH vs CONSENSUS"
        direction = "TIPS over nominals | Short duration"
    elif gap_clev < -THRESHOLD:
        signal = "DOVISH vs CONSENSUS"
        direction = "Long duration | Nominals over TIPS"
    else:
        signal = "NEUTRAL / INLINE"
        direction = "No strong directional edge"

    sep = "=" * 64
    thin = "-" * 64

    lines = [
        sep,
        f"  INFLATION FORECAST UPDATE (17-ITEM)  —  {now}",
        sep,
        "",
        "  DATA FRESHNESS",
        f"  CPI data through:     {cpi_now.index[-1].date()}",
        f"  AHE data through:     {ahe_now.index[-1].date()}",
    ]
    lines += [
        f"  Latest actual CPI:    {cpi_now.iloc[-1]:.2f}% YoY",
        "",
        "  MARKET PRICING",
        f"  Cleveland Fed 1Y:     {clev_now.iloc[-1]:.2f}%  ({clev_now.index[-1].date()})",
        f"  U Michigan 1Y:        {mich_now.iloc[-1]:.2f}%",
        f"  TIPS 5Y breakeven:    {be5_now.iloc[-1]:.2f}%",
        f"  TIPS 10Y breakeven:   {be10_now.iloc[-1]:.2f}%",
        "",
        "  BOTTOM-UP MODEL FORECASTS (17 items, 90% CI)",
        f"  3M  ahead:  {m3:.2f}%  headline  {m3_ci}",
        f"  6M  ahead:  {m6:.2f}%  headline  {m6_ci}",
        f"  12M ahead:  {m12:.2f}%  headline  {m12_ci}   |   {c12:.2f}%  core",
        "",
        "  DIVERGENCE vs MARKET",
        f"  vs Cleveland:         {gap_clev:+.2f}pp",
        f"  vs 5Y TIPS BE:        {gap_be5:+.2f}pp",
        "",
        f"  SIGNAL:  {signal}",
        f"  TRADE:   {direction}",
        "",
    ]

    # --- 12-Month component forecast by group ---
    lines += [thin, "  12-MONTH COMPONENT FORECAST (by group)", thin]

    # Legacy 5-group view
    last_row = fc.iloc[min(11, len(fc) - 1)]
    legacy_groups = [
        ("shelter_fc", "Shelter", W["shelter"]),
        ("supercore_fc", "Supercore", W["supercore"]),
        ("energy_fc", "Energy", W["energy"]),
        ("food_home_fc", "Food (home)", W["food_home"]),
        ("food_away_fc", "Food (away)", W["food_away"]),
    ]
    lines.append(
        f'  {"Component":<15} {"Forecast":>9}   {"Contribution":>12}   {"% of total":>10}'
    )
    for col, label, wt in legacy_groups:
        val = last_row.get(col, np.nan)
        if np.isnan(val):
            continue
        contrib = val * wt / W_TOTAL
        pct = contrib / m12 * 100 if m12 != 0 else 0
        lines.append(
            f"  {label:<15} {val:>8.2f}%   {contrib:>+11.2f}pp   {pct:>9.0f}%"
        )
    lines += [
        f'  {"HEADLINE":<15} {m12:>8.2f}%',
        f'  {"CORE":<15} {c12:>8.2f}%',
        "",
    ]

    # --- Detailed 17-item breakdown ---
    if models and "items" in models:
        lines += [thin, "  17-ITEM DETAIL (12M forecast)", thin]
        lines.append(
            f'  {"Item":<28} {"Forecast":>9}  {"Weight":>7}  {"Contrib":>8}  {"Group"}'
        )

        item_models = models["items"]
        total_wt = sum(m.config.weight for m in item_models.values())

        # Group items by group name for display
        from collections import OrderedDict
        grouped = OrderedDict()
        for key, model in item_models.items():
            g = model.config.group
            if g not in grouped:
                grouped[g] = []
            grouped[g].append((key, model))

        for group_name, items in grouped.items():
            for key, model in items:
                fc_col = f"{key}_fc"
                val = last_row.get(fc_col, np.nan)
                wt = model.config.weight
                contrib = val * wt / total_wt if not np.isnan(val) and total_wt > 0 else np.nan
                val_s = f"{val:>8.2f}%" if not np.isnan(val) else "     N/A"
                contrib_s = f"{contrib:>+7.2f}pp" if not np.isnan(contrib) else "     N/A"
                lines.append(
                    f"  {model.config.label:<28} {val_s}  {wt:>6.1%}  {contrib_s}  {group_name}"
                )

        lines.append("")

    # --- Performance ---
    training = (models or {}).get('training', {})
    cutoff = (models or {}).get('train_end', TRAIN_END)
    fit_policy = training.get('policy', {}).get('policy', 'legacy frozen')
    lines += [thin, "  FIXED-FIT HISTORICAL DIAGNOSTIC", thin,
              f"  Fit policy: {fit_policy}; fitting cutoff: {cutoff}",
              "  Conditional historical fit; paired forecast validation is reported separately."]

    if accuracy:
        lines += [
            f"  Headline MAE:         {accuracy['model_mae']:.3f}pp    "
            f"(n={accuracy['n_months']} months)",
            f"  Headline RMSE:        {accuracy['model_rmse']:.3f}pp",
        ]
        if accuracy.get("baseline_mae") is not None:
            lines += [
                f"  1M persistence MAE:   {accuracy['baseline_mae']:.3f}pp"
                f"    ({accuracy['baseline_name']})",
                f"  Beat rate vs 1M pers: {accuracy['beat_rate'] * 100:.0f}% of months",
                f"  Net edge per month:   {accuracy['net_edge']:+.3f}pp",
            ]
        if accuracy.get("last_actual") is not None:
            miss = accuracy["last_miss"]
            flag = "  (MISS)" if abs(miss) > 0.3 else ""
            lines += [
                "",
                f"  Last period actual:   {accuracy['last_actual']:.2f}%  "
                f"({accuracy['last_actual_date'].strftime('%Y-%m')})",
                f"  Model fitted value:   {accuracy['last_fitted']:.2f}%",
                f"  Residual:             {miss:+.2f}pp{flag}",
            ]
    else:
        lines.append("  Not enough data for OOS evaluation yet.")

    lines += ["", sep, ""]
    report = "\n".join(lines)
    return report


# ===========================================================================
# MAIN
# ===========================================================================

def _bridge_daily_to_monthly(macro: pd.DataFrame) -> pd.DataFrame:
    """
    Bridge daily/weekly series (like ICSA) into the monthly macro DataFrame
    by computing monthly averages from the daily parquet store.
    This ensures models can train on series that originate from daily data.
    """
    parquet_path = DATA_PROC / "inflation_daily_hf.parquet"
    if not parquet_path.exists():
        return macro

    daily = pd.read_parquet(parquet_path)
    if daily.empty:
        return macro

    # Bridge ICSA: monthly average of weekly claims levels
    for series in ["icsa", "ccsa"]:
        if series in daily.columns and series not in macro.columns:
            monthly_avg = daily[series].resample("MS").mean()
            if len(monthly_avg.dropna()) > 0:
                macro[series] = monthly_avg
                # Compute YoY
                yoy_col = f"{series}_yoy"
                if yoy_col not in macro.columns:
                    macro[yoy_col] = macro[series].pct_change(12) * 100

    return macro


def main(refresh: bool = True, macro_df=None):
    print("Loading data...", flush=True)
    if macro_df is not None:
        # Pre-fetched frame from the shared FRED batch (runner/refit.py)
        macro = macro_df
    elif refresh:
        print("  Pulling latest FRED data (config-driven)...", flush=True)
        macro = refresh_fred()
    else:
        macro = load_macro()

    macro = load_external(macro)
    macro = _bridge_daily_to_monthly(macro)

    from inflation.data.fred_fetcher import save_macro
    save_macro(macro)
    print(f"  Saved inflation_monthly.csv with {macro.shape[1]} columns", flush=True)

    print("Fitting 17-item models...", flush=True)
    models, macro = fit_all_models(macro)

    n_fitted = sum(
        1 for m in models.get("items", {}).values()
        if m.model is not None
    )
    n_total = len(models.get("items", {}))
    print(f"  {n_fitted}/{n_total} items fitted successfully", flush=True)

    print("Generating forecasts...", flush=True)
    fc = generate_forecasts(macro, models, horizon=18)

    # --- Calibrated intervals (Phase 1) ---
    # Refresh the OOS-error calibrators (walk-forward + recap errors) and
    # overwrite the nowcast-horizon (1..3) interval columns with calibrated
    # split-conformal intervals. Bootstrap intervals remain for h > 3.
    print("Building OOS-error calibrators...", flush=True)
    from inflation.nowcast.calibration_store import (
        apply_calibrated_intervals,
        build_calibrators,
        save_error_store,
    )
    try:
        calibrators = build_calibrators()
        fc = apply_calibrated_intervals(fc, calibrators)
        models["calibrators"] = calibrators
        save_error_store(calibrators)
        n_err = calibrators["headline"].store.n()
        print(f"  calibrators built (n={n_err} OOS errors); "
              f"error store saved to data/processed/oos_errors.csv", flush=True)
    except Exception as e:
        print(f"  WARN: calibrator build failed ({e}) — keeping bootstrap intervals", flush=True)

    print("Computing performance...", flush=True)
    accuracy = compute_oos_accuracy(macro, models)

    report = print_report(macro, fc, accuracy, models)
    print(report)

    # Save report
    stamp = datetime.now().strftime("%Y-%m")
    report_path = REPORTS / f"{stamp}_update.txt"
    report_path.write_text(report)

    # Save updated forecast CSV
    fc.to_csv(DATA_PROC / "latest_forecast.csv")

    # Save fitted models for daily nowcast usage
    from inflation.nowcast.model_io import save_fitted_models
    save_fitted_models(models, DATA_PROC / "inflation_models.pkl")
    from shared.calibration_history import record_refit_version
    record_refit_version('inflation', DATA_PROC / 'inflation_models.pkl', kind='monthly')

    print(f"Saved: {report_path}", flush=True)
    print(f"Saved: {DATA_PROC / 'latest_forecast.csv'}", flush=True)
    print(f"Saved: {DATA_PROC / 'inflation_models.pkl'}", flush=True)


if __name__ == "__main__":
    import argparse as _ap
    _parser = _ap.ArgumentParser(description="Monthly inflation forecast update")
    _parser.add_argument("--no-refresh", action="store_true", help="Use cached data")
    _parser.add_argument("--backtest", action="store_true",
                         help="Run walk-forward backtest after update")
    _parser.add_argument("--backtest-start", type=str, default="2019-01-01",
                         help="Backtest start date (default: 2019-01-01)")
    _args = _parser.parse_args()

    main(refresh=not _args.no_refresh)

    if _args.backtest:
        print("\n" + "=" * 64)
        print("  Running walk-forward backtest...")
        print("=" * 64 + "\n")
        from inflation.backtest.walk_forward import run_backtest, analyze_backtest, format_backtest_report, save_backtest_results
        macro_bt = load_macro()
        macro_bt = load_external(macro_bt)
        config_bt = load_config()
        results = run_backtest(macro_bt, config_bt, start=_args.backtest_start)
        analysis = analyze_backtest(results)
        bt_report = format_backtest_report(results, analysis)
        print(bt_report)
        bt_dir = ROOT / "results" / "backtest"
        bt_dir.mkdir(parents=True, exist_ok=True)
        save_backtest_results(results, bt_dir / "walkforward_results.csv")
        (REPORTS / "backtest_walkforward.txt").write_text(bt_report)
