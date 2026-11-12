#!/usr/bin/env python3
"""
walk_forward.py — Walk-Forward Backtesting for Inflation Forecast
==================================================================
Simulates real-time forecasting by rolling forward month-by-month:
fit models on data up to month T, forecast months T+1..T+3,
compare to actuals, record errors and interval calibration.

Usage:
    cd /Users/noahc/projects/fed-inflation-forecast
    PYTHONPATH=src python3 src/backtest/walk_forward.py
    PYTHONPATH=src python3 src/backtest/walk_forward.py --start 2023-01
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from inflation.data.transforms import compute_all_residuals
from inflation.forecast.forecaster import Forecaster
from inflation.models.aggregator import Aggregator, CORE_DEFINITION
from inflation.models.model_registry import build_item_configs, build_models, fit_all, load_config
from inflation.nowcast.probability import DEFAULT_THRESHOLDS, _prob_key, brier_score


# ── Regime definitions ────────────────────────────────────────────────────────

REGIMES = {
    "pre_covid":      ("2019-01-01", "2020-02-01"),
    "covid_shock":    ("2020-03-01", "2021-06-01"),
    "high_inflation": ("2021-07-01", "2023-06-01"),
    "normalization":  ("2023-07-01", "2030-01-01"),
}


# ===========================================================================
# CORE BACKTEST LOOP
# ===========================================================================

def run_backtest(
    macro: pd.DataFrame,
    config: dict,
    start: str = "2019-01-01",
    end: str = None,
    horizon: int = 3,
    confidence: float = 0.90,
    n_boot: int = 1000,
    aggregator_class=Aggregator,
) -> pd.DataFrame:
    """
    Walk-forward backtest: for each month, fit models on data up to that
    month, forecast 1..horizon months ahead, compare to actuals.

    Returns DataFrame with one row per (train_end, forecast_horizon) pair.
    """
    # Precompute residual series once (they depend on macro data, not train_end)
    macro = compute_all_residuals(macro, config)

    start_ts = pd.Timestamp(start)
    if end is None:
        # Stop when we can't verify the forecast (need actuals)
        end_ts = macro["cpi_yoy"].dropna().index[-1] - pd.DateOffset(months=1)
    else:
        end_ts = pd.Timestamp(end)

    # Generate monthly dates for the backtest
    train_ends = pd.date_range(start_ts, end_ts, freq="MS")

    from inflation.models.training_policy import policy_identity
    from inflation.data.calendar import CALENDAR_POLICY
    training_id = policy_identity(config, {'policy':'expanding'})
    results = []
    t0 = time.time()

    for i, train_end in enumerate(train_ends):
        train_end_str = train_end.strftime("%Y-%m-%d")

        # Build fresh models and fit with this train_end
        item_models = build_models(config)
        item_models = fit_all(item_models, macro, train_end=train_end_str)

        n_fitted = sum(1 for m in item_models.values() if m.model is not None)
        n_fallback = sum(1 for m in item_models.values() if m._using_fallback)

        # Build aggregator and forecaster
        item_configs = build_item_configs(config)
        groups = config.get("groups", {})
        aggregator = aggregator_class(item_configs, groups)
        forecaster = Forecaster(item_models, aggregator)

        # Generate forecasts with intervals
        # CRITICAL: pass only data up to train_end so the forecaster
        # starts from the right date (otherwise it sees future data)
        macro_truncated = macro[macro.index <= train_end]
        fc = forecaster.forecast_with_intervals(
            macro_truncated, horizon=horizon, confidence=confidence, n_boot=n_boot
        )

        if fc.empty:
            continue

        # Record results for each horizon month
        for h_idx in range(min(horizon, len(fc))):
            fc_date = fc.index[h_idx]
            h = h_idx + 1  # 1-indexed horizon

            # Check if we have actuals for this date
            if fc_date not in macro.index:
                continue
            actual_hl = macro.loc[fc_date, "cpi_yoy"] if "cpi_yoy" in macro.columns else np.nan
            actual_cr = macro.loc[fc_date, "core_cpi_yoy"] if "core_cpi_yoy" in macro.columns else np.nan
            if pd.isna(actual_hl):
                continue

            pred_hl = fc.iloc[h_idx].get("headline_fc", np.nan)
            pred_cr = fc.iloc[h_idx].get("core_fc", np.nan)
            hl_lo = fc.iloc[h_idx].get("headline_fc_lower", np.nan)
            hl_hi = fc.iloc[h_idx].get("headline_fc_upper", np.nan)
            cr_lo = fc.iloc[h_idx].get("core_fc_lower", np.nan)
            cr_hi = fc.iloc[h_idx].get("core_fc_upper", np.nan)

            # Cleveland Fed comparison (if available)
            clev = np.nan
            if "exp_cleveland_1y" in macro.columns:
                clev_series = macro["exp_cleveland_1y"].dropna()
                if train_end in clev_series.index:
                    clev = clev_series.loc[train_end]

            # Threshold probabilities via normal approximation from CI
            # 90% CI => z=1.645, so sigma = (upper - lower) / (2 * 1.645)
            from scipy.stats import norm
            threshold_probs = {}
            brier_scores = {}
            avg_brier = np.nan
            if pd.notna(hl_lo) and pd.notna(hl_hi) and pd.notna(pred_hl):
                z = norm.ppf(1 - (1 - confidence) / 2)
                sigma = (hl_hi - hl_lo) / (2 * z)
                if sigma > 0:
                    brier_vals = []
                    for t in DEFAULT_THRESHOLDS:
                        prob = 1 - norm.cdf(t, loc=pred_hl, scale=sigma)
                        key = _prob_key(t)
                        threshold_probs[key] = prob
                        outcome = actual_hl > t
                        bs = brier_score(prob, outcome)
                        brier_scores[f"{key}_brier"] = bs
                        if not np.isnan(bs):
                            brier_vals.append(bs)
                    avg_brier = float(np.mean(brier_vals)) if brier_vals else np.nan

            row_data = {
                "training_policy": "expanding",
                "training_policy_id": training_id,
                "calendar_policy": CALENDAR_POLICY,
                "basket_version": config.get("meta", {}).get("basket_version", "legacy_17"),
                "core_definition": CORE_DEFINITION if aggregator.CORE_EXCLUDED_GROUPS == {"food", "energy"} else "legacy_energy_only",
                "train_end": train_end,
                "forecast_date": fc_date,
                "horizon": h,
                "predicted_headline": pred_hl,
                "predicted_core": pred_cr,
                "actual_headline": actual_hl,
                "actual_core": actual_cr,
                "error_headline": actual_hl - pred_hl,
                "error_core": actual_cr - pred_cr,
                "abs_error_headline": abs(actual_hl - pred_hl),
                "abs_error_core": abs(actual_cr - pred_cr),
                "headline_lower": hl_lo,
                "headline_upper": hl_hi,
                "core_lower": cr_lo,
                "core_upper": cr_hi,
                "in_interval_headline": (
                    hl_lo <= actual_hl <= hl_hi
                    if pd.notna(hl_lo) and pd.notna(hl_hi) else np.nan
                ),
                "in_interval_core": (
                    cr_lo <= actual_cr <= cr_hi
                    if pd.notna(cr_lo) and pd.notna(cr_hi) else np.nan
                ),
                "cleveland_1y": clev,
                "cleveland_error": abs(actual_hl - clev) if pd.notna(clev) else np.nan,
                "n_fitted": n_fitted,
                "n_fallback": n_fallback,
                "avg_brier": avg_brier,
            }
            row_data.update(threshold_probs)
            row_data.update(brier_scores)
            results.append(row_data)

        elapsed = time.time() - t0
        if (i + 1) % 12 == 0 or i == len(train_ends) - 1:
            print(f"  [{i+1}/{len(train_ends)}] train_end={train_end_str}  "
                  f"({elapsed:.1f}s elapsed)", flush=True)

    return pd.DataFrame(results)


# ===========================================================================
# ANALYSIS
# ===========================================================================

def analyze_backtest(results: pd.DataFrame, confidence: float = 0.90) -> dict:
    """Compute comprehensive backtest metrics from results DataFrame."""
    analysis = {}

    for h in sorted(results["horizon"].unique()):
        h_df = results[results["horizon"] == h].copy()
        key = f"{h}M"

        # Accuracy
        analysis[f"{key}_mae"] = h_df["abs_error_headline"].mean()
        analysis[f"{key}_rmse"] = np.sqrt((h_df["error_headline"] ** 2).mean())
        analysis[f"{key}_median_ae"] = h_df["abs_error_headline"].median()
        analysis[f"{key}_n"] = len(h_df)

        # Bias (positive = model undershoots)
        analysis[f"{key}_bias"] = h_df["error_headline"].mean()

        # Calibration
        valid_ci = h_df["in_interval_headline"].dropna()
        if len(valid_ci) > 0:
            analysis[f"{key}_coverage"] = valid_ci.mean()
            analysis[f"{key}_coverage_n"] = len(valid_ci)
        else:
            analysis[f"{key}_coverage"] = np.nan
            analysis[f"{key}_coverage_n"] = 0

        # Brier scores
        if "avg_brier" in h_df.columns:
            valid_brier = h_df["avg_brier"].dropna()
            if len(valid_brier) > 0:
                analysis[f"{key}_avg_brier"] = valid_brier.mean()
                analysis[f"{key}_brier_n"] = len(valid_brier)
                # Per-threshold Brier scores
                for t in DEFAULT_THRESHOLDS:
                    bcol = f"{_prob_key(t)}_brier"
                    if bcol in h_df.columns:
                        valid = h_df[bcol].dropna()
                        if len(valid) > 0:
                            analysis[f"{key}_{bcol}"] = valid.mean()

        # vs Cleveland Fed
        clev_valid = h_df.dropna(subset=["cleveland_error"])
        if len(clev_valid) > 5:
            analysis[f"{key}_clev_mae"] = clev_valid["cleveland_error"].mean()
            analysis[f"{key}_beat_rate"] = (
                clev_valid["abs_error_headline"] < clev_valid["cleveland_error"]
            ).mean()
            analysis[f"{key}_edge"] = (
                clev_valid["cleveland_error"] - clev_valid["abs_error_headline"]
            ).mean()

    # Drawdown analysis (1M horizon only)
    h1 = results[results["horizon"] == 1].sort_values("forecast_date").copy()
    if len(h1) > 0:
        threshold = 0.30  # pp
        big_misses = h1["abs_error_headline"] > threshold
        analysis["drawdown_big_miss_count"] = big_misses.sum()
        analysis["drawdown_big_miss_pct"] = big_misses.mean()

        # Max consecutive big misses
        streaks = []
        current_streak = 0
        for miss in big_misses:
            if miss:
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append(current_streak)
                current_streak = 0
        if current_streak > 0:
            streaks.append(current_streak)
        analysis["drawdown_max_consecutive"] = max(streaks) if streaks else 0

        # Max cumulative signed error over a window
        cum_err = h1["error_headline"].cumsum()
        analysis["drawdown_max_cum_error"] = cum_err.max()
        analysis["drawdown_min_cum_error"] = cum_err.min()

        # Worst 5 misses
        worst = h1.nlargest(5, "abs_error_headline")[
            ["forecast_date", "predicted_headline", "actual_headline",
             "error_headline", "abs_error_headline"]
        ]
        analysis["worst_misses"] = worst

    # Regime breakdown (1M horizon)
    regime_stats = {}
    for regime_name, (rstart, rend) in REGIMES.items():
        mask = (
            (h1["forecast_date"] >= rstart) &
            (h1["forecast_date"] <= rend)
        )
        regime_df = h1[mask]
        if len(regime_df) < 3:
            continue
        valid_ci = regime_df["in_interval_headline"].dropna()
        regime_stats[regime_name] = {
            "n": len(regime_df),
            "mae": regime_df["abs_error_headline"].mean(),
            "rmse": np.sqrt((regime_df["error_headline"] ** 2).mean()),
            "bias": regime_df["error_headline"].mean(),
            "coverage": valid_ci.mean() if len(valid_ci) > 0 else np.nan,
        }
    analysis["regime_stats"] = regime_stats

    # Rolling 6M MAE (stability check, 1M horizon)
    if len(h1) >= 6:
        rolling_mae = h1.set_index("forecast_date")["abs_error_headline"].rolling(6).mean()
        analysis["rolling_6m_mae_min"] = rolling_mae.min()
        analysis["rolling_6m_mae_max"] = rolling_mae.max()
        analysis["rolling_6m_mae_latest"] = rolling_mae.iloc[-1] if not rolling_mae.empty else np.nan

    return analysis


# ===========================================================================
# REPORT
# ===========================================================================

def format_backtest_report(
    results: pd.DataFrame,
    analysis: dict,
    confidence: float = 0.90,
) -> str:
    """Generate text backtest report."""
    sep = "=" * 70
    thin = "-" * 70
    pct_ci = int(confidence * 100)

    lines = [
        sep,
        "  WALK-FORWARD BACKTEST REPORT",
        sep,
        "",
    ]

    # Summary by horizon
    lines += [thin, "  ACCURACY BY FORECAST HORIZON", thin]
    lines.append(
        f"  {'Horizon':<10} {'N':>5}  {'MAE':>8}  {'RMSE':>8}  "
        f"{'MedAE':>8}  {'Bias':>8}  {f'{pct_ci}% Cov':>8}"
    )
    for h in sorted(results["horizon"].unique()):
        key = f"{h}M"
        n = analysis.get(f"{key}_n", 0)
        mae = analysis.get(f"{key}_mae", np.nan)
        rmse = analysis.get(f"{key}_rmse", np.nan)
        medae = analysis.get(f"{key}_median_ae", np.nan)
        bias = analysis.get(f"{key}_bias", np.nan)
        cov = analysis.get(f"{key}_coverage", np.nan)
        cov_str = f"{cov:.0%}" if pd.notna(cov) else "N/A"
        lines.append(
            f"  {key:<10} {n:>5}  {mae:>7.3f}pp  {rmse:>7.3f}pp  "
            f"{medae:>7.3f}pp  {bias:>+7.3f}pp  {cov_str:>8}"
        )
    lines.append("")

    # Calibration assessment
    lines += [thin, f"  INTERVAL CALIBRATION ({pct_ci}% CI)", thin]
    cov_1m = analysis.get("1M_coverage", np.nan)
    cov_n = analysis.get("1M_coverage_n", 0)
    if pd.notna(cov_1m):
        gap = cov_1m - confidence
        if abs(gap) < 0.05:
            verdict = "WELL CALIBRATED"
        elif gap > 0.05:
            # Coverage above target: the intervals are wider than needed.
            verdict = "UNDERCONFIDENT (intervals too wide)"
        else:
            # Coverage below target: actuals fall outside the interval too often.
            verdict = "OVERCONFIDENT (intervals too narrow)"
        lines += [
            f"  1M-ahead coverage:  {cov_1m:.1%}  (target: {confidence:.0%}, n={cov_n})",
            f"  Assessment:         {verdict}",
        ]
    lines.append("")

    # Brier scores
    avg_brier_1m = analysis.get("1M_avg_brier")
    if avg_brier_1m is not None:
        lines += [thin, "  BRIER SCORES (1M horizon, lower is better)", thin]
        lines += [
            f"  Average Brier:      {avg_brier_1m:.4f}  "
            f"(n={analysis.get('1M_brier_n', 0)})",
            "",
            f"  {'Threshold':<16} {'Brier':>8}  Interpretation",
        ]
        for t in DEFAULT_THRESHOLDS:
            bcol = f"1M_{_prob_key(t)}_brier"
            bs = analysis.get(bcol, np.nan)
            if pd.notna(bs):
                # Interpret: <0.05 excellent, <0.10 good, <0.20 fair, >0.20 poor
                if bs < 0.05:
                    interp = "excellent"
                elif bs < 0.10:
                    interp = "good"
                elif bs < 0.20:
                    interp = "fair"
                else:
                    interp = "poor"
                lines.append(f"  CPI > {t:.2f}%     {bs:>8.4f}  {interp}")
        lines.append("")

    # vs Cleveland Fed
    clev_mae = analysis.get("1M_clev_mae")
    if clev_mae is not None:
        lines += [thin, "  vs CLEVELAND FED 1Y EXPECTATIONS (1M horizon)", thin]
        lines += [
            f"  Model MAE:          {analysis['1M_mae']:.3f}pp",
            f"  Cleveland MAE:      {clev_mae:.3f}pp",
            f"  Beat rate:          {analysis.get('1M_beat_rate', 0):.0%}",
            f"  Avg edge/month:     {analysis.get('1M_edge', 0):+.3f}pp",
            "",
        ]

    # Regime breakdown
    regime_stats = analysis.get("regime_stats", {})
    if regime_stats:
        lines += [thin, "  PERFORMANCE BY REGIME (1M horizon)", thin]
        lines.append(
            f"  {'Regime':<20} {'N':>4}  {'MAE':>8}  {'RMSE':>8}  "
            f"{'Bias':>8}  {f'{pct_ci}% Cov':>8}"
        )
        for rname, stats in regime_stats.items():
            label = rname.replace("_", " ").title()
            cov_str = f"{stats['coverage']:.0%}" if pd.notna(stats["coverage"]) else "N/A"
            lines.append(
                f"  {label:<20} {stats['n']:>4}  {stats['mae']:>7.3f}pp  "
                f"{stats['rmse']:>7.3f}pp  {stats['bias']:>+7.3f}pp  {cov_str:>8}"
            )
        lines.append("")

    # Drawdown
    lines += [thin, "  DRAWDOWN ANALYSIS (1M horizon, >0.30pp miss threshold)", thin]
    lines += [
        f"  Big misses (>0.30pp): {analysis.get('drawdown_big_miss_count', 0)} "
        f"of {analysis.get('1M_n', 0)} "
        f"({analysis.get('drawdown_big_miss_pct', 0):.0%})",
        f"  Max consecutive:      {analysis.get('drawdown_max_consecutive', 0)} months",
        f"  Max cum error:        {analysis.get('drawdown_max_cum_error', 0):+.2f}pp "
        f"(upside bias peak)",
        f"  Min cum error:        {analysis.get('drawdown_min_cum_error', 0):+.2f}pp "
        f"(downside bias peak)",
    ]
    lines.append("")

    # Worst misses
    worst = analysis.get("worst_misses")
    if worst is not None and len(worst) > 0:
        lines += [thin, "  WORST 5 MISSES (1M horizon)", thin]
        lines.append(
            f"  {'Date':<12} {'Predicted':>10} {'Actual':>10} {'Error':>10}"
        )
        for _, row in worst.iterrows():
            lines.append(
                f"  {row['forecast_date'].strftime('%Y-%m'):<12} "
                f"{row['predicted_headline']:>9.2f}%  {row['actual_headline']:>9.2f}%  "
                f"{row['error_headline']:>+9.2f}pp"
            )
        lines.append("")

    # Stability
    if "rolling_6m_mae_min" in analysis:
        lines += [thin, "  STABILITY (rolling 6M MAE, 1M horizon)", thin]
        lines += [
            f"  Best 6M window:     {analysis['rolling_6m_mae_min']:.3f}pp MAE",
            f"  Worst 6M window:    {analysis['rolling_6m_mae_max']:.3f}pp MAE",
            f"  Latest 6M window:   {analysis.get('rolling_6m_mae_latest', np.nan):.3f}pp MAE",
        ]
        lines.append("")

    # Fallback tracking
    h1 = results[results["horizon"] == 1]
    if len(h1) > 0:
        avg_fallback = h1["n_fallback"].mean()
        max_fallback = h1["n_fallback"].max()
        lines += [thin, "  MODEL STABILITY", thin]
        lines += [
            f"  Avg AR(1) fallbacks: {avg_fallback:.1f} of 17 items",
            f"  Max AR(1) fallbacks: {int(max_fallback)} of 17 items",
        ]
        lines.append("")

    lines += [sep, ""]
    return "\n".join(lines)


# ===========================================================================
# MAIN
# ===========================================================================

def save_backtest_results(results, path):
    """Keep the dedicated corrected-core calibration source current on rebuilds."""
    versions = results.get("basket_version", pd.Series("legacy_17", index=results.index))
    if not versions.eq("legacy_17").all():
        raise ValueError("Research CPI baskets must not replace production calibration sources")
    if results.get('research_only', pd.Series(False, index=results.index)).fillna(False).any():
        raise ValueError('Research training results must not replace production calibration sources')
    if 'training_policy_id' in results:
        from inflation.models.training_policy import policy_identity, policy_spec
        config = load_config()
        expected = policy_identity(config, policy_spec(config, 'live'))
        if not results.training_policy_id.eq(expected).all():
            raise ValueError('Training-policy mismatch with live inflation calibration')
    results.to_csv(path, index=False)
    from inflation.nowcast.calibration_store import CORE_WALKFORWARD_CSV
    corrected = results[results["core_definition"].eq(CORE_DEFINITION)]
    if len(corrected):
        CORE_WALKFORWARD_CSV.parent.mkdir(parents=True, exist_ok=True)
        corrected.to_csv(CORE_WALKFORWARD_CSV, index=False)


def main():
    parser = argparse.ArgumentParser(description="Walk-forward backtest")
    parser.add_argument("--start", type=str, default="2019-01-01",
                        help="Backtest start date (default: 2019-01-01)")
    parser.add_argument("--end", type=str, default=None,
                        help="Backtest end date (default: latest available)")
    parser.add_argument("--horizon", type=int, default=3,
                        help="Max forecast horizon in months (default: 3)")
    parser.add_argument("--confidence", type=float, default=0.90,
                        help="Confidence level for intervals (default: 0.90)")
    parser.add_argument("--n-boot", type=int, default=1000,
                        help="Number of bootstrap draws (default: 1000)")
    args = parser.parse_args()

    print("Walk-Forward Backtest", flush=True)
    print(f"  Start: {args.start}", flush=True)
    print(f"  Horizon: {args.horizon}M", flush=True)
    print(f"  Confidence: {args.confidence:.0%}", flush=True)
    print(f"  Bootstrap draws: {args.n_boot}", flush=True)
    print()

    # Load data
    data_path = ROOT / "data" / "processed" / "inflation_monthly.csv"
    if not data_path.exists():
        print(f"ERROR: {data_path} not found. Run monthly_update.py first.")
        sys.exit(1)

    macro = pd.read_csv(data_path, index_col="date", parse_dates=True)
    config = load_config()

    # Load external data if available
    try:
        from inflation.data.external_loaders import load_all_external
        macro = load_all_external(macro)
    except Exception:
        pass

    print(f"Data range: {macro.index[0].date()} to {macro.index[-1].date()}", flush=True)
    print(f"Running backtest...", flush=True)

    t0 = time.time()
    results = run_backtest(
        macro, config,
        start=args.start,
        end=args.end,
        horizon=args.horizon,
        confidence=args.confidence,
        n_boot=args.n_boot,
    )
    elapsed = time.time() - t0

    print(f"\nBacktest complete: {len(results)} result rows in {elapsed:.1f}s\n", flush=True)

    if results.empty:
        print("No results — check date range and data availability.")
        sys.exit(1)

    # Analyze
    analysis = analyze_backtest(results, confidence=args.confidence)

    # Report
    report = format_backtest_report(results, analysis, confidence=args.confidence)
    print(report)

    # Save
    results_dir = ROOT / "results" / "backtest"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "walkforward_results.csv"
    save_backtest_results(results, csv_path)
    print(f"Saved: {csv_path}", flush=True)

    report_path = ROOT / "results" / "reports" / "backtest_walkforward.txt"
    report_path.write_text(report)
    print(f"Saved: {report_path}", flush=True)


if __name__ == "__main__":
    main()
