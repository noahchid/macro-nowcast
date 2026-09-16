from __future__ import annotations

"""
walk_forward.py — Walk-Forward Quarterly Backtest
===================================================
Simulates real-time GDP nowcasting by rolling quarter-by-quarter.
Evaluates bridge, factor, and ensemble models against advance GDP estimates.
Computes threshold probabilities via bootstrap for trading backtest integration.

Usage:
    cd /Users/noahc/projects/gdp
    PYTHONPATH=src python3 src/backtest/walk_forward.py
    PYTHONPATH=src python3 src/backtest/walk_forward.py --start 2015-01-01
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.models.factor_model import FactorModel
from gdp.models.kalman_dfm import KalmanDFM
from gdp.models.ensemble import EnsembleCombiner
from gdp.models.aggregator import GDPAggregator

from shared.paths import ROOT

GDP_THRESHOLDS = [0.0, 1.0, 2.0, 3.0]


def run_backtest(
    quarterly_merged: pd.DataFrame,
    monthly_indicators: pd.DataFrame,
    component_configs: dict[str, ComponentConfig],
    groups: dict[str, list[str]],
    oos_start: str = "2015-01-01",
    n_factors: int = 3,
    n_boot: int = 1000,
    exclude_quarters: list[str] = None,
    kalman_config: dict = None,
) -> pd.DataFrame:
    """
    Walk-forward backtest: for each quarter from oos_start onward,
    fit models on data up to that quarter, forecast, and compare to actual.
    Computes threshold probabilities via bootstrap sampling.

    Returns DataFrame with columns:
        date, actual, bridge_fc, factor_fc, ensemble_fc,
        bridge_error, factor_error, ensemble_error,
        prob_gt_0.0, prob_gt_1.0, prob_gt_2.0, prob_gt_3.0
    """
    from gdp.data.source_contracts import canonicalize_columns
    monthly_indicators = canonicalize_columns(monthly_indicators)
    quarterly_merged = canonicalize_columns(quarterly_merged)
    oos_dates = quarterly_merged.index[quarterly_merged.index >= oos_start]
    gdp_col = "gdp_growth" if "gdp_growth" in quarterly_merged.columns else quarterly_merged.columns[-1]
    exclude_ts = [pd.Timestamp(q) for q in (exclude_quarters or [])]
    kalman_cfg = kalman_config or {}

    results = []
    bridge_errors = []
    factor_errors = []
    kalman_errors = []
    t0 = time.time()

    for i, eval_date in enumerate(oos_dates):
        # Training data: everything before eval_date
        train_end_idx = quarterly_merged.index.get_loc(eval_date) - 1
        if train_end_idx < 8:
            continue
        train_end = quarterly_merged.index[train_end_idx]

        actual = quarterly_merged.loc[eval_date, gdp_col]

        # --- Fit bridge models ---
        bridge_models = {}
        for key, cfg in component_configs.items():
            model = BridgeModel(cfg, exclude_quarters=exclude_quarters)
            if model.fit(quarterly_merged, train_end=str(train_end)):
                bridge_models[key] = model

        agg = GDPAggregator(component_configs, groups)
        comp_fcs = {k: m.forecast_one(quarterly_merged.loc[:train_end], eval_date)
                    for k, m in bridge_models.items()}
        bridge_fc = agg.headline(comp_fcs)

        # --- Fit factor model ---
        quarterly_ind = monthly_indicators.resample("QS").mean()
        fm = FactorModel(n_factors=n_factors, exclude_quarters=exclude_quarters)
        fm.fit(
            quarterly_ind.loc[:train_end],
            quarterly_merged.loc[:train_end, gdp_col],
        )
        factor_fc = fm.predict(quarterly_ind.loc[eval_date:eval_date])

        # --- Fit Kalman DFM ---
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            kfm = KalmanDFM(
                n_factors=kalman_cfg.get("n_factors", 2),
                factor_orders=kalman_cfg.get("factor_orders", 2),
                indicator_cols=kalman_cfg.get("indicators"),
                exclude_quarters=exclude_quarters,
            )
            # Train on monthly data up to the end of the training quarter
            train_monthly = monthly_indicators.loc[:train_end + pd.offsets.QuarterEnd()]
            train_gdp = quarterly_merged.loc[:train_end, gdp_col]
            kalman_ok = kfm.fit(train_monthly, train_gdp)

        if kalman_ok:
            # Predict: extend the filter with monthly data up to eval_date
            # (GDP is NaN for the forecast quarter — only indicators observed)
            kalman_fc = kfm.predict(monthly_indicators.loc[:eval_date], target_quarter=eval_date)
        else:
            kalman_fc = np.nan

        # --- Ensemble via expanding-window inverse-MSE^2 (3-model) ---
        ec = EnsembleCombiner()
        if bridge_errors and factor_errors and kalman_errors:
            b_mse = np.mean(bridge_errors)
            f_mse = np.mean(factor_errors)
            k_mse = np.mean(kalman_errors)
            ec.set_weights_three(b_mse, f_mse, k_mse)
        elif bridge_errors and factor_errors:
            b_mse = np.mean(bridge_errors)
            f_mse = np.mean(factor_errors)
            ec.set_weights(b_mse, f_mse)
        # else: defaults (0.5/0.5)

        w_b = ec.bridge_weight
        w_f = ec.factor_weight
        w_k = getattr(ec, "kalman_weight", 0.0)

        if hasattr(ec, "kalman_weight") and not np.isnan(kalman_fc):
            ensemble_fc = ec.combine_three(bridge_fc, factor_fc, kalman_fc)
        elif np.isnan(bridge_fc) and np.isnan(factor_fc):
            ensemble_fc = np.nan
        elif np.isnan(bridge_fc):
            ensemble_fc = factor_fc
        elif np.isnan(factor_fc):
            ensemble_fc = bridge_fc
        else:
            ensemble_fc = ec.combine(bridge_fc, factor_fc)

        # --- Bootstrap threshold probabilities + CI from ensemble ---
        rng = np.random.default_rng(int(eval_date.timestamp()))
        threshold_probs, ci_bounds = _compute_threshold_probs(
            bridge_models, agg, comp_fcs, fm, factor_fc,
            w_b, w_f, n_boot, rng,
            kalman_model=kfm if kalman_ok else None,
            kalman_fc=kalman_fc,
            w_kalman=w_k,
            include_kalman=hasattr(ec, "kalman_weight"),
            kalman_monthly_panel=monthly_indicators.loc[:eval_date],
            target_quarter=eval_date,
        )

        b_err = actual - bridge_fc if not np.isnan(bridge_fc) and not np.isnan(actual) else np.nan
        f_err = actual - factor_fc if not np.isnan(factor_fc) and not np.isnan(actual) else np.nan
        e_err = actual - ensemble_fc if not np.isnan(ensemble_fc) and not np.isnan(actual) else np.nan
        k_err = actual - kalman_fc if not np.isnan(kalman_fc) and not np.isnan(actual) else np.nan

        # Kalman analytical CI
        if kalman_ok:
            _, k_ci_lo, k_ci_hi = kfm.nowcast_with_ci(
                alpha=0.10, monthly_panel=monthly_indicators.loc[:eval_date]
            )
        else:
            k_ci_lo, k_ci_hi = np.nan, np.nan

        row = {
            "date": eval_date,
            "actual": actual,
            "bridge_fc": bridge_fc,
            "factor_fc": factor_fc,
            "kalman_fc": kalman_fc,
            "ensemble_fc": ensemble_fc,
            "bridge_error": b_err,
            "factor_error": f_err,
            "kalman_error": k_err,
            "ensemble_error": e_err,
            "kalman_ci_lower": k_ci_lo,
            "kalman_ci_upper": k_ci_hi,
        }
        row.update(threshold_probs)
        row.update(ci_bounds)
        results.append(row)

        # Accumulate errors for expanding-window ensemble weights (skip excluded quarters)
        is_excluded = eval_date in exclude_ts
        if not np.isnan(b_err) and not is_excluded:
            bridge_errors.append(b_err ** 2)
        if not np.isnan(f_err) and not is_excluded:
            factor_errors.append(f_err ** 2)
        if not np.isnan(k_err) and not is_excluded:
            kalman_errors.append(k_err ** 2)

        elapsed = time.time() - t0
        if (i + 1) % 10 == 0 or i == len(oos_dates) - 1:
            print(f"  [{i+1}/{len(oos_dates)}] eval_date={eval_date.date()}  ({elapsed:.1f}s)")

    return pd.DataFrame(results).set_index("date")


def _compute_threshold_probs(
    bridge_models: dict[str, BridgeModel],
    agg: GDPAggregator,
    comp_fcs: dict[str, float],
    factor_model: FactorModel,
    factor_fc: float,
    w_bridge: float,
    w_factor: float,
    n_boot: int,
    rng: np.random.Generator,
    kalman_model=None,
    kalman_fc: float = np.nan,
    w_kalman: float = 0.0,
    include_kalman: bool = True,
    kalman_monthly_panel: pd.DataFrame = None,
    target_quarter=None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute P(GDP > threshold) and CI bounds via bootstrap.

    Returns (threshold_probs, ci_bounds) where ci_bounds has
    ci_lower_5, ci_upper_95, ci_lower_10, ci_upper_90.
    """
    # Bridge bootstrap: sample each component, aggregate
    comp_samples = {}
    for key, fc in comp_fcs.items():
        if not np.isfinite(fc):
            continue
        model = bridge_models.get(key)
        comp_samples[key] = (model.bootstrap_samples(fc, n_boot=n_boot, rng=rng)
                             if model is not None else np.full(n_boot, np.nan))

    bridge_samples = agg.aggregate_samples(comp_samples)
    if any(np.isfinite(point) and not np.isfinite(np.asarray(comp_samples.get(key, []), dtype=float)).any()
           for key, point in comp_fcs.items()):
        bridge_samples = np.full(n_boot, np.nan)

    # Factor bootstrap
    if np.isfinite(factor_fc):
        factor_samples = factor_model.bootstrap_samples(factor_fc, n_boot=n_boot, rng=rng)
    else:
        factor_samples = np.full(n_boot, np.nan)

    # Ensemble predictive distribution = weighted MIXTURE (not weighted average) so
    # the interval reflects model disagreement, not just within-model residual spread.
    if include_kalman and kalman_model is not None and np.isfinite(kalman_fc):
        kwargs = {}
        if kalman_monthly_panel is not None or target_quarter is not None:
            kwargs = dict(monthly_panel=kalman_monthly_panel, target_quarter=target_quarter)
        kalman_samples = kalman_model.get_samples(n_samples=n_boot, rng=rng, **kwargs)
    else:
        kalman_samples = np.full(n_boot, np.nan)
    ensemble = EnsembleCombiner()
    ensemble.bridge_weight = w_bridge
    ensemble.factor_weight = w_factor
    ensemble.kalman_weight = w_kalman
    forecasts = {'bridge': agg.headline(comp_fcs), 'factor': factor_fc}
    samples = {'bridge': bridge_samples, 'factor': factor_samples}
    if include_kalman:
        forecasts['kalman'], samples['kalman'] = kalman_fc, kalman_samples
    _, ensemble_samples, _ = ensemble.combine_distribution(forecasts, samples)
    if not np.isfinite(ensemble_samples).any():
        probs = {f'prob_gt_{t:.1f}': np.nan for t in GDP_THRESHOLDS}
        probs['prob_lt_0.0'] = np.nan
        return probs, {key: np.nan for key in ('ci_lower_5', 'ci_upper_95', 'ci_lower_10', 'ci_upper_90')}

    probs = {}
    for t in GDP_THRESHOLDS:
        key = f"prob_gt_{t:.1f}"
        probs[key] = float(np.mean(ensemble_samples > t))

    probs["prob_lt_0.0"] = float(np.mean(ensemble_samples < 0.0))

    ci_bounds = {
        "ci_lower_5": float(np.percentile(ensemble_samples, 5)),
        "ci_upper_95": float(np.percentile(ensemble_samples, 95)),
        "ci_lower_10": float(np.percentile(ensemble_samples, 10)),
        "ci_upper_90": float(np.percentile(ensemble_samples, 90)),
    }

    return probs, ci_bounds


def analyze_backtest(results: pd.DataFrame) -> dict:
    """Compute summary metrics from backtest results."""
    metrics = {}

    for model in ("bridge", "factor", "kalman", "ensemble"):
        error_col = f"{model}_error"
        fc_col = f"{model}_fc"
        if error_col not in results.columns:
            continue
        errors = results[error_col].dropna()

        if len(errors) == 0:
            continue

        valid = results.dropna(subset=[error_col, fc_col])
        metrics[model] = {
            "mae": float(errors.abs().mean()),
            "rmse": float(np.sqrt((errors ** 2).mean())),
            "mean_error": float(errors.mean()),
            "directional_accuracy": float(
                (np.sign(valid["actual"]) == np.sign(valid[fc_col])).mean()
            ),
            "n_quarters": len(errors),
        }

    # Kalman CI coverage
    if "kalman_ci_lower" in results.columns and "kalman_ci_upper" in results.columns:
        valid_k = results.dropna(subset=["actual", "kalman_ci_lower", "kalman_ci_upper"])
        if len(valid_k) > 0:
            in_90_k = ((valid_k["actual"] >= valid_k["kalman_ci_lower"]) &
                       (valid_k["actual"] <= valid_k["kalman_ci_upper"]))
            metrics["kalman_ci_coverage"] = {
                "90pct_nominal": float(in_90_k.mean()),
                "n_quarters": len(valid_k),
            }

    # Bootstrap interval calibration
    if "ci_lower_5" in results.columns and "ci_upper_95" in results.columns:
        valid = results.dropna(subset=["actual", "ci_lower_5", "ci_upper_95"])
        in_90 = ((valid["actual"] >= valid["ci_lower_5"]) &
                 (valid["actual"] <= valid["ci_upper_95"]))
        in_80 = ((valid["actual"] >= valid["ci_lower_10"]) &
                 (valid["actual"] <= valid["ci_upper_90"]))
        metrics["ci_coverage"] = {
            "90pct_nominal": float(in_90.mean()),
            "80pct_nominal": float(in_80.mean()),
            "n_quarters": len(valid),
        }

    return metrics


def format_backtest_report(results: pd.DataFrame, metrics: dict) -> str:
    """Format backtest results as text report."""
    lines = [
        "=" * 60,
        " GDP Nowcaster — Walk-Forward Backtest",
        "=" * 60,
        f" Period: {results.index[0].date()} — {results.index[-1].date()}",
        f" Quarters: {len(results)}",
        "",
    ]

    for model in ("bridge", "factor", "kalman", "ensemble"):
        m = metrics.get(model, {})
        if not m:
            continue
        lines.append(f" {model.upper():12s}  MAE={m['mae']:.2f}  RMSE={m['rmse']:.2f}  "
                     f"Dir.Acc={m['directional_accuracy']:.0%}  "
                     f"Bias={m['mean_error']:+.2f}")

    # Ensemble lift
    b_mae = metrics.get("bridge", {}).get("mae", 0)
    e_mae = metrics.get("ensemble", {}).get("mae", 0)
    if b_mae > 0:
        lines.append(f"\n Ensemble lift: {b_mae - e_mae:+.2f} MAE improvement over bridge-only")

    # Kalman CI coverage
    kci = metrics.get("kalman_ci_coverage", {})
    if kci:
        lines.append(f"\n Kalman 90% CI coverage: {kci['90pct_nominal']:.0%} "
                     f"({kci['n_quarters']} quarters)")

    # CI coverage
    ci = metrics.get("ci_coverage", {})
    if ci:
        lines.append(f"\n Bootstrap CI Calibration ({ci['n_quarters']} quarters):")
        cov_90 = ci["90pct_nominal"]
        cov_80 = ci["80pct_nominal"]
        flag_90 = " ***" if abs(cov_90 - 0.90) > 0.10 else ""
        flag_80 = " ***" if abs(cov_80 - 0.80) > 0.10 else ""
        lines.append(f"   90% CI coverage: {cov_90:.0%} (nominal 90%){flag_90}")
        lines.append(f"   80% CI coverage: {cov_80:.0%} (nominal 80%){flag_80}")
        if flag_90 or flag_80:
            lines.append("   *** = coverage deviates >10pp from nominal — intervals need recalibration")

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="GDP walk-forward backtest")
    parser.add_argument("--start", type=str, default="2015-01-01")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--target", choices=["advance", "latest"], default="latest",
                        help="Score against advance (first-print) or latest-revised GDP.")
    args = parser.parse_args()


    data_proc = ROOT / "data" / "processed"
    macro = pd.read_csv(data_proc / "gdp_monthly.csv", index_col="date", parse_dates=True)
    quarterly = pd.read_csv(data_proc / "gdp_quarterly.csv", index_col="date", parse_dates=True)

    import yaml
    with open(ROOT / "src" / "gdp" / "config" / "gdp_components.yaml") as f:
        config = yaml.safe_load(f)

    from gdp.models.bridge_model import ComponentConfig
    component_configs = {}
    for key, comp in config.get("components", {}).items():
        component_configs[key] = ComponentConfig.from_yaml(key, comp)
    groups = config.get("groups", {})

    # Optionally swap the scoring target to the advance (first-print) release.
    if args.target == "advance":
        from gdp.data.advance_gdp import load_advance_gdp
        adv = load_advance_gdp()
        quarterly = quarterly.copy()
        quarterly["gdp_growth"] = adv.reindex(quarterly.index)
        quarterly = quarterly.dropna(subset=["gdp_growth"])
        print(f"  Target: ADVANCE (first-print) GDP — {len(quarterly)} quarters")

    # Bridge monthly to quarterly predictors, join with GDP actuals
    quarterly_predictors = macro.resample("QS").mean()
    from gdp.data.transforms import build_bridge_quarterly
    quarterly_merged = build_bridge_quarterly(macro).join(quarterly, how="inner")

    exclude_quarters = config.get("meta", {}).get("exclude_quarters", [])
    kalman_config = config.get("meta", {}).get("kalman_dfm", {})

    print(f"GDP Walk-Forward Backtest")
    print(f"  Start: {args.start}")
    print(f"  Bootstrap draws: {args.n_boot}")
    print(f"  Excluded quarters: {exclude_quarters}")
    print(f"  Kalman indicators: {len(kalman_config.get('indicators', []))}")
    print(f"  Data: {macro.index[0].date()} to {macro.index[-1].date()}")
    print()

    results = run_backtest(
        quarterly_merged, macro, component_configs, groups,
        oos_start=args.start, n_boot=args.n_boot,
        exclude_quarters=exclude_quarters,
        kalman_config=kalman_config,
    )

    # Post-hoc expanding-window probability calibration (Phase 5, F1).
    # Adds cal_prob_gt_* columns; raw columns and point estimates unchanged.
    from gdp.nowcast.calibration import apply_calibration
    results = apply_calibration(results.reset_index()).set_index("date")

    metrics = analyze_backtest(results)
    report = format_backtest_report(results, metrics)
    print(report)

    # Save results
    results_dir = ROOT / "results" / "backtest"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "gdp_walkforward_results.csv"
    results.to_csv(csv_path)
    print(f"\nSaved: {csv_path} ({len(results)} rows)")

    # Phase 1: refresh the OOS error store whenever the walk-forward regenerates.
    try:
        from gdp.nowcast.error_store import rebuild_store
        cal = rebuild_store(csv_path=csv_path)
        print(f"Refreshed OOS error store ({cal.n_total} ex-COVID errors)")
    except Exception as e:
        print(f"WARN: OOS error store refresh failed ({e})")

    report_path = ROOT / "results" / "reports"
    report_path.mkdir(parents=True, exist_ok=True)
    (report_path / "gdp_backtest_walkforward.txt").write_text(report)
    print(f"Saved: {report_path / 'backtest_walkforward.txt'}")


if __name__ == "__main__":
    main()
