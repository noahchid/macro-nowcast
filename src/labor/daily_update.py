#!/usr/bin/env python3
"""
daily_update.py — Daily Labor Market Signal Update
=====================================================
Runs daily at ~7am ET. Pulls latest data, computes regime signal,
and optionally runs model-based forecasts (experimental).

Primary output: regime assessment (trend, Sahm, composite score).
Secondary output: model forecasts + MacroSignal JSON (for future use).

Usage:
    python src/daily_update.py
    python src/daily_update.py --no-fetch
    python src/daily_update.py --date 2026-04-06
    python src/daily_update.py --with-models   # also run experimental models
"""

import sys
import warnings
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from shared.paths import ROOT
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))


def main(fetch: bool = True, run_date: str = None, with_models: bool = False):
    today = pd.Timestamp(run_date) if run_date else pd.Timestamp(date.today())
    today_str = today.strftime("%Y-%m-%d")
    print(f"Daily Labor Signal  --  {today_str}", flush=True)

    # --- 1. Load data ---
    print("Loading data...", flush=True)
    macro_path = DATA_PROC / "labor_monthly.csv"
    monthly = pd.read_csv(macro_path, index_col="date", parse_dates=True) if macro_path.exists() else pd.DataFrame()

    from labor.data.weekly_fetcher import (
        load_weekly_config, fetch_weekly_fred,
        load_weekly_hf, update_weekly_hf, compute_weekly_transforms,
    )
    from labor.data.daily_fetcher import (
        load_daily_config, fetch_daily_fred,
        load_daily_hf, update_daily_hf, compute_daily_transforms,
    )

    weekly_config = load_weekly_config()
    daily_config = load_daily_config()

    if fetch:
        print("Fetching weekly FRED data...", flush=True)
        new_weekly = fetch_weekly_fred(weekly_config)
        weekly_hf = update_weekly_hf(new_weekly) if not new_weekly.empty else load_weekly_hf()
        print("Fetching daily FRED data...", flush=True)
        new_daily = fetch_daily_fred(daily_config)
        daily_hf = update_daily_hf(new_daily) if not new_daily.empty else load_daily_hf()
    else:
        weekly_hf = load_weekly_hf()
        daily_hf = load_daily_hf()

    if not weekly_hf.empty:
        weekly_hf = compute_weekly_transforms(weekly_hf, weekly_config)
    if not daily_hf.empty:
        daily_hf = compute_daily_transforms(daily_hf, daily_config)

    # --- 2. Compute regime signal (primary output) ---
    print("Computing regime signal...", flush=True)
    from labor.nowcast.regime_signal import compute_labor_regime
    regime = compute_labor_regime(weekly_hf, monthly, today)

    # --- 3. Generate regime report ---
    from labor.nowcast.report import format_regime_report, format_regime_html
    report = format_regime_report(regime, run_date=today_str)
    print(report)

    report_path = REPORTS / f"{today_str}_labor_signal.txt"
    report_path.write_text(report)

    html = format_regime_html(regime, run_date=today_str)
    html_path = REPORTS / f"{today_str}_labor_signal.html"
    html_path.write_text(html)

    # --- 4. Emit MacroSignal JSON (regime-based) ---
    from shared.signal import MacroSignal
    from dataclasses import asdict

    # Single unified labor signal
    signal = MacroSignal(
        schema_version="1.0",
        system="labor",
        date=today_str,
        target_period=today.strftime("%Y-%m"),
        point_estimate=regime.regime_score,
        ci_lower=0.0,
        ci_upper=1.0,
        probabilities={
            "sahm_indicator": regime.sahm_indicator,
            "sahm_distance": regime.sahm_threshold_distance,
        },
        news=[],
        components={
            "claims_latest": regime.claims_latest,
            "claims_4wma": regime.claims_4wma,
            "claims_trend": regime.claims_trend,
            "claims_3m_change_pct": regime.claims_3m_change_pct,
            "unemployment_current": regime.unemployment_current,
            "unemployment_trend": regime.unemployment_trend,
            "nfp_latest": regime.nfp_latest,
            "nfp_3m_avg": regime.nfp_3m_avg,
            "nfp_12m_avg": regime.nfp_12m_avg,
            "nfp_trend": regime.nfp_trend,
            "regime": regime.regime,
            "regime_score": regime.regime_score,
        },
    )
    signal.save(DATA_PROC / "latest_signal.json")

    print(f"\nSaved: {report_path}")
    print(f"Saved: {html_path}")
    print(f"Saved: {DATA_PROC / 'latest_signal.json'}")

    # --- 5. Optional: run experimental model forecasts ---
    if with_models:
        _run_model_forecasts(weekly_hf, monthly, daily_hf, daily_config, today, today_str)


def _run_model_forecasts(weekly_hf, monthly, daily_hf, daily_config, today, today_str):
    """Run the model-based forecasts (experimental). Kept for future development."""
    from shared.model_io import load_models
    models_path = DATA_PROC / "labor_models.pkl"
    if not models_path.exists():
        print("\n[models] No fitted models found. Run monthly_update.py first.")
        return

    # Import ensemble_model so pickle can deserialize EnsembleNFPModel
    from labor.models.ensemble_model import EnsembleNFPModel  # noqa: F401

    print("\n[models] Running experimental model forecasts...", flush=True)
    bundle = load_models(models_path)
    claims_model = bundle["claims_model"]
    unemployment_model = bundle["unemployment_model"]
    nfp_model = bundle["nfp_model"]
    target_configs = bundle["target_configs"]

    # Calibrators: intervals/probabilities from out-of-sample walk-forward
    # errors (Phase 1). Persisted with the fitted models; rebuilt from the
    # error stores if the bundle predates them.
    from labor.nowcast.calibration_store import build_all_calibrators, nfp_isotonic_history
    calibrators = bundle.get("calibrators") or build_all_calibrators()
    if calibrators:
        print(f"[models] Calibrators (OOS errors): "
              + ", ".join(f"{k} n={v.n_errors()}" for k, v in sorted(calibrators.items())))

    from labor.nowcast.daily_engine import DailyNowcastEngine
    engine = DailyNowcastEngine(claims_model, unemployment_model, nfp_model, daily_config)
    result = engine.compute_nowcast(weekly_hf, monthly, daily_hf, today,
                                    calibrators=calibrators)

    from labor.nowcast.probability import compute_threshold_probs, calibrated_threshold_probs

    def _probs(target_key, forecast, samples, iso_fn=None):
        p = calibrated_threshold_probs(calibrators.get(target_key), forecast,
                                       target_configs[target_key].thresholds,
                                       iso_history_fn=iso_fn)
        if p:
            return p
        return compute_threshold_probs(
            samples, target_configs[target_key].thresholds) if samples is not None else {}

    claims_probs = _probs("icsa", result.claims_forecast, result.claims_samples)
    unemp_probs = _probs("unemployment", result.unemployment_forecast,
                         result.unemployment_samples)
    nfp_probs = _probs("nfp", result.nfp_forecast, result.nfp_samples,
                       iso_fn=nfp_isotonic_history)

    # Standard NFP threshold table P(NFP > 0K .. > 200K), calibrated
    nfp_cal = calibrators.get("nfp")
    nfp_table = {}
    if nfp_cal is not None and result.nfp_forecast is not None:
        import numpy as np
        if np.isfinite(result.nfp_forecast):
            for t in [0, 50, 100, 150, 200]:
                hist_p, hist_o = nfp_isotonic_history(t)
                p = nfp_cal.prob_above(result.nfp_forecast, t,
                                       hist_probs=hist_p if len(hist_p) else None,
                                       hist_outcomes=hist_o if len(hist_o) else None)
                if np.isfinite(p):
                    nfp_table[f"gt_{t}"] = float(p)
    if nfp_table:
        nfp_probs = {**nfp_probs, **nfp_table}

    from labor.nowcast.news_decomposition import save_nowcast
    today_fcs = {
        "claims": result.claims_forecast,
        "unemployment": result.unemployment_forecast,
        "nfp": result.nfp_forecast,
    }
    save_nowcast(today_fcs, today_str,
                 path=DATA_PROC / "labor_daily_nowcast.csv",
                 history_path=DATA_PROC / "labor_daily_nowcast_history.csv")

    # Emit per-target MacroSignal JSON (experimental)
    from shared.signal import MacroSignal
    for system, fc, ci, probs, period in [
        ("labor_claims", result.claims_forecast, result.claims_ci,
         claims_probs, DailyNowcastEngine._current_week_label(today)),
        ("labor_unemployment", result.unemployment_forecast, result.unemployment_ci,
         unemp_probs, DailyNowcastEngine._current_month_label(today)),
        ("labor_payrolls", result.nfp_forecast, result.nfp_ci,
         nfp_probs, DailyNowcastEngine._current_month_label(today)),
    ]:
        signal = MacroSignal(
            schema_version="1.0", system=system, date=today_str,
            target_period=period, point_estimate=fc,
            ci_lower=ci[0], ci_upper=ci[1], probabilities=probs,
        )
        signal.save(DATA_PROC / f"latest_signal_{system.split('_')[1]}.json")

    # Append the model-forecast section (calibrated headline numbers) to the
    # daily reports.
    from labor.nowcast.report import format_model_section, format_model_section_html
    section = format_model_section(result, claims_probs, unemp_probs, nfp_probs,
                                   calibrated=bool(calibrators))
    txt_path = REPORTS / f"{today_str}_labor_signal.txt"
    if txt_path.exists():
        txt_path.write_text(txt_path.read_text() + "\n" + section)
    html_path = REPORTS / f"{today_str}_labor_signal.html"
    if html_path.exists():
        html = html_path.read_text()
        html_section = format_model_section_html(result, claims_probs, unemp_probs,
                                                 nfp_probs, calibrated=bool(calibrators))
        html_path.write_text(html.replace("</body></html>", html_section + "\n</body></html>"))

    print(section)
    print(f"[models] Claims forecast: {result.claims_forecast:,.0f} "
          f"(90% CI {result.claims_ci[0]:,.0f} .. {result.claims_ci[1]:,.0f})")
    print(f"[models] Unemployment forecast: {result.unemployment_forecast:.1f}% "
          f"(90% CI {result.unemployment_ci[0]:.1f} .. {result.unemployment_ci[1]:.1f})")
    print(f"[models] NFP forecast: {result.nfp_forecast:+,.0f}K "
          f"(90% CI {result.nfp_ci[0]:+,.0f}K .. {result.nfp_ci[1]:+,.0f}K)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily labor market signal update")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached data")
    parser.add_argument("--date", type=str, default=None, help="Run date (YYYY-MM-DD)")
    parser.add_argument("--with-models", action="store_true",
                        help="Also run experimental model forecasts")
    args = parser.parse_args()
    main(fetch=not args.no_fetch, run_date=args.date, with_models=args.with_models)
