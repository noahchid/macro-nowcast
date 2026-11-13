#!/usr/bin/env python3
"""
daily_update.py — Daily Labor Market Signal Update (monorepo port)
===================================================================
Pulls latest data, computes the regime signal, and runs the model-based
forecasts (claims / unemployment / NFP with calibrated CIs).

Primary output: regime assessment (trend, Sahm, composite score).
Secondary output: model forecasts + MacroSignal JSONs (saved to signals/).

`main()` returns a structured result dict so the unified runner
(src/runner/daily.py) can build the combined macro report; per-system
report files are still written to results/reports/ exactly as the
standalone repo did.
"""

import warnings
import argparse
from datetime import date

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

from shared.paths import DATA_PROC, REPORTS_DIR as REPORTS, SIGNALS_DIR

def claims_freshness_warnings(frame: pd.DataFrame, today) -> list[str]:
    """Observation age includes publication lag, weekly cadence and one-day grace.

    Initial claims week ends Saturday and is normally published Thursday;
    continued claims/IUR refer to the preceding week. At date-only resolution
    allow Thursday's release/FRED ingestion window, flag a missed update Friday.
    """
    if frame.empty:
        return ["labor: no weekly claims data available"]
    notices = []
    for name, limit in (("icsa", 12), ("ccsa", 19), ("insured_urate", 19)):
        series = frame[name].dropna() if name in frame else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        series = series.loc[series.index <= pd.Timestamp(today)]
        if series.empty:
            notices.append(f"labor: {name} has no available weekly observations")
            continue
        last = series.index.max()
        age = (pd.Timestamp(today).normalize() - last.normalize()).days
        if age > limit:
            notices.append(f"labor: {name} observation is {age} days old "
                           f"(week ending {last.date()}; expected within {limit} days "
                           "including publication lag and release-day grace)")
    return notices


def main(fetch: bool = True, run_date: str = None, with_models: bool = True) -> dict:
    today = pd.Timestamp(run_date) if run_date else pd.Timestamp(date.today())
    today_str = today.strftime("%Y-%m-%d")
    REPORTS.mkdir(parents=True, exist_ok=True)
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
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

    # --- 1b. Data-freshness warnings ---
    warnings_list = claims_freshness_warnings(weekly_hf, today)
    for w in warnings_list:
        print(f"  WARNING: {w}", flush=True)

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
    signal.save(SIGNALS_DIR / "labor.json")
    signals = [signal]

    print(f"\nSaved: {report_path}")
    print(f"Saved: {html_path}")
    print(f"Saved: {SIGNALS_DIR / 'labor.json'}")

    out = {
        "system": "labor",
        "date": today_str,
        "regime": regime,
        "signals": signals,
        "text": report,
        "html": html,
        "warnings": warnings_list,
        "model_result": None,
        "headline": {
            "regime": regime.regime,
            "regime_score": regime.regime_score,
        },
    }

    # --- 5. Model forecasts (claims / unemployment / NFP) ---
    if with_models:
        model_out = _run_model_forecasts(weekly_hf, monthly, daily_hf,
                                         daily_config, today, today_str, fetch_allowed=fetch)
        if model_out is not None:
            out["warnings"].extend(model_out.pop("learning_warnings", []))
            out["signals"] += model_out.pop("signals")
            out["text"] = out["text"] + "\n" + model_out["section"]
            out["html"] = out["html"].replace(
                "</body></html>", model_out["html_section"] + "\n</body></html>")
            # keep the on-disk per-system reports in sync with what we return
            report_path.write_text(out["text"])
            html_path.write_text(out["html"])
            out["model_result"] = model_out["result"]
            out["headline"].update(model_out["headline"])
            out["nfp_probs"] = model_out["nfp_probs"]

    return out


def _run_model_forecasts(weekly_hf, monthly, daily_hf, daily_config, today, today_str,
                         fetch_allowed=True):
    """Run the model-based forecasts. Returns a result dict or None."""
    from shared.model_io import load_models
    models_path = DATA_PROC / "labor_models.pkl"
    if not models_path.exists():
        print("\n[models] No fitted models found. Run the refit first.")
        return None

    # Import ensemble_model so pickle can deserialize EnsembleNFPModel
    from labor.models.ensemble_model import EnsembleNFPModel  # noqa: F401

    print("\n[models] Running model forecasts...", flush=True)
    bundle = load_models(models_path)
    claims_model = bundle["claims_model"]
    unemployment_model = bundle["unemployment_model"]
    nfp_model = bundle["nfp_model"]
    if not hasattr(nfp_model, "weighting_policy"):
        nfp_model.weighting_policy = "equal"  # Legacy live bundles had no observed pairs.
    target_configs = bundle["target_configs"]
    from labor.data.ensemble_outcomes import ensure_payroll_vintages
    from labor.ensemble_history import refresh_history
    outcome_status = ensure_payroll_vintages(monthly, today, fetch_allowed=fetch_allowed)
    learning_status = refresh_history(nfp_model, today) if hasattr(nfp_model, "set_learning_history") else {}

    from labor.claims_runtime import ensure_current_claims, compatible_calibrators
    claims_model, claims_repaired, claims_warning = ensure_current_claims(claims_model, weekly_hf, today)
    if claims_repaired:
        from shared.model_io import save_models
        bundle["claims_model"] = claims_model
        target_configs["icsa"] = claims_model.config
        bundle.setdefault("training_metadata", {})["icsa"] = claims_model.training_metadata
        bundle["calibrators"] = compatible_calibrators(bundle.get("calibrators"))
        save_models(bundle, models_path)
        from shared.calibration_history import record_refit_version
        record_refit_version('labor', models_path, kind='claims_daily_recovery')
    if claims_warning:
        print(f"[models] {claims_warning}", flush=True)

    # Calibrators: intervals/probabilities from out-of-sample walk-forward
    # errors (Phase 1). Persisted with the fitted models; rebuilt from the
    # error stores if the bundle predates them.
    from labor.nowcast.calibration_store import build_all_calibrators, nfp_isotonic_history
    calibrators = compatible_calibrators(bundle.get("calibrators") or build_all_calibrators())
    if calibrators:
        print(f"[models] Calibrators (OOS errors): "
              + ", ".join(f"{k} n={v.n_errors()}" for k, v in sorted(calibrators.items())))

    # Unemployment point adjustment (docs/LABOR_UNEMPLOYMENT_BIAS.md). Its band
    # and probabilities must come from the adjusted forecast's own error store,
    # so a bundle calibrator built from any other errors is replaced.
    from labor.nowcast.unemployment_adjustment import load_adjuster, STATE_PATH
    from labor.nowcast.calibration_store import build_calibrator
    adjustment_warnings = []
    unemployment_adjuster = load_adjuster()
    if unemployment_adjuster is not None:
        from labor.nowcast.calibration_store import error_store_path
        import hashlib
        store_path = error_store_path("unemployment")
        expected_sha = unemployment_adjuster.error_store_sha256
        actual_sha = hashlib.sha256(store_path.read_bytes()).hexdigest() if store_path.exists() else None
        store_cal = build_calibrator("unemployment") if actual_sha == expected_sha else None
        bundle_cal = calibrators.get("unemployment")
        if store_cal is None:
            calibrators.pop("unemployment", None)
            adjustment_warnings.append("Unemployment adjustment active but its error store is missing or does not "
                                       "match the adjustment state; band/probabilities fall back to the adjusted bootstrap.")
        elif bundle_cal is None or not np.array_equal(bundle_cal.errors, store_cal.errors):
            calibrators["unemployment"] = store_cal
            print("[models] Unemployment calibrator rebuilt from the adjusted-forecast error store", flush=True)
        if unemployment_adjuster.stale(today):
            adjustment_warnings.append(
                f"Unemployment adjustment state is stale (newest receipt released "
                f"{unemployment_adjuster.receipts_last_release}); the monthly refit.yml refresh has not "
                "updated it (check that run, or run `python -m labor.backtest.unemployment_bias --refresh-production`).")
        print(f"[models] Unemployment adjustment: w={unemployment_adjuster.weight:.3f} "
              f"(receipts through {unemployment_adjuster.receipts_through})", flush=True)

    from labor.nowcast.daily_engine import DailyNowcastEngine
    engine = DailyNowcastEngine(claims_model, unemployment_model, nfp_model, daily_config,
                                unemployment_adjuster=unemployment_adjuster)
    from shared.forecast_archive import archive_signal, snapshot_files
    from shared.paths import ROOT
    archive_snapshots = snapshot_files({
        "model": models_path, "refit_receipt": DATA_PROC / "refit_versions/labor.json", "monthly": DATA_PROC / "labor_monthly.csv",
        "payroll_vintages": DATA_PROC / "fed_vintages/PAYEMS.parquet",
        "weekly": DATA_PROC / "weekly_hf.parquet",
        "daily": DATA_PROC / "labor_daily_hf.parquet",
        "daily_config": ROOT / "src/labor/config/daily_sources.yaml",
        "target_config": ROOT / "src/labor/config/targets.yaml",
        "claims_calibration": DATA_PROC / "oos_errors_icsa.csv",
        "claims_calibration_seed": ROOT / "src/labor/config/claims_error_seed.csv",
        "claims_first_release": DATA_PROC / "claims_first_release.csv",
        "nfp_calibration": DATA_PROC / "oos_errors_nfp.csv",
        "unemployment_calibration": ROOT / "src/labor/config/unemployment_adjusted_errors.csv",
        "unemployment_adjustment": STATE_PATH,
        "nfp_isotonic_history": ROOT / "results/backtest/walkforward_nfp.csv",
    })
    from labor import claims_errors
    if today.normalize() == pd.Timestamp(date.today()):
        # The latest cached week is still its first print; never record from reruns.
        claims_errors.record_first_release(weekly_hf)
    result = engine.compute_nowcast(weekly_hf, monthly, daily_hf, today,
                                    calibrators=calibrators,
                                    claims_errors=claims_errors.all_errors())

    from labor.nowcast.probability import compute_threshold_probs, calibrated_threshold_probs

    def _probs(target_key, forecast, samples, iso_fn=None):
        if forecast is None or not np.isfinite(forecast):
            return {}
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

    # Emit per-target MacroSignal JSONs into signals/
    from shared.signal import MacroSignal
    from labor.payroll_shadow import capture_payroll_shadow
    payroll_shadow = capture_payroll_shadow(monthly, DailyNowcastEngine._current_month_label(today), result.nfp_forecast, today)
    signals = []
    for system, fc, ci, probs, period in [
        ("labor_claims", result.claims_forecast, result.claims_ci,
         claims_probs, result.claims_target_period),
        ("labor_unemployment", result.unemployment_forecast, result.unemployment_ci,
         unemp_probs, DailyNowcastEngine._current_month_label(today)),
        ("labor_payrolls", result.nfp_forecast, result.nfp_ci,
         nfp_probs, DailyNowcastEngine._current_month_label(today)),
    ]:
        if system == "labor_claims" and (period is None or not np.isfinite(fc)):
            # Invalidate a previous run, including an earlier run on this date.
            # Immutable historical receipts remain available for evaluation.
            (SIGNALS_DIR / "labor_claims.json").unlink(missing_ok=True)
            continue
        signal = MacroSignal(
            schema_version="1.0", system=system, date=today_str,
            target_period=period, point_estimate=fc,
            ci_lower=ci[0], ci_upper=ci[1], probabilities=probs,
            components=({"input_alignment": result.input_alignment,
                         **({"nfp_ensemble": result.nfp_ensemble} if system == "labor_payrolls" else {})}
                        if system != "labor_claims" else {"input_alignment": result.input_alignment["claims"]}),
        )
        signal.save(SIGNALS_DIR / f"{system}.json")
        archive_signal(signal, snapshots=archive_snapshots,
                       runtime={"nfp_learning_history": getattr(nfp_model, "learning_history", []),
                                "learning_status": learning_status, "outcome_status": outcome_status,
                                "payroll_baseline_shadow": payroll_shadow}
                       if system == "labor_payrolls" else {})
        signals.append(signal)

    from labor.nowcast.report import format_model_section, format_model_section_html
    section = format_model_section(result, claims_probs, unemp_probs, nfp_probs,
                                   calibrated=bool(calibrators))
    html_section = format_model_section_html(result, claims_probs, unemp_probs,
                                             nfp_probs, calibrated=bool(calibrators))

    print(section)
    print(f"[models] Claims forecast: {result.claims_forecast:,.0f} "
          f"(90% CI {result.claims_ci[0]:,.0f} .. {result.claims_ci[1]:,.0f})")
    print(f"[models] Unemployment forecast: {result.unemployment_forecast:.1f}% "
          f"(90% CI {result.unemployment_ci[0]:.1f} .. {result.unemployment_ci[1]:.1f})")
    print(f"[models] NFP forecast: {result.nfp_forecast:+,.0f}K "
          f"(90% CI {result.nfp_ci[0]:+,.0f}K .. {result.nfp_ci[1]:+,.0f}K)")

    return {
        "learning_warnings": outcome_status.get("warnings", []) + learning_status.get("warnings", []) + ([claims_warning] if claims_warning else []) + adjustment_warnings,
        "result": result,
        "signals": signals,
        "section": section,
        "html_section": html_section,
        "nfp_probs": nfp_probs,
        "headline": {
            "claims_target_period": result.claims_target_period,
            "claims_forecast": result.claims_forecast,
            "claims_ci": result.claims_ci,
            "unemployment_forecast": result.unemployment_forecast,
            "unemployment_ci": result.unemployment_ci,
            "nfp_forecast": result.nfp_forecast,
            "nfp_ci": result.nfp_ci,
            "calibrated": bool(calibrators),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily labor market signal update")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached data")
    parser.add_argument("--date", type=str, default=None, help="Run date (YYYY-MM-DD)")
    parser.add_argument("--no-models", action="store_true",
                        help="Skip the model-based forecasts (regime signal only)")
    args = parser.parse_args()
    main(fetch=not args.no_fetch, run_date=args.date, with_models=not args.no_models)
