#!/usr/bin/env python3
"""
daily_update.py — Daily Inflation Nowcast Update
==================================================
Runs daily at ~7am ET. Pulls latest daily/weekly FRED data,
recomputes nowcast for items with high-frequency predictors,
and produces a news decomposition report.

Does NOT refit models — uses fitted models from last monthly run.
Target runtime: < 30 seconds.

Usage:
    # from the repo root
    PYTHONPATH=src python src/inflation/daily_update.py              # full daily update
    PYTHONPATH=src python src/inflation/daily_update.py --no-fetch   # use cached daily data
    PYTHONPATH=src python src/inflation/daily_update.py --date 2026-03-25  # specific date
"""

import sys
import os
import warnings
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from shared.paths import ROOT
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))

from inflation.data.daily_fetcher import (
    load_daily_config,
    fetch_daily_fred,
    load_daily_hf,
    update_daily_hf,
    compute_daily_transforms,
    get_data_freshness,
)
from inflation.data.freshness import (
    check_predictor_freshness,
    stale_predictor_names,
    freshness_warnings,
)
from inflation.nowcast.model_io import load_fitted_models
from inflation.nowcast.daily_engine import DailyNowcastEngine
from inflation.nowcast.news_decomposition import (
    compute_news,
    load_yesterday_nowcast,
    save_nowcast,
)
from inflation.nowcast.report import format_daily_report, format_html_report
from inflation.nowcast.probability import compute_threshold_probs
from inflation.nowcast.forecast_tracker import get_just_released, generate_recap
from inflation.models.model_registry import load_config, build_item_configs



def fallback_warnings(fallbacks):
    """Items held at their last observed rate because model inputs were unusable (#41)."""
    return [f"{key} model inputs unavailable for the target month; its last observed rate is used."
            for key, reason in sorted((fallbacks or {}).items()) if reason == "model_inputs_missing"]


def coverage_warnings(coverage):
    """Headline/core baskets with missing items, which are renormalized away (#41)."""
    out = []
    for target in ("headline", "core"):
        info = (coverage or {}).get(target) or {}
        if info.get("missing"):
            out.append(f"{target.capitalize()} basket missing {', '.join(info['missing'])} "
                       f"({100 * info['weight_share']:.1f}% of weight covered); remaining items renormalized.")
    return out


def omitted_predictor_warnings(item_models):
    """Items whose fitted specification lacks configured predictors (#41)."""
    out = []
    for key, model in item_models.items():
        omitted = list(getattr(model, "omitted_predictors", []) or [])
        if omitted:
            out.append(f"{key} fitted without configured predictors: {', '.join(omitted)}; "
                       "its specification differs from config.")
    return out


MAX_CALIBRATED_HORIZON = 3


def apply_calibration(nowcast_result, cal_hl, cal_cr, warnings_list):
    """Apply released-error bands/probabilities; beyond horizon 3 use horizon-3 errors.

    Delayed CPI releases can push the release-relative horizon past the
    calibrated range. The in-sample item bootstrap under-covers even one month
    ahead (item 40), so horizon-3 released errors are applied instead and the
    extrapolation is reported rather than hidden.
    """
    from inflation.nowcast.calibration_store import calibrated_threshold_probs
    h = nowcast_result.horizon  # based on release-masked CPI, never clamped
    h_cal = min(h, MAX_CALIBRATED_HORIZON) if h is not None and h >= 1 else None
    nowcast_result.calibration_horizon = None
    if cal_hl is None or cal_cr is None or h_cal is None:
        return
    hl_lo, hl_hi = cal_hl.interval(nowcast_result.headline, h_cal,
                                   confidence=nowcast_result.confidence)
    cr_lo, cr_hi = cal_cr.interval(nowcast_result.core, h_cal,
                                   confidence=nowcast_result.confidence)
    if not (pd.notna(hl_lo) and pd.notna(hl_hi)):
        return
    nowcast_result.headline_lower = float(hl_lo)
    nowcast_result.headline_upper = float(hl_hi)
    if pd.notna(cr_lo) and pd.notna(cr_hi):
        nowcast_result.core_lower = float(cr_lo)
        nowcast_result.core_upper = float(cr_hi)
        nowcast_result.core_calibrated = True
    nowcast_result.threshold_probs = calibrated_threshold_probs(
        cal_hl, nowcast_result.headline, h_cal
    )
    nowcast_result.calibrated = True
    nowcast_result.calibration_horizon = h_cal
    if h > MAX_CALIBRATED_HORIZON:
        warnings_list.append(
            f"Inflation horizon {h} months exceeds the calibrated range; bands and "
            f"probabilities use horizon-{MAX_CALIBRATED_HORIZON} released errors and are likely too narrow.")
    print(f"  calibrated intervals (h={h}, errors h={h_cal}, n={cal_hl.store.n()} OOS errors)", flush=True)

def main(fetch: bool = True, run_date: str = None) -> dict:
    today = pd.Timestamp(run_date) if run_date else pd.Timestamp(date.today())
    today_str = today.strftime("%Y-%m-%d")

    print(f"Daily Inflation Nowcast  --  {today_str}", flush=True)

    # --- 1. Load fitted models ---
    models_path = DATA_PROC / "inflation_models.pkl"
    if not models_path.exists():
        print("ERROR: No fitted models found at", models_path)
        print("Run 'python src/monthly_update.py' first to fit models.")
        sys.exit(1)

    print("Loading fitted models...", flush=True)
    models = load_fitted_models(models_path)
    item_models = models.get("items", {})
    aggregator = models.get("aggregator")

    if not item_models or aggregator is None:
        print("ERROR: Fitted models are incomplete. Re-run monthly_update.py.")
        sys.exit(1)

    # --- 2. Load monthly data ---
    print("Loading monthly macro data...", flush=True)
    macro_path = DATA_PROC / "inflation_monthly.csv"
    if not macro_path.exists():
        print("ERROR: No inflation_monthly.csv found. Run monthly_update.py first.")
        sys.exit(1)
    macro = pd.read_csv(macro_path, index_col="date", parse_dates=True)

    fc_path = DATA_PROC / "latest_forecast.csv"
    if fc_path.exists():
        monthly_fc = pd.read_csv(fc_path, index_col="date", parse_dates=True)
    else:
        monthly_fc = pd.DataFrame()

    # --- 3. Fetch daily data ---
    daily_config = load_daily_config()

    if fetch:
        print("Fetching daily FRED data...", flush=True)
        new_daily = fetch_daily_fred(daily_config)
        if new_daily.empty:
            print("  WARN: No daily data returned from FRED")
            daily_hf = load_daily_hf()
        else:
            daily_hf = update_daily_hf(new_daily)
            print(f"  {len(new_daily)} rows fetched, {len(daily_hf)} total in store", flush=True)
    else:
        print("Using cached daily data...", flush=True)
        daily_hf = load_daily_hf()

    if daily_hf.empty:
        print("ERROR: No daily data available. Run with --fetch first.")
        sys.exit(1)

    # --- 4. Compute transforms ---
    daily_hf = compute_daily_transforms(daily_hf, daily_config)

    # --- 5. Check staleness ---
    freshness = get_data_freshness(daily_hf)
    if freshness:
        latest_date = max(freshness.values())
        age_days = (today - latest_date).days
        if age_days > 3:
            print(f"  NOTE: Latest daily data is {age_days} days old "
                  f"(last update: {latest_date.strftime('%Y-%m-%d')})")
            print("  This may be expected on weekends/holidays.")

    # --- 5b. Per-predictor freshness guard ---
    cpi_config = load_config()
    item_configs = build_item_configs(cpi_config)
    freshness_records = check_predictor_freshness(item_configs, macro, daily_hf, today)
    stale_preds = stale_predictor_names(freshness_records)
    warnings_list = freshness_warnings(freshness_records)
    warnings_list.extend(omitted_predictor_warnings(item_models))
    from inflation.data.release_calendar import refresh_active
    try:
        warnings_list.extend(refresh_active(fetch=fetch))
    except Exception as exc:
        warnings_list.append(f'Release-calendar refresh unavailable ({type(exc).__name__}); using last verified schedule.')
    for w in warnings_list:
        print(f"  WARNING: {w}", flush=True)

    # --- 6. Run nowcast engine ---
    print("Computing daily nowcast...", flush=True)
    engine = DailyNowcastEngine(item_models, aggregator, cpi_config, daily_config,
                                stale_predictors=stale_preds)
    asof = pd.Timestamp(run_date) if run_date else pd.Timestamp.now(tz='America/New_York')
    nowcast_result = engine.compute_nowcast(macro, daily_hf, monthly_fc, asof)
    warnings_list.extend(fallback_warnings(nowcast_result.item_fallbacks))
    warnings_list.extend(coverage_warnings(nowcast_result.basket_coverage))

    n_daily = sum(1 for v in nowcast_result.item_is_daily_updated.values() if v)
    n_total = len(nowcast_result.item_nowcasts)
    print(f"  {n_daily}/{n_total} items updated with daily data", flush=True)

    # --- Optional research shadow run ---
    # The live config already runs v2. Refitting all item models in the daily
    # hot path adds runtime and failure surface, so shadow research is opt-in.
    import copy
    shadow_v2 = None
    if os.getenv("ENABLE_INFLATION_SHADOW", "").lower() in ("1", "true", "yes"):
        try:
            from inflation.monthly_update import fit_all_models as _fit_all
            cfg_v2 = copy.deepcopy(cpi_config)
            cfg_v2.setdefault("meta", {})["energy_model_version"] = "v2"
            cfg_v2.setdefault("meta", {})["used_vehicles_model_version"] = "v2"
            models_v2 = _fit_all(macro, config=cfg_v2)[0]
            engine_v2 = DailyNowcastEngine(
                models_v2["items"], models_v2["aggregator"], cfg_v2, daily_config,
                stale_predictors=stale_preds,
            )
            shadow_v2 = engine_v2.compute_nowcast(
                macro, daily_hf, monthly_fc, asof)
            print(f"  shadow v2 headline: {shadow_v2.headline:.2f}% "
                  f"(live: {nowcast_result.headline:.2f}%)")
        except Exception as e:
            print(f"  WARN: v2 shadow run failed: {e}")

    # --- 6b. Calibrated intervals + threshold probabilities ---
    # Headline CI / probability numbers come from out-of-sample walk-forward
    # errors (split conformal + t-blend + isotonic), NOT the in-sample
    # bootstrap. The bootstrap still drives item-level internals above.
    from inflation.nowcast.calibration_store import (
        build_calibrators,
        calibrated_threshold_probs,
        compatible_calibrators,
    )

    calibrators = models.get("calibrators")
    if not calibrators or "headline" not in calibrators:
        print("  NOTE: no calibrators in fitted models — building from OOS errors", flush=True)
        calibrators = build_calibrators()

    calibrators = compatible_calibrators(calibrators)
    apply_calibration(nowcast_result, calibrators.get("headline"), calibrators.get("core"),
                      warnings_list)

    if not nowcast_result.calibrated and nowcast_result.headline_samples is not None:
        # Fallback only if no OOS errors are available at all
        nowcast_result.threshold_probs = compute_threshold_probs(
            nowcast_result.headline_samples
        )

    # --- 7. News decomposition ---
    print("Computing news decomposition...", flush=True)
    yesterday = load_yesterday_nowcast(
        DATA_PROC / "inflation_daily_nowcast_history.csv", before_date=today)

    # Load yesterday's daily data for data change comparison
    daily_hf_yesterday = None
    if yesterday is not None:
        # Approximate yesterday's data by slicing up to yesterday
        yesterday_date = yesterday.date
        mask = daily_hf.index <= yesterday_date
        if mask.any():
            daily_hf_yesterday = daily_hf[mask]

    news = compute_news(
        nowcast_result, yesterday, item_configs,
        daily_hf, daily_hf_yesterday,
    )

    # --- 8. Save outputs ---
    save_nowcast(
        nowcast_result,
        path=DATA_PROC / "inflation_daily_nowcast.csv",
        history_path=DATA_PROC / "inflation_daily_nowcast_history.csv",
        shadow_v2=shadow_v2,
    )

    # --- 9. Check for post-release recap ---
    print("Checking for CPI release recap...", flush=True)
    history_path = DATA_PROC / "inflation_daily_nowcast_history.csv"
    released_month = get_just_released(today, history_path)
    recap = None
    if released_month:
        print(f"  CPI for {released_month} was just released — generating recap", flush=True)
        recap = generate_recap(released_month, history_path, item_configs=item_configs)
        if recap:
            print(f"  Recap: forecast {recap.final_forecast_headline:.2f}% vs "
                  f"actual {recap.actual_headline:.2f}% "
                  f"(error {recap.error_headline:+.2f}pp)", flush=True)
        else:
            print("  Could not generate recap (actual CPI not yet available?)", flush=True)
    else:
        print("  No recent CPI release to recap.", flush=True)

    # --- 10. Generate report ---
    report = format_daily_report(nowcast_result, news, macro, recap=recap,
                                 freshness_warnings=warnings_list)
    print(report)

    report_path = REPORTS / f"{today_str}_daily_nowcast.txt"
    report_path.write_text(report)

    html_report = format_html_report(nowcast_result, news, macro, recap=recap,
                                     freshness_warnings=warnings_list)
    html_path = REPORTS / f"{today_str}_daily_nowcast.html"
    html_path.write_text(html_report)

    print(f"Saved: {report_path}", flush=True)
    print(f"Saved: {html_path}", flush=True)
    print(f"Saved: {DATA_PROC / 'inflation_daily_nowcast.csv'}", flush=True)

    # --- 11. Emit MacroSignal JSONs into signals/ (monorepo addition) ---
    from shared.signal import MacroSignal
    from shared.paths import SIGNALS_DIR
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    target_period = nowcast_result.target_month.strftime("%Y-%m")
    from inflation.models.aggregator import CORE_DEFINITION
    signals = []
    for system, point, lo, hi, probs in [
        ("inflation_headline", nowcast_result.headline,
         nowcast_result.headline_lower, nowcast_result.headline_upper,
         {k: float(v) for k, v in (nowcast_result.threshold_probs or {}).items()
          if pd.notna(v)}),
        ("inflation_core", nowcast_result.core,
         nowcast_result.core_lower, nowcast_result.core_upper, {}),
    ]:
        sig = MacroSignal(
            schema_version="1.0", system=system, date=today_str,
            target_period=target_period, point_estimate=float(point),
            ci_lower=float(lo) if pd.notna(lo) else None,
            ci_upper=float(hi) if pd.notna(hi) else None,
            probabilities=probs,
            components={"calibrated": bool(nowcast_result.core_calibrated if system == "inflation_core" else nowcast_result.calibrated),
                        "core_definition": CORE_DEFINITION if system == "inflation_core" else None,
                        "training_policy_id": models.get("training_policy_id"),
                        "model_version": models.get("model_version"),
                        "calendar_policy": nowcast_result.calendar_policy,
                        "target_mode": nowcast_result.target_mode,
                        "next_unpublished_month": (nowcast_result.next_unpublished_month.strftime("%Y-%m") if nowcast_result.next_unpublished_month is not None else None),
                        "horizon": getattr(nowcast_result, "horizon", None),
                        "calibration_horizon": getattr(nowcast_result, "calibration_horizon", None),
                        "basket_coverage": (getattr(nowcast_result, "basket_coverage", {}) or {}).get(
                            "core" if system == "inflation_core" else "headline")},
        )
        sig.save(SIGNALS_DIR / f"{system}.json")
        signals.append(sig)

    return {
        "system": "inflation",
        "date": today_str,
        "result": nowcast_result,
        "news": news,
        "recap": recap,
        "signals": signals,
        "text": report,
        "html": html_report,
        "warnings": list(warnings_list),
        "headline": {
            "target_month": target_period,
            "headline": nowcast_result.headline,
            "headline_ci": (nowcast_result.headline_lower,
                            nowcast_result.headline_upper),
            "core": nowcast_result.core,
            "core_ci": (nowcast_result.core_lower, nowcast_result.core_upper),
            "calibrated": bool(nowcast_result.calibrated),
            "threshold_probs": nowcast_result.threshold_probs,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily inflation nowcast update")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached daily data")
    parser.add_argument("--date", type=str, default=None, help="Run date (YYYY-MM-DD)")
    args = parser.parse_args()

    main(fetch=not args.no_fetch, run_date=args.date)
