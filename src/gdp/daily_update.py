#!/usr/bin/env python3
"""
daily_update.py — Daily GDP Nowcast Update (monorepo port)
===========================================================
Pulls latest daily/weekly FRED data, recomputes the current-quarter GDP
nowcast, produces news decomposition and reports.

Does NOT refit models — uses fitted models from the quarterly refit.

`main()` returns a structured result dict so the unified runner
(src/runner/daily.py) can build the combined macro report. Per the GDP
integration spec the yesterday-nowcast history I/O is OWNED BY THE CALLER:
the runner loads yesterday's row, passes it via `yesterday=`, and persists
the returned `today_nowcast` dict. Invoked as a CLI, this module does both
itself (standalone behavior preserved). `seed` is threaded into the engine
bootstrap so the signal is reproducible (default 42, the standalone value).

Usage:
    PYTHONPATH=src python3 src/gdp/daily_update.py            # full update
    PYTHONPATH=src python3 src/gdp/daily_update.py --no-fetch # cached data
    PYTHONPATH=src python3 src/gdp/daily_update.py --date 2026-06-11
"""

import sys
import pickle
import warnings
import argparse
import math
from datetime import date

import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from shared.paths import DATA_PROC, REPORTS_DIR as REPORTS, SIGNALS_DIR

# Warn when the newest daily/weekly observation is older than this.
STALE_DAILY_DAYS = 14

# Sentinel: "load yesterday's nowcast from the history CSV myself" (CLI path).
_LOAD = object()


def select_interval(current, candidate):
    """Use a candidate only when both ordered bounds are finite."""
    try:
        lower, upper = candidate
        if math.isfinite(lower) and math.isfinite(upper) and lower <= upper:
            return (float(lower), float(upper)), True
    except (TypeError, ValueError):
        pass
    return current, False


def main(fetch: bool = True, run_date: str = None, yesterday=_LOAD,
         seed: int = 42, persist_history: bool = True,
         yesterday_attribution=_LOAD) -> dict:
    today = pd.Timestamp(run_date) if run_date else pd.Timestamp(date.today())
    today_str = today.strftime("%Y-%m-%d")
    REPORTS.mkdir(parents=True, exist_ok=True)
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Daily GDP Nowcast  --  {today_str}", flush=True)

    # --- 1. Load fitted models ---
    models_path = DATA_PROC / "gdp_models.pkl"
    if not models_path.exists():
        print("ERROR: No fitted models. Run quarterly_update.py first.")
        sys.exit(1)

    print("Loading fitted models...", flush=True)
    with open(models_path, "rb") as f:
        bundle = pickle.load(f)

    bridge_models = bundle["bridge_models"]
    factor_model = bundle["factor_model"]
    kalman_model = bundle.get("kalman_model")  # None for old pickles
    ensemble = bundle["ensemble"]
    aggregator = bundle["aggregator"]
    component_configs = bundle["component_configs"]
    config = bundle["config"]
    from gdp.data.source_contracts import require_current_source_contract
    require_current_source_contract(config)
    hf_adjuster = None
    hf_state = bundle.get("hf_adjuster")
    if hf_state:
        try:
            from gdp.nowcast.hf_adjust import HFAdjuster
            hf_adjuster = HFAdjuster.from_dict(hf_state)
        except Exception as e:
            print(f"WARN: HF adjuster unavailable ({e})")

    # --- 2. Load data ---
    print("Loading data...", flush=True)
    macro_path = DATA_PROC / "gdp_monthly.csv"
    quarterly_path = DATA_PROC / "gdp_quarterly.csv"
    if not macro_path.exists() or not quarterly_path.exists():
        print("ERROR: Missing data files. Run quarterly_update.py first.")
        sys.exit(1)

    from gdp.data.fred_fetcher import prepare_gdp_inputs
    macro = prepare_gdp_inputs(pd.read_csv(macro_path, index_col="date", parse_dates=True), config, compute_monthly=False)
    quarterly = pd.read_csv(quarterly_path, index_col="date", parse_dates=True)

    # Merge for bridge models
    from gdp.data.transforms import merge_bridge_inputs
    merged = merge_bridge_inputs(macro, quarterly)

    # --- 3. Fetch daily data ---
    from gdp.data.daily_fetcher import (
        load_daily_config, fetch_daily_fred,
        load_daily_hf, update_daily_hf,
        compute_daily_transforms, get_data_freshness,
    )
    daily_config = load_daily_config()

    if fetch:
        print("Fetching daily FRED data...", flush=True)
        new_daily = fetch_daily_fred(daily_config)
        daily_hf = update_daily_hf(new_daily) if not new_daily.empty else load_daily_hf()
    else:
        daily_hf = load_daily_hf()

    if not daily_hf.empty:
        daily_hf = compute_daily_transforms(daily_hf, daily_config)

    # --- 3b. Data-freshness warnings ---
    warnings_list = []
    gdp_source = bundle.get("gdp_data_source", "unknown")
    if gdp_source == "FRED fallback":
        warnings_list.append(
            "gdp: quarterly targets sourced from validated FRED fallback "
            "(BEA API was unavailable at refit)")
    if daily_hf.empty:
        warnings_list.append("gdp: no daily/weekly high-frequency data available")
    else:
        age = (today - daily_hf.index.max()).days
        if age > STALE_DAILY_DAYS:
            warnings_list.append(
                f"gdp: daily high-frequency data is {age} days old "
                f"(last obs {daily_hf.index.max().date()})")
    for w in warnings_list:
        print(f"  WARNING: {w}", flush=True)

    # --- 4. Run nowcast ---
    print("Computing nowcast...", flush=True)
    from gdp.nowcast.daily_engine import DailyNowcastEngine
    engine = DailyNowcastEngine(
        bridge_models, factor_model, ensemble, aggregator, daily_config,
        kalman_model=kalman_model, hf_adjuster=hf_adjuster,
    )
    from shared.forecast_archive import archive_signal, snapshot_files
    from shared.paths import ROOT
    archive_snapshots = snapshot_files({
        "model": models_path, "refit_receipt": DATA_PROC / "refit_versions/gdp.json", "monthly": macro_path, "quarterly": quarterly_path,
        "daily": DATA_PROC / "gdp_daily_hf.parquet",
        "calibration": DATA_PROC / "gdp_oos_error_store.json",
        "conditional_state": DATA_PROC / "gdp_cond_state.json",
        "daily_config": ROOT / "src/gdp/config/daily_sources.yaml",
        "component_config": ROOT / "src/gdp/config/gdp_components.yaml",
    })
    result = engine.compute_nowcast(merged, macro, daily_hf, today, seed=seed)
    warnings_list.extend(getattr(result, "degradations", []))
    if hf_adjuster is not None:
        clip = getattr(hf_adjuster, "clip_pp", None)
        if clip:
            saturated = [
                key for key, value in getattr(result, "hf_adjustments", {}).items()
                if abs(abs(value) - clip) < 1e-9
            ]
            if saturated:
                details = []
                for key in sorted(saturated):
                    diagnostic = getattr(result, "hf_diagnostics", {}).get(key, {})
                    raw = diagnostic.get("raw")
                    features = diagnostic.get("feature_contributions", {})
                    if raw is not None and features:
                        driver = max(features, key=lambda name: abs(features[name]))
                        details.append(f"{key} (raw {raw:+.2f}, applied "
                                       f"{result.hf_adjustments[key]:+.2f}; largest driver {driver})")
                    else:
                        details.append(key)
                warnings_list.append(
                    "gdp: HF adjustment reached its safety cap for "
                    + ", ".join(details)
                    + " — component growth/contribution points; inspect HF diagnostics")

    interval_source = "bootstrap"
    # --- 4b. Conditional interval: confident baseline, widen on model disagreement ---
    # Disagreement is EWMA-smoothed (causal) so a single release that splits the models
    # ramps the band over days instead of whipsawing it. State persists across runs.
    conditional_state_used = None
    conditional_scale = bundle.get("conditional_scale")
    if conditional_scale:
        from gdp.nowcast.calibration import conditional_band
        vals = [v for v in (result.bridge_headline, result.factor_headline,
                            result.kalman_headline) if v is not None and pd.notna(v)]
        if len(vals) >= 2:
            raw_dis = max(vals) - min(vals)
            state_path = DATA_PROC / "gdp_cond_state.json"
            from shared.calibration_state import update_disagreement
            ewma, conditional_state_used = update_disagreement(
                state_path, raw_dis, today, model_version=archive_snapshots['model'].get('sha256'),
                target=result.target_quarter)
            bw = conditional_band(ewma, conditional_scale)
            bounds, accepted = select_interval(
                (result.ci_lower, result.ci_upper),
                (result.ensemble_headline - bw, result.ensemble_headline + bw))
            if accepted:
                result.ci_lower, result.ci_upper = bounds
                interval_source = "conditional_disagreement"

    # --- 4c. Phase 1: headline 90% CI from OUT-OF-SAMPLE walk-forward errors ---
    # Split-conformal interval from the ex-COVID walk-forward error store
    # (validated in results/backtest/calibration_validation.md; takes precedence
    # over both the bootstrap CI and the conditional band for the headline).
    interval_label = None
    oos_cal = None
    try:
        from gdp.nowcast.error_store import OOSCalibrator
        from gdp.nowcast.error_store import load_calibrator
        state = bundle.get("oos_calibrator")
        oos_cal = OOSCalibrator.from_dict(state) if state else load_calibrator()
    except Exception as e:
        print(f"WARN: OOS calibrator unavailable ({e}); keeping bootstrap CI")
    if oos_cal is not None and pd.notna(result.ensemble_headline):
        bounds, accepted = select_interval(
            (result.ci_lower, result.ci_upper),
            oos_cal.interval(result.ensemble_headline, level=0.90))
        if accepted:
            result.ci_lower, result.ci_upper = bounds
            interval_label = "intervals from out-of-sample errors"
            interval_source = "pooled_oos_errors"
        else:
            warnings_list.append("gdp: invalid OOS interval; retained available fallback interval")

    # --- 5. Threshold probabilities ---
    # Probabilities stay bootstrap-based: the Phase 1 validation gate
    # (results/backtest/calibration_validation.md, decision "keep") showed
    # neither the OOS-error scheme nor the Platt layer beats the raw bootstrap
    # Brier at every threshold on the recent window. Revisit at quarterly refit.
    from gdp.nowcast.probability import compute_threshold_probs
    if result.headline_samples is not None:
        result.probabilities = compute_threshold_probs(result.headline_samples)

    # --- 6. News decomposition ---
    # `yesterday` is the caller's responsibility in the runner path (history
    # I/O owned by the runner per the integration spec); the CLI path loads it
    # here exactly as the standalone repo did.
    from gdp.nowcast.news_decomposition import (
        compute_news_items, format_news, save_nowcast, load_yesterday_nowcast,
    )
    if yesterday is _LOAD:
        yesterday = load_yesterday_nowcast(DATA_PROC / "gdp_daily_nowcast_history.csv")
    yesterday_fcs = {k: v for k, v in (yesterday or {}).items()
                     if k not in ("date", "headline")} if yesterday else {}
    # Contribution-unit components (inventories, net exports) enter the
    # headline additively in pp, so their news weight is 1.0.
    weights = {k: (1.0 if c.is_contribution else c.weight)
               for k, c in component_configs.items()}
    news = compute_news_items(result.component_forecasts, yesterday_fcs, weights)
    headline_change = (
        result.ensemble_headline - yesterday.get("headline", result.ensemble_headline)
        if yesterday else 0.0
    )

    # --- 7. Save outputs ---
    # The state the caller persists to the nowcast history (and passes back
    # as `yesterday` on the next run).
    today_nowcast = {"date": today_str, "headline": result.ensemble_headline,
                     **result.component_forecasts}
    if persist_history:
        save_nowcast(
            result.component_forecasts,
            result.ensemble_headline,
            today_str,
            path=DATA_PROC / "gdp_daily_nowcast.csv",
            history_path=DATA_PROC / "gdp_daily_nowcast_history.csv",
        )

    # --- 7b. GDP components view (attribution of today's bridge change) ---
    # Never raises: a failure degrades to components_view=None.
    attribution_state = None
    components_view = None
    try:
        from gdp.nowcast.attribution import (
            build_attribution_state, safe_attribute_day, build_components_view,
            load_previous_attribution_state,
        )
        from gdp.nowcast.display_config import load_display_config
        display = load_display_config()
        if yesterday_attribution is _LOAD:
            yesterday_attribution = load_previous_attribution_state(
                DATA_PROC / "gdp_attribution_state.json", today_str)
        hf_for_state = daily_hf if (daily_hf is not None and not daily_hf.empty) else None
        if hf_for_state is not None and not isinstance(hf_for_state.index, pd.DatetimeIndex):
            hf_for_state = hf_for_state.copy()
            hf_for_state.index = pd.to_datetime(hf_for_state.index)
        state = build_attribution_state(
            result, component_configs, display, macro, hf_for_state, today_str)
        daily_hf_mapped = {
            v["daily_series"]
            for v in ((daily_config or {}).get("predictor_component_map") or {}).values()
            if "daily_series" in v}
        attribution, attr_warning = safe_attribute_day(
            state, yesterday_attribution, component_configs, display)
        if attr_warning:
            warnings_list.append(attr_warning)
            print(f"  WARNING: {attr_warning}", flush=True)
        components_view = build_components_view(
            result, component_configs, display, macro, attribution,
            headline_change if yesterday else None, daily_hf_mapped)
        attribution_state = state
    except Exception as e:
        components_view = None
        attribution_state = None
        msg = f"GDP components view unavailable: {e}"
        warnings_list.append(msg)
        print(f"  WARNING: {msg}", flush=True)

    # --- 8. MacroSignal ---
    from shared.signal import MacroSignal
    signal = MacroSignal(
        schema_version="1.0",
        system="gdp",
        date=today_str,
        target_period=result.target_quarter,
        point_estimate=result.ensemble_headline,
        ci_lower=result.ci_lower,
        ci_upper=result.ci_upper,
        probabilities=result.probabilities,
        news=[{"component": n.component, "change": n.change, "contribution": n.contribution}
              for n in news],
        components=result.component_forecasts,
    )
    signal.save(SIGNALS_DIR / "gdp.json")
    from gdp.data.transforms import bridge_release_audit
    archive_signal(signal, snapshots=archive_snapshots,
                   runtime={"seed": seed, "conditional_state_used": conditional_state_used,
                            "uncertainty": {"interval_source": interval_source, "interval_level": 0.90,
                                            "probability_source": "bootstrap" if result.probabilities else "unavailable", "horizon_calibrated": False},
                            "hf_diagnostics": getattr(result, "hf_diagnostics", {}),
                            "input_alignment": getattr(result, "input_alignment", {}),
                            "ensemble_audit": getattr(result, "ensemble_audit", {}),
                            "release_fallbacks": getattr(result, "release_fallbacks", {}),
                            "available_release_proxies": bridge_release_audit(macro, today)})

    # --- 9. Generate report ---
    from gdp.nowcast.report import format_daily_report, format_html_report
    report = format_daily_report(
        headline=result.ensemble_headline,
        bridge_forecast=result.bridge_headline,
        factor_forecast=result.factor_headline,
        ci_lower=result.ci_lower,
        ci_upper=result.ci_upper,
        headline_change=headline_change,
        target_quarter=result.target_quarter,
        component_forecasts=result.component_forecasts,
        component_configs={k: {"label": c.label, "weight": c.weight}
                          for k, c in component_configs.items()},
        news=news,
        probabilities=result.probabilities,
        freshness=result.freshness,
        run_date=today_str,
        kalman_forecast=result.kalman_headline,
        interval_label=interval_label,
    )
    print(report)

    report_path = REPORTS / f"{today_str}_gdp_nowcast.txt"
    report_path.write_text(report)

    html = format_html_report(
        headline=result.ensemble_headline,
        ci_lower=result.ci_lower,
        ci_upper=result.ci_upper,
        interval_label=interval_label,
        target_quarter=result.target_quarter,
        component_forecasts=result.component_forecasts,
        component_configs={k: {"label": c.label, "weight": c.weight}
                          for k, c in component_configs.items()},
        probabilities=result.probabilities,
        run_date=today_str,
    )
    html_path = REPORTS / f"{today_str}_gdp_nowcast.html"
    html_path.write_text(html)

    print(f"\nSaved: {report_path}")
    print(f"Saved: {html_path}")
    print(f"Saved: {SIGNALS_DIR / 'gdp.json'}")

    return {
        "system": "gdp",
        "date": today_str,
        "signals": [signal],
        "text": report,
        "html": html,
        "warnings": warnings_list,
        "result": result,
        "news": news,
        "today_nowcast": today_nowcast,
        "attribution_state": attribution_state,
        "components_view": components_view,
        "headline": {
            "change": headline_change if yesterday else None,
            "target_quarter": result.target_quarter,
            "nowcast": result.ensemble_headline,
            "nowcast_ci": (result.ci_lower, result.ci_upper),
            "bridge": result.bridge_headline,
            "factor": result.factor_headline,
            "kalman": result.kalman_headline,
            "calibrated": interval_label is not None,
            "prob_lt_0": (result.probabilities or {}).get("lt_0"),
            "prob_gt_2": (result.probabilities or {}).get("gt_2"),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily GDP nowcast update")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached daily data")
    parser.add_argument("--date", type=str, default=None, help="Run date (YYYY-MM-DD)")
    args = parser.parse_args()
    main(fetch=not args.no_fetch, run_date=args.date)
