#!/usr/bin/env python3
"""
quarterly_update.py — Quarterly GDP Model Refit (monorepo port)
================================================================
Real work happens after each BEA GDP advance release (~30 days
post-quarter). Refits all bridge models + factor model + Kalman DFM,
computes ensemble weights from the expanding-refit real-time trajectory,
and saves the fitted bundle for daily use.

BEA vintage gate (GDP integration spec): the unified refit runner calls
this on its monthly cadence, but a refit is only "due" when a NEW GDP
vintage has landed. The quarterly frame's max quarter + row count + a hash
of its last row are persisted in the model bundle (`last_gdp_vintage`);
when they are unchanged, the refit short-circuits before model fitting and
keeps the existing bundle. `force=True` bypasses the gate (used by the
standalone-reproduction check and manual refits).

Usage:
    PYTHONPATH=src python3 src/gdp/quarterly_update.py              # full refit
    PYTHONPATH=src python3 src/gdp/quarterly_update.py --no-refresh # cached data
    PYTHONPATH=src python3 src/gdp/quarterly_update.py --no-refresh --force
"""

import sys
import pickle
import hashlib
import warnings
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")

from shared.paths import ROOT, DATA_PROC, REPORTS_DIR as REPORTS


def gdp_vintage(quarterly: pd.DataFrame) -> dict:
    """Deterministic fingerprint of a quarterly GDP frame: max quarter,
    row count, and a hash of the last row (catches in-place revisions of
    the newest quarter as well as new quarters)."""
    last_row = quarterly.sort_index().iloc[-1]
    payload = ",".join(f"{v:.6f}" if isinstance(v, float) and np.isfinite(v)
                       else str(v) for v in last_row.values)
    return {
        "max_quarter": str(quarterly.index.max().date()),
        "n_rows": int(len(quarterly)),
        "last_row_hash": hashlib.md5(payload.encode()).hexdigest(),
    }


def runtime_versions() -> dict:
    """Versions that affect persisted statistical/sklearn model compatibility."""
    import sklearn
    import statsmodels
    return {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
    }



def load_config() -> dict:
    config_path = ROOT / "src" / "gdp" / "config" / "gdp_components.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_component_configs(config: dict):
    from gdp.models.bridge_model import ComponentConfig
    configs = {}
    for key, comp in config.get("components", {}).items():
        configs[key] = ComponentConfig.from_yaml(key, comp)
    return configs


def _fetch_quarterly_gdp(config: dict) -> pd.DataFrame:
    """
    Try BEA API first; fall back to FRED GDP series if BEA is unavailable.
    FRED fallback uses headline GDP + component-level FRED series where available.
    """
    # Try BEA first
    try:
        from gdp.data.bea_fetcher import fetch_gdp_components
        quarterly = fetch_gdp_components(config)
        if not quarterly.empty:
            quarterly.attrs["data_source"] = "BEA NIPA API"
            print("  (source: BEA NIPA API)")
            return quarterly
    except Exception as e:
        print(f"  BEA API unavailable: {e}")

    # Fallback: pull GDP and component proxies from FRED
    print("  Falling back to FRED for quarterly GDP data...")
    import os
    from fredapi import Fred
    from dotenv import load_dotenv
    from gdp.data.transforms import compute_qoq_saar

    load_dotenv(ROOT / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))

    obs_start = config.get("meta", {}).get("observation_start", "2005-01-01")

    # FRED quarterly GDP series — real levels (compute QoQ SAAR)
    LEVEL_SERIES = {
        "gdp_growth": "GDPC1",                        # Real GDP
        "pce_goods_growth": "DGDSRX1Q020SBEA",         # Real PCE goods (chained 2017 $; DGDSRC1 is nominal)
        "pce_services_growth": "PCESVC96",              # Real PCE services
        "nonres_fixed_investment_growth": "PNFIC1",     # Real nonres fixed investment
        "residential_investment_growth": "PRFIC1",      # Real residential fixed investment
        "government_growth": "GCEC1",                   # Real government consumption
    }
    # These are flow/change series — use contribution to GDP growth directly
    CONTRIBUTION_SERIES = {
        # Contributions to percent change in real GDP (pp, annual rate) — the
        # "...RY2Q224SBEA" family. NB: the "...RE1Q156NBEA" family is *Shares of
        # GDP* (a level ~-3pp for net exports), NOT a growth contribution, and
        # using it breaks the component identity by ~2.8pp ex-COVID (this was the
        # CI-quarantine root cause). Verified against the live FRED API 2026-08-06.
        "net_exports_growth": "A019RY2Q224SBEA",        # NX contribution to GDP growth (pp)
        "inventories_growth": "A014RY2Q224SBEA",        # Inventories contribution to GDP growth (pp)
    }

    data = {}
    for col_name, sid in LEVEL_SERIES.items():
        try:
            s = fred.get_series(sid, observation_start=obs_start)
            s = s.resample("QS").last()
            growth = compute_qoq_saar(s)
            data[col_name] = growth
            print(f"  OK: {col_name} ({sid})")
        except Exception as e:
            print(f"  WARN: {col_name} ({sid}): {e}")

    for col_name, sid in CONTRIBUTION_SERIES.items():
        try:
            s = fred.get_series(sid, observation_start=obs_start)
            s = s.resample("QS").last()
            data[col_name] = s  # Already in pp contribution, no transform needed
            print(f"  OK: {col_name} ({sid}) [contribution]")
        except Exception as e:
            print(f"  WARN: {col_name} ({sid}): {e}")

    if not data:
        raise ValueError("Could not fetch GDP data from either BEA or FRED")

    df = pd.DataFrame(data)
    df.index.name = "date"
    df = df.dropna(how="all")
    # Same identity sanity check as the BEA path: weighted components must
    # approximately reproduce headline GDP growth.
    from gdp.data.bea_fetcher import validate_component_identity
    mae = validate_component_identity(df, config)
    print(f"  component identity check OK (ex-COVID MAE {mae:.2f}pp)")
    print(f"  (source: FRED fallback)")
    df.attrs["data_source"] = "FRED fallback"
    return df


def main(refresh: bool = True, macro_df: pd.DataFrame | None = None,
         force: bool = False, as_of=None):
    config = load_config()
    meta = config.get("meta", {})
    # Convert "2015-Q1" style to timestamp
    oos_raw = meta.get("oos_start", "2015-01-01")
    if "Q" in str(oos_raw):
        evaluation_start = str(pd.Period(oos_raw, freq="Q").start_time.date())
    else:
        evaluation_start = oos_raw

    print("=" * 60)
    print(" GDP Nowcaster — Quarterly Model Refit")
    print("=" * 60)

    # --- 1. Fetch data ---
    if macro_df is not None:
        # Pre-fetched by the shared FRED batch (shared/fred.py), already
        # persisted as data/processed/gdp_monthly.csv by the batch fetcher.
        print("\n[1/6] Using monthly data from the shared FRED batch...")
        macro = macro_df
        print(f"  {len(macro)} rows, {len(macro.columns)} columns")
    elif refresh:
        print("\n[1/6] Fetching monthly FRED data...")
        from gdp.data.fred_fetcher import fetch_all, save_macro
        macro = fetch_all(config)
        save_macro(macro)
        print(f"  {len(macro)} rows, {len(macro.columns)} columns")
    else:
        print("\n[1/6] Loading cached monthly data...")
        macro = pd.read_csv(DATA_PROC / "gdp_monthly.csv", index_col="date", parse_dates=True)

    if refresh:
        print("\n[2/6] Fetching quarterly GDP data...")
        quarterly = _fetch_quarterly_gdp(config)
        from gdp.data.bea_fetcher import save_quarterly_gdp
        save_quarterly_gdp(quarterly)
        print(f"  {len(quarterly)} quarters, {len(quarterly.columns)} columns")
    else:
        print("\n[2/6] Loading cached quarterly data...")
        quarterly = pd.read_csv(DATA_PROC / "gdp_quarterly.csv", index_col="date", parse_dates=True)

    from gdp.training import production_training_inputs, training_signature
    training_macro, training_quarterly, training_metadata = production_training_inputs(
        macro, quarterly, config, as_of=as_of)
    train_end = training_metadata["train_end"]
    fit_signature = training_signature(training_metadata, config)

    # --- 1b. BEA vintage gate ---
    # The expensive part above (BEA/FRED fetch) runs regardless; model
    # fitting only happens when the GDP vintage actually changed.
    vintage = gdp_vintage(quarterly)
    models_path = DATA_PROC / "gdp_models.pkl"
    if not force and models_path.exists():
        try:
            with open(models_path, "rb") as f:
                prior_bundle = pickle.load(f)
                prior_vintage = prior_bundle.get("last_gdp_vintage")
                prior_versions = prior_bundle.get("runtime_versions")
                prior_training_signature = prior_bundle.get("training_signature")
        except Exception:
            prior_vintage = None
            prior_versions = None
            prior_training_signature = None
        if (prior_vintage == vintage and prior_versions == runtime_versions()
                and prior_training_signature == fit_signature):
            print(f"\nGDP vintage unchanged (max quarter {vintage['max_quarter']}, "
                  f"{vintage['n_rows']} rows) — refit not due; keeping existing bundle.")
            return False
        if prior_vintage == vintage and prior_versions != runtime_versions():
            print("\nGDP vintage unchanged but model runtime versions changed "
                  "(or were not stamped) — forcing compatibility refit.")

    # A successful refit must have its first-release weighting targets. Bootstrap
    # this cache explicitly rather than silently taking the equal-weight fallback.
    from gdp.data.advance_gdp import ensure_advance_gdp
    advance_frame = ensure_advance_gdp(path=DATA_PROC / "gdp_quarterly_advance.csv",
                                      refresh=refresh, expected_latest=train_end)
    print(f"  Validated {len(advance_frame)} dated first-release GDP outcomes")

    # --- 2. Bridge monthly to quarterly for predictors ---
    print("\n[3/6] Bridging monthly indicators to quarterly...")
    from gdp.data.transforms import bridge_monthly_to_quarterly
    quarterly_predictors = training_macro.resample("QS").mean()
    # Merge with GDP actuals
    from gdp.data.transforms import build_bridge_quarterly
    merged = build_bridge_quarterly(training_macro).join(training_quarterly, how="inner")
    print(f"  {len(merged)} quarters with both indicators and GDP")

    # --- 3. Fit bridge models ---
    print("\n[4/6] Fitting bridge models...")
    component_configs = build_component_configs(config)
    exclude_quarters = meta.get("exclude_quarters", [])
    from gdp.models.bridge_model import BridgeModel
    bridge_models = {}
    for key, cfg in component_configs.items():
        model = BridgeModel(cfg, exclude_quarters=exclude_quarters)
        success = model.fit(merged, train_end=train_end)
        status = "OK" if success else "FAILED"
        fallback = " (fallback AR1)" if model._using_fallback else ""
        print(f"  {cfg.label:40s} {status}{fallback}")
        if success:
            bridge_models[key] = model

    # --- 3b. Fit High-Frequency Adjuster ---
    print("\n[3b/6] Fitting HF component adjuster...")
    hf_adjuster = None
    try:
        daily_hf = pd.read_parquet(DATA_PROC / "gdp_daily_hf.parquet")
        from gdp.data.daily_fetcher import load_daily_config
        daily_config = load_daily_config()
        from gdp.nowcast.hf_adjust import HFAdjuster, build_hf_quarterly, component_feature_map
        daily_training = daily_hf.loc[training_metadata["train_start"]:training_metadata["monthly_through"]]
        hfq = build_hf_quarterly(daily_training, daily_config)
        cmap = component_feature_map(daily_config)
        resids = {k: m.residuals_clean for k, m in bridge_models.items()}
        hf_adjuster = HFAdjuster.from_config(daily_config).fit(
            hfq, resids, cmap, exclude_quarters=exclude_quarters, train_end=train_end)
        for diagnostic in hf_adjuster.fit_diagnostics.values():
            diagnostic['training_provenance'] = 'in_sample_bridge_residuals_completed_quarter_features'
        n_fit = len(hf_adjuster.coefs)
        n_q = 0 if hfq is None or hfq.empty else len(hfq)
        print(f"  Fitted nudges for {n_fit} components (HF history: {n_q} quarters)")
        if n_fit == 0:
            print("  WARN: HF adjuster fit 0 components — HF history too short "
                  "(need >= min_obs quarters). HF will be inactive until the "
                  "gdp_daily_hf.parquet backfills. Check daily_sources history_start.")
    except Exception as e:
        print(f"  WARN: HF adjuster fitting failed: {e}")

    # --- 4. Fit factor model ---
    print("\n[5/6] Fitting factor model...")
    from gdp.models.factor_model import FactorModel
    factor_model = FactorModel(n_factors=3, exclude_quarters=exclude_quarters)
    factor_success = factor_model.fit(
        indicator_panel=quarterly_predictors.loc[:train_end],
        gdp_growth=training_quarterly["gdp_growth"].loc[:train_end],
    )
    if factor_success:
        summary = factor_model.summary()
        print(f"  {summary['n_factors_used']} factors, "
              f"R2={summary.get('r2', 0):.3f}, "
              f"variance explained={summary.get('variance_explained', 0):.1%}")
    else:
        print("  WARN: Factor model fitting failed")

    # --- 5a. Fit Kalman DFM ---
    kalman_cfg = meta.get("kalman_dfm", {})
    kalman_model = None
    kalman_success = False
    if kalman_cfg:
        print("\n[5a/6] Fitting Kalman DFM...")
        import warnings as _w
        from gdp.models.kalman_dfm import KalmanDFM
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            kalman_model = KalmanDFM(
                n_factors=kalman_cfg.get("n_factors", 2),
                factor_orders=kalman_cfg.get("factor_orders", 2),
                indicator_cols=kalman_cfg.get("indicators"),
                exclude_quarters=exclude_quarters,
            )
            kalman_success = kalman_model.fit(
                training_macro, training_quarterly["gdp_growth"],
            )
        if kalman_success:
            summary = kalman_model.summary()
            print(f"  {summary['n_factors']} factors, "
                  f"AIC={summary.get('aic', 0):.0f}, "
                  f"converged={summary.get('converged')}")
        else:
            print("  WARN: Kalman DFM fitting failed")
            kalman_model = None

    # --- 5b. Ensemble weights + conditional interval from EXPANDING-REFIT real-time eval ---
    # The live model is a daily nowcaster. Weighting it on fit-once / quarter-end data
    # mis-ranks the models (over-credits the bridge, penalizes the DFM for stale
    # coefficients). Drive weights from the same expanding-refit, publication-lag-masked
    # trajectory used for validation, so live weights match real-time skill.
    print("\n[5b/6] Computing ensemble weights (expanding-refit real-time eval)...")
    from gdp.models.ensemble import EnsembleCombiner
    ensemble = EnsembleCombiner()
    conditional_scale = None
    covid_labels = {f"{pd.Timestamp(q).year}-Q{(pd.Timestamp(q).month - 1)//3 + 1}"
                    for q in exclude_quarters}
    try:
        from gdp.backtest.nowcast_trajectory import run_trajectory
        from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates
        from gdp.nowcast.calibration import fit_conditional_scale
        advance = load_advance_gdp()
        release_dates = load_advance_release_dates()
        try:
            daily_hf = pd.read_parquet(DATA_PROC / "gdp_daily_hf.parquet")
        except Exception:
            daily_hf = pd.DataFrame()
        from gdp.data.daily_fetcher import load_daily_config as _ldc
        traj = run_trajectory(
            merged, macro, daily_hf, component_configs, config.get("groups", {}),
            advance, release_dates, oos_start=str(evaluation_start), n_boot=50,
            exclude_quarters=exclude_quarters, kalman_config=kalman_cfg,
            use_hf=True, daily_config=_ldc(),
        )
        d = traj[~traj["quarter"].isin(covid_labels)].copy()
        a = d["actual_advance"].values
        mses = {}
        for col in ("bridge", "factor", "kalman"):
            e = (d[col].values - a) ** 2
            e = e[np.isfinite(e)]
            if len(e) >= 8:
                mses[col] = float(np.mean(e))
        ensemble.set_weights_skill(mses, power=1)  # inverse-MSE: balanced blend beats hard concentration (OOS trajectory)
        print(f"  skill weights (real-time): bridge={ensemble.bridge_weight:.2f}, "
              f"factor={ensemble.factor_weight:.2f}, "
              f"kalman={getattr(ensemble, 'kalman_weight', 0.0):.2f}")
        # conditional-interval scale from the trajectory's real-time nowcast errors
        ae, dis = [], []
        for _, r in d.iterrows():
            vals = [v for v in (r["bridge"], r["factor"], r["kalman"]) if pd.notna(v)]
            if pd.notna(r["nowcast"]) and pd.notna(r["actual_advance"]) and len(vals) >= 2:
                ae.append(abs(r["nowcast"] - r["actual_advance"]))
                dis.append(max(vals) - min(vals))
        if len(ae) >= 8:
            conditional_scale = fit_conditional_scale(ae, dis)
            print(f"  conditional interval: a={conditional_scale['a']:.2f} "
                  f"b={conditional_scale['b']:.2f} q90={conditional_scale['q90']:.2f}")
    except Exception as e:
        print(f"  WARN: real-time weighting failed ({e}); using equal weights")
        ensemble.set_weights_skill({}, power=1)

    # --- 5c. Phase 1: OOS-error calibrator (intervals from out-of-sample errors) ---
    # Rebuilt from the latest walk-forward results at every refit and persisted
    # both as JSON (data/processed/oos_error_store.json) and in the model bundle.
    print("\n[5c/6] Rebuilding OOS error store...")
    oos_calibrator_state = None
    try:
        from gdp.nowcast.error_store import rebuild_store
        cal = rebuild_store()
        oos_calibrator_state = cal.to_dict()
        lo, hi = cal.interval(0.0, level=0.90)
        print(f"  {cal.n_total} ex-COVID OOS errors; 90% band around forecast: "
              f"[{lo:+.2f}, {hi:+.2f}]pp")
    except Exception as e:
        print(f"  WARN: OOS error store rebuild failed ({e})")

    # --- 6. Save fitted models ---
    print("\n[6/6] Saving fitted models...")
    from gdp.models.aggregator import GDPAggregator
    groups = config.get("groups", {})
    aggregator = GDPAggregator(component_configs, groups)

    def fitted_sample(model):
        residuals = getattr(model, "residuals", pd.Series(dtype=float)).dropna()
        return {"n": len(residuals),
                "first": str(residuals.index.min().date()) if len(residuals) else None,
                "last": str(residuals.index.max().date()) if len(residuals) else None}
    training_metadata["fitted_samples"] = {key: fitted_sample(model) for key, model in bridge_models.items()}
    training_metadata["fitted_samples"]["factor"] = fitted_sample(factor_model)

    models_bundle = {
        "bridge_models": bridge_models,
        "factor_model": factor_model,
        "kalman_model": kalman_model,
        "ensemble": ensemble,
        "aggregator": aggregator,
        "component_configs": component_configs,
        "config": config,
        "conditional_scale": conditional_scale,
        "oos_calibrator": oos_calibrator_state,
        "hf_adjuster": hf_adjuster.to_dict() if hf_adjuster else None,
        "last_gdp_vintage": vintage,
        "gdp_data_source": quarterly.attrs.get(
            "data_source", "cached quarterly data"),
        "runtime_versions": runtime_versions(),
        "training_metadata": training_metadata,
        "training_signature": fit_signature,
    }
    models_path.parent.mkdir(parents=True, exist_ok=True)
    from shared.model_io import save_models
    save_models(models_bundle, models_path)
    from shared.calibration_history import record_refit_version
    record_refit_version('gdp', models_path, kind='quarterly',
                         metadata={'weight_calibration_provenance': 'retrospective_revised_input_trajectory'})
    print(f"  Saved to {models_path}")
    print(f"  GDP vintage stamped: {vintage['max_quarter']} "
          f"({vintage['n_rows']} rows)")

    print("\n" + "=" * 60)
    print(" Quarterly refit complete.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quarterly GDP model refit")
    parser.add_argument("--no-refresh", action="store_true", help="Use cached data")
    parser.add_argument("--force", action="store_true",
                        help="Refit even when the GDP vintage is unchanged")
    args = parser.parse_args()
    main(refresh=not args.no_refresh, force=args.force)
