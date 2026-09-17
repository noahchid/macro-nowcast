#!/usr/bin/env python3
"""
monthly_update.py — Monthly Model Refit
Usage:
    python src/monthly_update.py
    python src/monthly_update.py --no-refresh
"""
import sys
import warnings
import argparse
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from shared.paths import ROOT
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))


def main(refresh: bool = True, macro_df=None):
    print("Monthly Labor Model Refit", flush=True)

    from labor.models.model_registry import load_config, build_target_configs
    config = load_config()
    target_configs = build_target_configs(config)

    if macro_df is not None:
        # Pre-fetched frame from the shared FRED batch (runner/refit.py)
        from labor.data.fred_fetcher import save_macro
        macro = macro_df
        save_macro(macro)
    elif refresh:
        print("Fetching monthly FRED data...", flush=True)
        from labor.data.fred_fetcher import fetch_all, save_macro
        macro = fetch_all(config)
        save_macro(macro)
    else:
        macro_path = DATA_PROC / "labor_monthly.csv"
        macro = pd.read_csv(macro_path, index_col="date", parse_dates=True)

    from labor.data.weekly_fetcher import (
        load_weekly_hf, compute_weekly_transforms, load_weekly_config,
        fetch_weekly_fred, update_weekly_hf,
    )
    weekly_config = load_weekly_config()
    # A refit must be independently reconstructible regardless of the Actions
    # cache. Previously this only loaded the cache, so the claims model was
    # saved unfitted (NaN forever) whenever the cached weekly parquet lacked
    # pre-train history. Weekly claims are only 3 cheap FRED series, so fetch a
    # deep window every refit (both the monthly and daily --no-refresh paths)
    # and fall back to the cache only if FRED is unreachable.
    print("Fetching weekly claims history...", flush=True)
    try:
        new_weekly = fetch_weekly_fred(weekly_config)
    except Exception as exc:  # transient FRED/network failure
        print(f"  WARN: weekly claims fetch failed ({exc}); using cached parquet")
        new_weekly = pd.DataFrame()
    weekly_hf = (
        update_weekly_hf(new_weekly) if not new_weekly.empty else load_weekly_hf()
    )
    if not weekly_hf.empty:
        weekly_hf = compute_weekly_transforms(weekly_hf, weekly_config)
        from labor.data.transforms import compute_monthly_avg
        if "icsa" in weekly_hf.columns:
            macro["icsa_monthly_avg"] = compute_monthly_avg(weekly_hf["icsa"])
        if "ccsa" in weekly_hf.columns:
            macro["ccsa_monthly_avg"] = compute_monthly_avg(weekly_hf["ccsa"])

    # Re-derive diff-transform targets (NFP) from the stored level column.
    # apply_target_transforms is idempotent: "nfp" is always recomputed as the
    # first difference of "payems_level", so repeated --no-refresh runs on the
    # saved CSV cannot stack additional difference orders.
    from labor.data.fred_fetcher import apply_target_transforms, validate_macro
    macro = apply_target_transforms(macro, config)
    validate_macro(macro)

    # Compute derived transforms (MoM, YoY, 3m avg, etc.)
    from labor.data.transforms import compute_all_transforms
    macro = compute_all_transforms(macro)

    # Re-save macro with bridge columns, diff, and transforms
    from labor.data.fred_fetcher import save_macro
    save_macro(macro)

    from labor.training import fit_available

    print("Fitting claims model...", flush=True)
    from labor.models.claims_model import ClaimsModel
    claims_cfg = target_configs["icsa"]
    claims_model = ClaimsModel(claims_cfg)
    claims_success = False
    if not weekly_hf.empty:
        claims_success = fit_available(claims_model, weekly_hf)
        print(f"  Claims: {'OK' if claims_success else 'FAILED'} "
              f"(fallback={claims_model._using_fallback})")
    else:
        print("  Claims: SKIPPED — no weekly data")

    print("Fitting bridge models...", flush=True)
    from labor.models.bridge_model import BridgeModel
    unemp_cfg = target_configs["unemployment"]
    unemp_model = BridgeModel(unemp_cfg)
    unemp_success = fit_available(unemp_model, macro)
    print(f"  Unemployment: {'OK' if unemp_success else 'FAILED'} "
          f"(fallback={unemp_model._using_fallback})")

    from labor.models.ensemble_model import EnsembleNFPModel
    nfp_cfg = target_configs["nfp"]
    nfp_model = EnsembleNFPModel(nfp_cfg)
    # Dated observed errors survive refitting; anonymous old backtest queues do not.
    previous_path = DATA_PROC / "labor_models.pkl"
    if previous_path.exists():
        from shared.model_io import load_models
        try:
            previous = load_models(previous_path).get("nfp_model")
            nfp_model.learning_history = getattr(previous, "learning_history", [])
        except Exception:
            print("  WARN: prior model history unreadable; rebuilding from forecast receipts")
    from labor.ensemble_history import refresh_history
    learning_status = refresh_history(nfp_model, pd.Timestamp.now(tz="America/New_York"))
    print(f"  NFP learning history: {learning_status}")
    nfp_success = fit_available(nfp_model, macro)
    print(f"  NFP Ensemble: {'OK' if nfp_success else 'FAILED'}")
    failed = [
        name for name, ok in (
            ("claims", claims_success),
            ("unemployment", unemp_success),
            ("nfp", nfp_success),
        ) if not ok
    ]
    # Claims depends on external weekly data; a transient outage must not abort
    # the whole macro run (and thus the email). The daily nowcast self-heals an
    # unfitted claims model from fresh weekly data, and the post-email signal
    # check reddens the job if claims is still non-finite. The monthly bridge
    # models, by contrast, are core and fatal if they fail.
    core_failed = [
        name for name, ok in (
            ("unemployment", unemp_success),
            ("nfp", nfp_success),
        ) if not ok
    ]
    if not claims_success:
        print("  WARN: claims model unfitted after refit; the daily nowcast "
              "will retry from fresh weekly data.", flush=True)
    if core_failed:
        raise RuntimeError(
            "Labor refit produced unfitted core model(s): "
            + ", ".join(core_failed)
        )
    s = nfp_model.summary()
    print(f"    OLS features: {s['ols']['features']}")
    print(f"    Ridge features: {s['ridge']['features']}")
    print(f"    Weights: OLS={s['weights']['ols']:.2f}, Ridge={s['weights']['ridge']:.2f}")

    # Phase 1: refresh calibrators (intervals/probabilities from
    # out-of-sample walk-forward errors) and persist them with the models.
    from labor.nowcast.calibration_store import build_all_calibrators
    from labor.claims_runtime import compatible_calibrators
    calibrators = compatible_calibrators(build_all_calibrators())
    if calibrators:
        print("Calibrators (OOS error stores): "
              + ", ".join(f"{k} n={v.n_errors()}" for k, v in sorted(calibrators.items())))
    else:
        print("Calibrators: no OOS error stores found — run "
              "src/backtest/walk_forward.py to seed them.")

    from shared.model_io import save_models
    bundle = {"claims_model": claims_model, "unemployment_model": unemp_model,
              "nfp_model": nfp_model, "target_configs": target_configs, "config": config,
              "calibrators": calibrators,
              "training_metadata": {key: getattr(model, "training_metadata", {}) for key, model in
                                    (("icsa", claims_model), ("unemployment", unemp_model), ("nfp", nfp_model))}}
    save_models(bundle, DATA_PROC / "labor_models.pkl")
    from shared.calibration_history import record_refit_version
    record_refit_version('labor', DATA_PROC / 'labor_models.pkl', kind='monthly',
                         metadata={'claims_fit_succeeded': bool(claims_success)})
    print(f"\nSaved fitted models to {DATA_PROC / 'labor_models.pkl'}")

    for model in [claims_model, unemp_model]:
        s = model.summary()
        print(f"\n  {s['label']}: R2={s.get('r2', 'N/A')}, features={s['features']}, residuals={s['n_residuals']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monthly labor model refit")
    parser.add_argument("--no-refresh", action="store_true", help="Use cached CSV")
    args = parser.parse_args()
    main(refresh=not args.no_refresh)
