#!/usr/bin/env python3
"""
weekly_update.py — Weekly Claims Model Refit
Usage:
    python src/labor/weekly_update.py
    python src/labor/weekly_update.py --no-fetch
"""
import sys
import warnings
import argparse
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

from shared.paths import ROOT
DATA_PROC = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "src"))


def main(fetch: bool = True):
    print("Weekly Claims Model Refit", flush=True)

    from labor.data.weekly_fetcher import load_weekly_config, fetch_weekly_fred, load_weekly_hf, update_weekly_hf, compute_weekly_transforms
    weekly_config = load_weekly_config()

    if fetch:
        print("Fetching weekly FRED data...", flush=True)
        new_weekly = fetch_weekly_fred(weekly_config)
        weekly_hf = update_weekly_hf(new_weekly) if not new_weekly.empty else load_weekly_hf()
    else:
        weekly_hf = load_weekly_hf()

    if weekly_hf.empty:
        print("ERROR: No weekly data available.")
        sys.exit(1)

    weekly_hf = compute_weekly_transforms(weekly_hf, weekly_config)

    from shared.model_io import load_models, save_models
    models_path = DATA_PROC / "labor_models.pkl"
    if not models_path.exists():
        print("ERROR: No fitted models. Run monthly_update.py first.")
        sys.exit(1)

    bundle = load_models(models_path)
    target_configs = bundle["target_configs"]

    from labor.models.claims_model import ClaimsModel
    from labor.models.model_registry import build_target_configs
    claims_cfg = build_target_configs()["icsa"]
    target_configs["icsa"] = claims_cfg
    claims_model = ClaimsModel(claims_cfg)
    from labor.training import fit_available
    success = fit_available(claims_model, weekly_hf)
    print(f"  Claims refit: {'OK' if success else 'FAILED'}")
    if not success or claims_model.model is None:
        raise RuntimeError(
            "Claims refit failed; preserving the existing labor model bundle")

    bundle["claims_model"] = claims_model
    bundle.setdefault("training_metadata", {})["icsa"] = claims_model.training_metadata

    # Phase 1: refresh calibrators from the OOS error stores
    from labor.nowcast.calibration_store import build_all_calibrators
    from labor.claims_runtime import compatible_calibrators
    calibrators = compatible_calibrators(build_all_calibrators())
    bundle["calibrators"] = calibrators
    if calibrators:
        bundle["calibrators"] = calibrators
        print("Calibrators refreshed: "
              + ", ".join(f"{k} n={v.n_errors()}" for k, v in sorted(calibrators.items())))

    save_models(bundle, models_path)
    from shared.calibration_history import record_refit_version
    record_refit_version('labor', models_path, kind='claims_weekly')
    print(f"Saved updated models to {models_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weekly claims model refit")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached data")
    args = parser.parse_args()
    main(fetch=not args.no_fetch)
