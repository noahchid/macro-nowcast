"""Unified monthly model refit for all macro systems."""
import argparse
import warnings
from datetime import date

import pandas as pd

warnings.filterwarnings("ignore")

from shared.paths import ROOT, DATA_PROC
from shared.model_io import save_models


def main(fetch: bool = True, run_date: str = None):
    today = pd.Timestamp(run_date or date.today())
    print(f"Monthly Macro Refit — {today.date()}")

    # --- Labor ---
    print("\n[labor] Refitting labor models...", flush=True)
    try:
        from labor.models.model_registry import load_config, build_target_configs
        from labor.data.fred_fetcher import fetch_all, save_macro
        from labor.data.weekly_fetcher import load_weekly_hf, compute_weekly_transforms, load_weekly_config
        from labor.data.transforms import compute_all_transforms, compute_monthly_avg
        from labor.interface import monthly_refit as labor_refit

        config = load_config()
        target_configs = build_target_configs(config)

        if fetch:
            macro = fetch_all(config)
            save_macro(macro)
        else:
            macro = pd.read_csv(DATA_PROC / "macro_monthly.csv", index_col="date", parse_dates=True)

        # Bridge columns
        weekly_config = load_weekly_config()
        weekly = load_weekly_hf()
        if weekly is not None and not weekly.empty:
            weekly = compute_weekly_transforms(weekly, weekly_config)
            if "icsa" in weekly.columns:
                macro["icsa_monthly_avg"] = compute_monthly_avg(weekly["icsa"])
            if "ccsa" in weekly.columns:
                macro["ccsa_monthly_avg"] = compute_monthly_avg(weekly["ccsa"])

        # NFP diff transform
        nfp_cfg = target_configs.get("nfp")
        if nfp_cfg and nfp_cfg.transform == "diff" and "nfp" in macro.columns:
            macro["payems"] = macro["nfp"].copy()
            macro["nfp"] = macro["payems"].diff(1)

        macro = compute_all_transforms(macro)
        save_macro(macro)

        bundle = labor_refit(macro, weekly, target_configs)
        save_models(bundle, DATA_PROC / "fitted_models.pkl")
        print(f"  Labor: {len(bundle)} models fitted")
    except Exception as e:
        print(f"  [labor] ERROR: {e}")

    # --- Inflation ---
    print("\n[inflation] Refitting inflation models...", flush=True)
    try:
        from inflation.interface import monthly_refit as inflation_refit
        from inflation.data.fred_fetcher import fetch_all as inflation_fetch
        from inflation.data.external_loaders import load_all_external

        if fetch:
            inf_macro = inflation_fetch()
        else:
            inf_path = DATA_PROC / "inflation_monthly.csv"
            inf_macro = pd.read_csv(inf_path, index_col="date", parse_dates=True) if inf_path.exists() else pd.DataFrame()

        external = load_all_external() if fetch else None
        inf_bundle = inflation_refit(inf_macro, external)
        save_models(inf_bundle, DATA_PROC / "inflation_models.pkl")
        print(f"  Inflation: {len(inf_bundle)} items fitted")
    except Exception as e:
        print(f"  [inflation] ERROR: {e}")

    print(f"\nMonthly refit complete — {today.date()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monthly macro model refit")
    parser.add_argument("--no-refresh", action="store_true", help="Use cached CSV")
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()
    main(fetch=not args.no_refresh, run_date=args.date)
