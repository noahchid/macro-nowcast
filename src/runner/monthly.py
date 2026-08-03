"""Unified monthly model refit for all macro systems."""
import argparse
import warnings
from datetime import date

import pandas as pd

warnings.filterwarnings("ignore")

from shared.paths import DATA_PROC
from shared.model_io import save_models


def _run_labor_refit(fetch: bool) -> None:
    from labor.models.model_registry import load_config, build_target_configs
    from labor.data.fred_fetcher import fetch_all, save_macro
    from labor.data.weekly_fetcher import (
        load_weekly_hf,
        compute_weekly_transforms,
        load_weekly_config,
    )
    from labor.data.transforms import compute_all_transforms, compute_monthly_avg
    from labor.interface import monthly_refit as labor_refit

    config = load_config()
    target_configs = build_target_configs(config)

    if fetch:
        macro = fetch_all(config)
        save_macro(macro)
    else:
        macro = pd.read_csv(
            DATA_PROC / "macro_monthly.csv", index_col="date", parse_dates=True
        )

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


def _run_inflation_refit(fetch: bool) -> None:
    from inflation.interface import monthly_refit as inflation_refit
    from inflation.data.fred_fetcher import (
        fetch_all as inflation_fetch,
        save_macro as save_inflation_macro,
    )
    from inflation.data.external_loaders import load_all_external

    inf_path = DATA_PROC / "inflation_monthly.csv"
    if fetch:
        inf_macro = inflation_fetch()
        # External loaders enrich the macro frame in-place/by return value;
        # they do not create a separate external-only DataFrame.
        inf_macro = load_all_external(inf_macro)
    else:
        if not inf_path.exists():
            raise FileNotFoundError(
                f"{inf_path} is missing; run the monthly refit with refresh first"
            )
        inf_macro = pd.read_csv(inf_path, index_col="date", parse_dates=True)

    save_inflation_macro(inf_macro, inf_path)
    inf_bundle = inflation_refit(inf_macro)
    save_models(inf_bundle, DATA_PROC / "inflation_models.pkl")
    fitted = sum(
        model.model is not None for model in inf_bundle.get("items", {}).values()
    )
    total = len(inf_bundle.get("items", {}))
    print(f"  Inflation: {fitted}/{total} items fitted")


def main(fetch: bool = True, run_date: str = None):
    today = pd.Timestamp(run_date or date.today())
    print(f"Monthly Macro Refit — {today.date()}")

    failures = []
    for name, refit in (
        ("labor", _run_labor_refit),
        ("inflation", _run_inflation_refit),
    ):
        print(f"\n[{name}] Refitting {name} models...", flush=True)
        try:
            refit(fetch)
        except Exception as exc:
            print(f"  [{name}] ERROR: {exc}", flush=True)
            failures.append((name, exc))

    if failures:
        failed_names = ", ".join(name for name, _ in failures)
        raise RuntimeError(f"Monthly refit failed for: {failed_names}")

    print(f"\nMonthly refit complete — {today.date()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monthly macro model refit")
    parser.add_argument("--no-refresh", action="store_true", help="Use cached CSV")
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()
    main(fetch=not args.no_refresh, run_date=args.date)
