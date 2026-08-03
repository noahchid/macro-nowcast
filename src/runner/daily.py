"""Unified daily macro nowcast — runs all systems in sequence."""
import sys
import warnings
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from shared.paths import ROOT, DATA_PROC, SIGNALS_DIR, REPORTS_DIR


def main(fetch: bool = True, run_date: str = None):
    today = pd.Timestamp(run_date) if run_date else pd.Timestamp(date.today())
    today_str = today.strftime("%Y-%m-%d")
    print(f"Macro Nowcast Daily Update  --  {today_str}", flush=True)

    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    # Each system loads its own cached data for now
    # TODO: unified FRED fetch via shared.fred

    # --- Labor ---
    print("\n[labor] Running labor nowcast...", flush=True)
    try:
        from labor.interface import daily_nowcast as labor_daily
        from labor.data.weekly_fetcher import load_weekly_hf, compute_weekly_transforms, load_weekly_config

        monthly_path = DATA_PROC / "macro_monthly.csv"
        monthly = pd.read_csv(monthly_path, index_col="date", parse_dates=True) if monthly_path.exists() else pd.DataFrame()

        weekly_config = load_weekly_config()
        weekly = load_weekly_hf()
        if weekly is not None and not weekly.empty:
            weekly = compute_weekly_transforms(weekly, weekly_config)

        labor_signals = labor_daily(monthly, weekly, pd.DataFrame(), today)
        for sig in labor_signals:
            sig.save(SIGNALS_DIR / f"{sig.system}.json")
            print(f"  {sig.system}: {sig.point_estimate:.2f}")
    except Exception as e:
        print(f"  [labor] ERROR: {e}")
        labor_signals = []

    # --- Inflation ---
    print("\n[inflation] Running inflation nowcast...", flush=True)
    try:
        from inflation.interface import daily_nowcast as inflation_daily

        inflation_path = DATA_PROC / "inflation_monthly.csv"
        inflation_monthly = (
            pd.read_csv(inflation_path, index_col="date", parse_dates=True)
            if inflation_path.exists()
            else pd.DataFrame()
        )
        inflation_signals = inflation_daily(
            inflation_monthly, pd.DataFrame(), today
        )
        for sig in inflation_signals:
            sig.save(SIGNALS_DIR / f"{sig.system}.json")
            print(f"  {sig.system}: {sig.point_estimate:.2f}")
    except Exception as e:
        print(f"  [inflation] ERROR: {e}")
        inflation_signals = []

    all_signals = labor_signals + inflation_signals
    print(f"\nEmitted {len(all_signals)} signals to {SIGNALS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified daily macro nowcast")
    parser.add_argument("--no-fetch", action="store_true")
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()
    main(fetch=not args.no_fetch, run_date=args.date)
