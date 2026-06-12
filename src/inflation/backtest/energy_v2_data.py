"""
energy_v2_data.py — shared monthly DataFrame assembly for energy_v2 backtests.

Assembles a single monthly DataFrame containing:
  - everything in data/processed/inflation_monthly.csv (incl. oil_wti_yoy, cpi_energy_yoy)
  - nat_gas_yoy, gasoline_retail_yoy  (from FRED daily/weekly history — inflation_daily_hf.parquet
    only covers 2024+, too short for 2010–2022 training)
  - electricity_price_yoy             (from FRED APU000072610 via eia_electricity helper)

Reused by both lag_grid_energy_v2.py (Task 9) and the walkforward (Task 10).
"""
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from shared.paths import ROOT
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "src"))

from inflation.data.eia_electricity import fetch_electricity_price, build_yoy_from_levels  # noqa: E402


MACRO_PATH = ROOT / "data" / "processed" / "inflation_monthly.csv"

# FRED series for historical daily/weekly energy prices (back to ≥2008).
# inflation_daily_hf.parquet only starts 2024-01, so we cannot derive 2010+ YoY from it.
FRED_NAT_GAS = "DHHNGSP"   # Henry Hub spot, daily, from 1997
FRED_GASOLINE = "GASREGW"  # US regular all-formulations retail, weekly, from 1990
FRED_CPI_ENERGY = "CPIENGSL"   # CPI Energy NSA monthly, back to 1957
FRED_OIL_WTI_M = "MCOILWTICO"  # WTI Crude Oil monthly, back to 1986


def _fred_series(series_id: str, start: str = "1996-01-01") -> pd.Series:
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY not set in .env")
    from fredapi import Fred
    fred = Fred(api_key=api_key)
    return fred.get_series(series_id, observation_start=start)


def _monthly_yoy_from_fred(series_id: str, name: str) -> pd.Series:
    """Pull a FRED daily/weekly series, resample to month-start (last value), compute YoY %."""
    raw = _fred_series(series_id)
    monthly = raw.resample("MS").last().dropna()
    yoy = (monthly.pct_change(12) * 100).rename(name)
    return yoy


def build_energy_v2_macro() -> pd.DataFrame:
    """Return augmented monthly DataFrame for energy_v2 modelling."""
    macro = pd.read_csv(MACRO_PATH, index_col="date", parse_dates=True).sort_index()

    # Extend index back so pre-2001 FRED history is preserved (needed for
    # train-window sensitivity tests that start as early as 1997-01).
    extended_idx = pd.date_range("1996-01-01", macro.index.max(), freq="MS")
    macro = macro.reindex(extended_idx)
    macro.index.name = "date"

    # nat_gas_yoy and gasoline_retail_yoy from FRED (long history)
    macro["nat_gas_yoy"] = _monthly_yoy_from_fred(FRED_NAT_GAS, "nat_gas_yoy")
    macro["gasoline_retail_yoy"] = _monthly_yoy_from_fred(FRED_GASOLINE, "gasoline_retail_yoy")

    # electricity_price_yoy via the existing FRED helper
    elec_levels = fetch_electricity_price()
    macro["electricity_price_yoy"] = build_yoy_from_levels(elec_levels)

    # Backfill cpi_energy_yoy and oil_wti_yoy pre-2011 from FRED so that
    # train-window sensitivity (1997/2000 starts) has target + WTI history.
    # Only fill rows where inflation_monthly.csv lacks the value.
    cpi_energy = _fred_series(FRED_CPI_ENERGY, start="1996-01-01")
    cpi_energy_m = cpi_energy.resample("MS").last().dropna()
    cpi_energy_yoy_fred = (cpi_energy_m.pct_change(12) * 100)
    macro["cpi_energy_yoy"] = macro["cpi_energy_yoy"].combine_first(cpi_energy_yoy_fred)

    oil_wti = _fred_series(FRED_OIL_WTI_M, start="1996-01-01")
    oil_wti_m = oil_wti.resample("MS").last().dropna()
    oil_wti_yoy_fred = (oil_wti_m.pct_change(12) * 100)
    macro["oil_wti_yoy"] = macro["oil_wti_yoy"].combine_first(oil_wti_yoy_fred)

    # Freshness summary
    print("energy_v2 macro freshness:")
    for col in [
        "cpi_energy_yoy",
        "oil_wti_yoy",
        "gasoline_retail_yoy",
        "nat_gas_yoy",
        "electricity_price_yoy",
    ]:
        s = macro[col].dropna()
        if len(s):
            print(f"  {col:<24s} last {s.index[-1].date()}  value={s.iloc[-1]:+.2f}")
        else:
            print(f"  {col:<24s} EMPTY")

    return macro


if __name__ == "__main__":
    df = build_energy_v2_macro()
    print(f"\nShape: {df.shape}, index {df.index.min().date()} → {df.index.max().date()}")
