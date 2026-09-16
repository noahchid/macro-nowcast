"""
eia_electricity.py — Fetch retail electricity price (APU000072610).

Series: BLS US city average price of electricity per kWh, monthly.

Note on naming: although the module is named `eia_electricity`, the underlying
APU000072610 series is published by BLS (not EIA) and is most reliably fetched
via FRED's `fredapi`. The original plan referenced EIA as the source; we keep
the module name for stability with `daily_sources.yaml` references but use FRED
under the hood.
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from shared.paths import ROOT
load_dotenv(ROOT / ".env")

FRED_SERIES_ID = "APU000072610"


def fetch_electricity_price() -> pd.Series:
    """
    BLS US City Average Electricity Price via FRED (LIVE).

    Returns: monthly pd.Series named 'electricity_price' indexed by month-start.
             Empty series on network/API failure.
    """
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY not set in .env")

    try:
        from fredapi import Fred
        fred = Fred(api_key=api_key)
        s = fred.get_series(FRED_SERIES_ID, observation_start="1978-01-01")
    except Exception as e:
        print(f"  WARN: FRED electricity fetch failed: {e}")
        return pd.Series(dtype=float, name="electricity_price")

    if s is None or len(s) == 0:
        print(f"  WARN: FRED returned no data for {FRED_SERIES_ID}")
        return pd.Series(dtype=float, name="electricity_price")

    s = s.rename("electricity_price")
    return s.resample("MS").last()


def build_yoy_from_levels(levels: pd.Series) -> pd.Series:
    """Compute 12-month YoY % change from a monthly levels series."""
    levels = levels.sort_index().asfreq("MS")
    return ((levels / levels.shift(12)) - 1) * 100
