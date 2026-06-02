"""
external_loaders.py — Load External Data Sources (ZORI, Manheim)
================================================================
"""

import glob
from pathlib import Path

import pandas as pd

from shared.paths import ROOT, DATA_PROC


MANHEIM_STALE_THRESHOLD_MONTHS = 2  # >2 months stale -> force AR(1) fallback


def manheim_yoy_from_index(index_level: pd.Series) -> pd.Series:
    """YoY % of the Manheim index, computed directly from the level series.
    Deterministic — no scaling heuristics."""
    return (index_level / index_level.shift(12) - 1) * 100


def manheim_staleness(last_data_month: pd.Timestamp,
                      run_date: pd.Timestamp = None) -> tuple[int, bool]:
    """Return (age_in_months, is_stale) for the Manheim data.
    is_stale is True when age exceeds MANHEIM_STALE_THRESHOLD_MONTHS."""
    run_date = run_date or pd.Timestamp.today()
    age = (run_date.year - last_data_month.year) * 12 + (run_date.month - last_data_month.month)
    return age, age > MANHEIM_STALE_THRESHOLD_MONTHS


def load_zori(macro: pd.DataFrame) -> pd.DataFrame:
    """
    Load the most recent Zillow Observed Rent Index (ZORI) CSV.
    Computes zori_yoy and joins to macro on date index.
    """
    pattern = str(ROOT / "data" / "external" / "zori_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        return macro

    zori_path = Path(files[-1])  # most recent file
    zraw = pd.read_csv(zori_path)
    us_row = zraw[zraw["RegionType"] == "country"].iloc[0]
    date_cols = [c for c in zraw.columns if c[:4].isdigit()]
    zts = pd.Series(
        us_row[date_cols].values.astype(float),
        index=pd.to_datetime(date_cols).to_period("M").to_timestamp(),
        name="zori",
    )
    zdf = pd.DataFrame({"zori": zts})
    zdf["zori_yoy"] = zdf["zori"].pct_change(12) * 100

    macro = macro.join(zdf[["zori", "zori_yoy"]], how="left")
    return macro


def load_manheim(macro: pd.DataFrame) -> pd.DataFrame:
    """
    Load the most recent Manheim Used Vehicle Value Index.
    The xlsx has columns: Unnamed: 0 (date), Index (1/97 = 100),
    Index % YoY, and several other price/index columns.
    """
    pattern = str(ROOT / "data" / "external" / "manheim_*.xlsx")
    files = sorted(glob.glob(pattern))
    if not files:
        return macro

    manheim_path = Path(files[-1])
    try:
        mdf = pd.read_excel(manheim_path)

        # Find the date column (first datetime column)
        date_col = None
        for c in mdf.columns:
            if mdf[c].dtype == "datetime64[us]" or "date" in c.lower():
                date_col = c
                break
        if date_col is None:
            # First column is often unnamed date
            date_col = mdf.columns[0]

        mdf["date"] = pd.to_datetime(mdf[date_col])
        mdf = mdf.set_index("date").sort_index()

        if "Index (1/97 = 100)" in mdf.columns:
            mdf["manheim_yoy"] = manheim_yoy_from_index(mdf["Index (1/97 = 100)"])
        else:
            print("  WARN: Manheim file missing 'Index (1/97 = 100)' level column")
            return macro

        # Resample to month-start and join
        mdf = mdf[["manheim_yoy"]].resample("MS").last()

        # Report staleness of the Manheim data so the monthly-update log is honest.
        last_valid = mdf["manheim_yoy"].dropna()
        if not last_valid.empty:
            last_month = last_valid.index[-1]
            age, stale = manheim_staleness(last_month)
            if stale:
                print(f"  WARN: Manheim data {age} months stale "
                      f"(>{MANHEIM_STALE_THRESHOLD_MONTHS}) — "
                      f"used_vehicles will use AR(1) fallback")
            else:
                print(f"  Manheim data: {age} month(s) old")

        # Drop any pre-existing manheim_yoy so the freshly-computed column wins
        # (macro_monthly.csv now persists manheim_yoy; without this the join
        # raises a columns-overlap error that is silently swallowed below).
        macro = macro.drop(columns=["manheim_yoy"], errors="ignore")
        macro = macro.join(mdf[["manheim_yoy"]], how="left")

    except Exception as e:
        print(f"  WARN: Could not load Manheim data: {e}")

    return macro


def load_all_external(macro: pd.DataFrame) -> pd.DataFrame:
    """Load all external data sources and join to macro."""
    macro = load_zori(macro)
    macro = load_manheim(macro)
    return macro
