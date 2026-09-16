"""
external_loaders.py — Load External Data Sources (ZORI, Manheim)
================================================================
"""

import glob
from pathlib import Path

import pandas as pd

from shared.paths import ROOT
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


def load_zori(macro: pd.DataFrame, *, root: Path = None) -> pd.DataFrame:
    """
    Load the most recent Zillow Observed Rent Index (ZORI) CSV.
    Computes zori_yoy and joins to macro on date index.
    """
    pattern = str((Path(root) if root is not None else ROOT) / "data" / "external" / "zori_*.csv")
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

    # Drop any pre-existing zori columns so the freshly-computed ones win
    # (macro CSV persists zori/zori_yoy; joining without the drop raises a
    # columns-overlap ValueError — same fix as the Manheim loader below).
    macro = macro.drop(columns=["zori", "zori_yoy"], errors="ignore")
    macro = macro.join(zdf[["zori", "zori_yoy"]], how="left")
    return macro


def _load_manheim_level_from_xlsx(*, root: Path = None) -> pd.Series:
    """Read the most recent Manheim xlsx and return a month-start level series.

    Returns an empty Series if no xlsx is found or the schema is broken.
    """
    pattern = str((Path(root) if root is not None else ROOT) / "data" / "external" / "manheim_*.xlsx")
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.Series(dtype=float, name="manheim_level")
    try:
        mdf = pd.read_excel(Path(files[-1]))
    except Exception as e:
        print(f"  WARN: Could not read Manheim xlsx: {e}")
        return pd.Series(dtype=float, name="manheim_level")
    date_col = None
    for c in mdf.columns:
        if mdf[c].dtype == "datetime64[us]" or "date" in str(c).lower():
            date_col = c
            break
    if date_col is None:
        date_col = mdf.columns[0]
    mdf["date"] = pd.to_datetime(mdf[date_col])
    mdf = mdf.set_index("date").sort_index()
    if "Index (1/97 = 100)" not in mdf.columns:
        print("  WARN: Manheim xlsx missing 'Index (1/97 = 100)' column")
        return pd.Series(dtype=float, name="manheim_level")
    return mdf["Index (1/97 = 100)"].resample("MS").last().rename("manheim_level")


def _load_manheim_level_from_auto_csv(*, root: Path = None) -> pd.Series:
    """Read the auto-scrape monthly-appends CSV (full-month rows only).

    Mid-month rows are skipped — they're month-in-progress estimates, not
    settled monthly closes. Returns an empty Series if the CSV is absent.
    """
    csv_path = (Path(root) if root is not None else ROOT) / "data" / "external" / "manheim_monthly_appends.csv"
    if not csv_path.exists():
        return pd.Series(dtype=float, name="manheim_level")
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df[~df["mid_month"]] if "mid_month" in df.columns else df
    if df.empty:
        return pd.Series(dtype=float, name="manheim_level")
    s = df.set_index("date")["index_level"].sort_index()
    return s.resample("MS").last().rename("manheim_level")


def load_manheim(macro: pd.DataFrame, *, root: Path = None) -> pd.DataFrame:
    """
    Load Manheim Used Vehicle Value Index, merging two sources:

      1. The historical xlsx (`data/external/manheim_*.xlsx`) — long history,
         updated when Cox publishes a new master spreadsheet.
      2. The auto-scrape monthly appends (`manheim_monthly_appends.csv`) —
         monthly point values pulled from Cox insights articles by the
         `manheim_fetcher.py` workflow. Fills months past the xlsx tail.

    The xlsx is preferred where both sources cover a month; the CSV extends
    the series forward. YoY is computed once from the merged level series.
    """
    try:
        xlsx_level = _load_manheim_level_from_xlsx() if root is None else _load_manheim_level_from_xlsx(root=root)
        csv_level  = _load_manheim_level_from_auto_csv() if root is None else _load_manheim_level_from_auto_csv(root=root)
        if xlsx_level.empty and csv_level.empty:
            return macro

        # xlsx wins where it has coverage; csv fills the rest.
        merged = xlsx_level.combine_first(csv_level).sort_index()
        if csv_level.size and not xlsx_level.empty:
            added = csv_level.index.difference(xlsx_level.index)
            if len(added):
                print(f"  Manheim: {len(added)} month(s) from auto-scrape "
                      f"({added.min().date()} → {added.max().date()})")

        manheim_yoy = manheim_yoy_from_index(merged).rename("manheim_yoy")
        mdf = manheim_yoy.to_frame()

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
        # (inflation_monthly.csv now persists manheim_yoy; without this the join
        # raises a columns-overlap error that is silently swallowed below).
        macro = macro.drop(columns=["manheim_yoy"], errors="ignore")
        macro = macro.join(mdf[["manheim_yoy"]], how="left")

    except Exception as e:
        print(f"  WARN: Could not load Manheim data: {e}")

    return macro


def load_all_external(macro: pd.DataFrame, *, root: Path = None) -> pd.DataFrame:
    """Load all external data sources and join to macro."""
    # ZORI is retired from automatic loading: no active model consumes it.
    # Keep load_zori available for explicit historical research.
    macro = macro.drop(columns=["zori", "zori_yoy"], errors="ignore")
    macro = load_manheim(macro) if root is None else load_manheim(macro, root=root)
    return macro
