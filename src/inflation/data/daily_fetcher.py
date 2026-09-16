"""
daily_fetcher.py — Daily/Weekly FRED Data Pull at Native Frequency
===================================================================
Fetches daily and weekly series from FRED without monthly resampling.
Stores in parquet for efficient mixed-frequency storage.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "daily_sources.yaml"
DEFAULT_PARQUET = ROOT / "data" / "processed" / "inflation_daily_hf.parquet"


def load_daily_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def fetch_daily_fred(config: dict = None, lookback_days: int = 400) -> pd.DataFrame:
    """
    Pull all daily/weekly FRED series at native frequency.
    lookback_days=400 to support YoY computation (365 + buffer).
    Returns DataFrame with DatetimeIndex, one column per series.
    """
    from fredapi import Fred
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))

    if config is None:
        config = load_daily_config()

    obs_start = config.get("meta", {}).get("observation_start", "2024-01-01")

    data = {}

    # Daily FRED series
    for name, spec in config.get("daily_fred", {}).items():
        sid = spec.get("id", "")
        if not sid:
            continue
        try:
            s = fred.get_series(sid, observation_start=obs_start)
            s = s.dropna()
            data[name] = s
            time.sleep(0.3)  # rate-limit courtesy
        except Exception as e:
            print(f"  WARN: Could not fetch daily {name} ({sid}): {e}")

    # Weekly FRED series
    for name, spec in config.get("weekly_fred", {}).items():
        sid = spec.get("id", "")
        if not sid:
            continue
        try:
            s = fred.get_series(sid, observation_start=obs_start)
            s = s.dropna()
            data[name] = s
            time.sleep(0.3)
        except Exception as e:
            print(f"  WARN: Could not fetch weekly {name} ({sid}): {e}")

    # External APIs (EIA gasoline)
    eia_key = os.getenv("EIA_API_KEY")
    if eia_key:
        try:
            from inflation.data.alt_data_stubs import fetch_eia_gasoline_weekly
            eia_df = fetch_eia_gasoline_weekly()
            if not eia_df.empty:
                data["gasoline_retail"] = eia_df["gasoline_retail"]
        except Exception as e:
            print(f"  WARN: Could not fetch EIA gasoline: {e}")

    # BLS retail electricity via FRED (independent of EIA credentials) (monthly, APU000072610)
    try:
        from inflation.data.eia_electricity import fetch_electricity_price, build_yoy_from_levels
        elec_levels = fetch_electricity_price()
        if not elec_levels.empty:
            data["electricity_price"] = elec_levels
            elec_yoy = build_yoy_from_levels(elec_levels).dropna()
            if not elec_yoy.empty:
                data["electricity_price_yoy"] = elec_yoy
    except Exception as e:
        print(f"  WARN: Could not fetch FRED electricity: {e}")
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df.sort_index()

    # Forward-fill monthly electricity series onto daily index so it aligns
    # with the rest of daily_hf. Each month-start value propagates through
    # the month.
    for col in ("electricity_price", "electricity_price_yoy"):
        if col in df.columns:
            # Carry reference dates with values; daily index dates are not new observations.
            source_dates = pd.Series(df.index, index=df.index).where(df[col].notna())
            df[f"{col}_source_date"] = source_dates.ffill()
            df[col] = df[col].ffill()

    return df


def load_daily_hf(path: Path = None) -> pd.DataFrame:
    """Load existing daily HF parquet. Returns empty DataFrame if not found."""
    p = path or DEFAULT_PARQUET
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame()


def update_daily_hf(new_data: pd.DataFrame, path: Path = None) -> pd.DataFrame:
    """
    Merge new_data into existing parquet (upsert on date index).
    Saves updated file and returns combined DataFrame.
    """
    p = path or DEFAULT_PARQUET
    existing = load_daily_hf(p)

    if existing.empty:
        combined = new_data
    else:
        combined = existing.combine_first(new_data)
        # Also overwrite existing values with new data where available
        combined.update(new_data)

    combined = combined.sort_index()
    p.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(p)
    return combined


def compute_daily_transforms(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    For each series, compute the configured transform (yoy, mom, or level).
    YoY: value / value_365_days_ago - 1, using nearest available date.
    """
    if config is None:
        config = load_daily_config()

    df = df.copy()

    all_series = {}
    all_series.update(config.get("daily_fred", {}))
    all_series.update(config.get("weekly_fred", {}))

    for name, spec in all_series.items():
        transform = spec.get("transform", "level")
        if name not in df.columns:
            continue

        if transform == "yoy":
            yoy_col = f"{name}_yoy"
            if yoy_col not in df.columns:
                # Use 365-day lookback for YoY
                df[yoy_col] = _compute_daily_yoy(df[name], days=365)

        elif transform == "mom":
            mom_col = f"{name}_mom"
            if mom_col not in df.columns:
                df[mom_col] = _compute_daily_yoy(df[name], days=30)

    return df


def _compute_daily_yoy(series: pd.Series, days: int = 365) -> pd.Series:
    """
    Compute YoY (or MoM) % change for a daily series.
    Uses shifted values, finding nearest available date within ±5 day window.
    """
    result = pd.Series(np.nan, index=series.index)
    values = series.dropna()

    if len(values) < days:
        return result

    for dt in values.index:
        target_dt = dt - pd.Timedelta(days=days)
        # Find nearest available date within ±5 day window
        mask = (values.index >= target_dt - pd.Timedelta(days=5)) & \
               (values.index <= target_dt + pd.Timedelta(days=5))
        candidates = values[mask]
        if len(candidates) > 0:
            # Pick closest date
            closest_idx = (candidates.index - target_dt).map(abs).argmin()
            base_val = candidates.iloc[closest_idx]
            if base_val != 0:
                result.loc[dt] = (values.loc[dt] / base_val - 1) * 100

    return result


def compute_monthly_from_daily(daily_df: pd.DataFrame, month: pd.Timestamp,
                                series_name: str) -> float:
    """
    Compute the monthly average of a daily series for a given month.
    Used to bridge daily data into the monthly model interface.
    """
    if series_name not in daily_df.columns:
        return np.nan

    month_start = month
    month_end = month + pd.DateOffset(months=1) - pd.Timedelta(days=1)
    mask = (daily_df.index >= month_start) & (daily_df.index <= month_end)
    month_data = daily_df.loc[mask, series_name].dropna()

    if len(month_data) == 0:
        return np.nan

    return float(month_data.mean())


def compute_yoy_from_daily(daily_df: pd.DataFrame, month: pd.Timestamp,
                            series_name: str) -> float:
    """
    Compute YoY % change of a monthly average derived from daily data.
    current_avg = mean(daily[month])
    base_avg = mean(daily[month - 12])
    yoy = (current_avg / base_avg - 1) * 100
    """
    current = compute_monthly_from_daily(daily_df, month, series_name)
    base_month = month - pd.DateOffset(months=12)
    base = compute_monthly_from_daily(daily_df, base_month, series_name)

    if np.isnan(current) or np.isnan(base) or base == 0:
        return np.nan

    return (current / base - 1) * 100


def get_data_freshness(daily_df: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Return {series_name: last_observation_date} for all series."""
    freshness = {}
    for col in daily_df.columns:
        if col.endswith(("_yoy", "_mom", "_source_date")):
            continue
        if col == "electricity_price":
            source = source_observation_date(daily_df, col)
            if source is not None:
                freshness[col] = source
            continue
        last_valid = daily_df[col].last_valid_index()
        if last_valid is not None:
            freshness[col] = pd.Timestamp(last_valid)
    return freshness


def source_observation_date(frame, column):
    """Last retained reference date; legacy forward-filled caches are unknown."""
    key = f"{column}_source_date"
    if key not in frame or column not in frame:
        return None
    dates = pd.to_datetime(frame[key], errors="coerce")
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = np.isfinite(values) & dates.notna() & (dates <= frame.index)
    return pd.Timestamp(dates[valid].max()) if valid.any() else None
