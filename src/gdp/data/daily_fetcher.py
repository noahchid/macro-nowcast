"""
daily_fetcher.py — Daily/Weekly FRED Fetcher + Parquet Storage
===============================================================
Fetches high-frequency data for the GDP daily nowcast engine.
Stores in parquet for efficient mixed-frequency access.
"""

import os
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import yaml

warnings.filterwarnings("ignore")

from shared.paths import ROOT
DAILY_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "daily_sources.yaml"
PARQUET_PATH = ROOT / "data" / "processed" / "gdp_daily_hf.parquet"


def load_daily_config() -> dict:
    with open(DAILY_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def fetch_daily_fred(config: dict, lookback_days: int = 400) -> pd.DataFrame:
    """Fetch all daily/weekly FRED series defined in config."""
    from fredapi import Fred
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))

    # Fetch from the configured history_start (long HF history is REQUIRED so the
    # HF adjuster can be fit at refit time — a rolling lookback would leave only a
    # few quarters and silently disable HF in CI). Fall back to a rolling window
    # only if no start is configured.
    meta = config.get("meta", {})
    hist_start = meta.get("history_start") or meta.get("observation_start")
    if hist_start:
        obs_start = str(hist_start)[:10]
    else:
        obs_start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    data = {}

    for section in ("daily_fred", "weekly_fred"):
        series_dict = config.get(section, {})
        for name, spec in series_dict.items():
            sid = spec.get("id", "")
            if not sid:
                continue
            try:
                s = fred.get_series(sid, observation_start=obs_start)
                s = s.dropna()
                data[name] = s
                print(f"  OK: {name} ({sid}) — {len(s)} obs")
            except Exception as e:
                print(f"  WARN: Could not fetch {name} ({sid}): {e}")

    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def load_daily_hf(path: Path = PARQUET_PATH) -> pd.DataFrame:
    """Load existing daily high-frequency data from parquet."""
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def update_daily_hf(new_data: pd.DataFrame, path: Path = PARQUET_PATH) -> pd.DataFrame:
    """Merge new daily data into the parquet store."""
    existing = load_daily_hf(path)
    if existing.empty:
        combined = new_data
    else:
        combined = pd.concat([existing, new_data])
        combined = combined[~combined.index.duplicated(keep="last")]
        combined = combined.sort_index()

    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(path)
    return combined


def compute_daily_transforms(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compute YoY and level transforms for daily series."""
    df = df.copy()
    for section in ("daily_fred", "weekly_fred"):
        series_dict = config.get(section, {})
        for name, spec in series_dict.items():
            transform = spec.get("transform", "level")
            if name not in df.columns:
                continue
            if transform == "yoy":
                yoy_col = f"{name}_yoy"
                if yoy_col not in df.columns:
                    df[yoy_col] = df[name].pct_change(252) * 100
    return df


def get_data_freshness(df: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Return {series_name: last_valid_date} for each column."""
    freshness = {}
    for col in df.columns:
        valid = df[col].dropna()
        if len(valid) > 0:
            freshness[col] = valid.index[-1]
    return freshness
