"""
weekly_fetcher.py — Weekly FRED Fetcher + Parquet Storage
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
PARQUET_PATH = ROOT / "data" / "processed" / "weekly_hf.parquet"


def load_weekly_config() -> dict:
    with open(DAILY_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def fetch_weekly_fred(config: dict, lookback_days: int = 6500) -> pd.DataFrame:
    """Fetch enough history to reconstruct the claims model on a cold cache.

    The previous 800-day window began well after the configured 2022 training
    cutoff, so a cache eviction made a successful refit mathematically
    impossible. ~6500 days covers the configured 2010 training start.
    """
    from fredapi import Fred
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))
    obs_start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    data = {}
    series_dict = config.get("weekly_fred", {})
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


def load_weekly_hf(path: Path = PARQUET_PATH) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def update_weekly_hf(new_data: pd.DataFrame, path: Path = PARQUET_PATH) -> pd.DataFrame:
    existing = load_weekly_hf(path)
    if existing.empty:
        combined = new_data
    else:
        combined = pd.concat([existing, new_data])
        combined = combined[~combined.index.duplicated(keep="last")]
        combined = combined.sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(path)
    return combined


def compute_weekly_transforms(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    df = df.copy()
    from labor.data.transforms import compute_wow, compute_4wk_ma, compute_weekly_yoy
    series_dict = config.get("weekly_fred", {})
    for name in series_dict:
        if name not in df.columns:
            continue
        wow_col = f"{name}_wow"
        ma_col = f"{name}_4wma"
        yoy_col = f"{name}_yoy"
        if wow_col not in df.columns:
            df[wow_col] = compute_wow(df[name])
        if ma_col not in df.columns:
            df[ma_col] = compute_4wk_ma(df[name])
        if yoy_col not in df.columns:
            df[yoy_col] = compute_weekly_yoy(df[name])
    return df


def get_data_freshness(df: pd.DataFrame) -> dict[str, pd.Timestamp]:
    freshness = {}
    for col in df.columns:
        valid = df[col].dropna()
        if len(valid) > 0:
            freshness[col] = valid.index[-1]
    return freshness
