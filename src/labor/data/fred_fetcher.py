"""
fred_fetcher.py — Config-Driven FRED Data Pull for Labor Forecaster
=====================================================================
Reads targets.yaml to determine which monthly FRED series to fetch,
pulls everything, and computes transforms.
"""

import os
import warnings
from pathlib import Path

import pandas as pd
import yaml

warnings.filterwarnings("ignore")

from shared.paths import ROOT, DATA_PROC
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "targets.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _collect_fred_series(config: dict) -> dict[str, str]:
    series = {}
    targets = config.get("targets", {})
    for target_key, target in targets.items():
        fred_id = target.get("fred_id", "")
        if fred_id:
            series[target_key] = fred_id
        for pred in target.get("predictors", []):
            name = pred.get("name", "")
            pred_fred_id = pred.get("fred_id", "")
            source = pred.get("source", "")
            if pred_fred_id and source == "fred":
                series[name] = pred_fred_id
        for pred in target.get("ensemble", {}).get("ridge_extra_predictors", []):
            name = pred.get("name", "")
            pred_fred_id = pred.get("fred_id", "")
            source = pred.get("source", "")
            if pred_fred_id and source == "fred":
                series[name] = pred_fred_id
    return series


def fetch_all(config: dict = None, observation_start: str = None) -> pd.DataFrame:
    from fredapi import Fred
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))
    if config is None:
        config = _load_config()
    if observation_start is None:
        observation_start = config.get("meta", {}).get("observation_start", "2005-01-01")
    monthly_series = _collect_fred_series(config)
    data = {}
    for name, sid in monthly_series.items():
        try:
            s = fred.get_series(sid, observation_start=observation_start)
            s = s.resample("MS").last()
            data[name] = s
            print(f"  OK: {name} ({sid}) — {len(s)} obs")
        except Exception as e:
            print(f"  WARN: Could not fetch {name} ({sid}): {e}")
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df.dropna(how="all")
    from labor.data.transforms import compute_all_transforms
    df = compute_all_transforms(df)
    return df


def save_macro(df: pd.DataFrame, path: Path = None) -> Path:
    if path is None:
        path = ROOT / "data" / "processed" / "macro_monthly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
