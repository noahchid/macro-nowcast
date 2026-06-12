"""
fred_fetcher.py — Config-Driven FRED Data Pull for GDP Nowcaster
=================================================================
Reads gdp_components.yaml to determine which FRED series to fetch,
pulls everything, and computes transforms.
"""

import os
import warnings
from pathlib import Path

import pandas as pd
import yaml

warnings.filterwarnings("ignore")

from shared.paths import ROOT
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "gdp_components.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _collect_fred_series(config: dict) -> dict[str, str]:
    """
    Walk config to build {col_name: fred_id} for all monthly FRED series.
    Includes component predictors and additional series.
    """
    series = {}

    # Component predictor series
    components = config.get("components", {})
    for comp_key, comp in components.items():
        model = comp.get("model", {})
        for pred in model.get("predictors", []):
            name = pred.get("name", "")
            fred_id = pred.get("fred_id", "")
            if fred_id and not name.startswith("_"):
                series[name] = fred_id

    # Additional FRED series
    additional = config.get("additional_fred_series", {})
    for name, spec in additional.items():
        sid = spec.get("id", "")
        if sid:
            series[name] = sid

    return series


def fetch_all(config: dict = None, observation_start: str = None) -> pd.DataFrame:
    """
    Pull all monthly FRED series defined in the config.
    Returns DataFrame with level columns + YoY/MoM transforms.
    """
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

    # Compute transforms
    from gdp.data.transforms import compute_all_transforms
    df = compute_all_transforms(df)

    return df


def save_macro(df: pd.DataFrame, path: Path = None) -> Path:
    """Save the macro DataFrame to CSV."""
    if path is None:
        path = ROOT / "data" / "processed" / "gdp_monthly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
