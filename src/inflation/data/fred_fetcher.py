"""
fred_fetcher.py — Config-Driven FRED Data Pull
================================================
Reads cpi_items.yaml to determine which FRED series to fetch,
then pulls everything and computes YoY/MoM transforms.
"""

import os
import warnings
from pathlib import Path

import pandas as pd
import yaml

warnings.filterwarnings("ignore")

from shared.paths import ROOT, DATA_PROC
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "cpi_items.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _collect_fred_series(config: dict) -> tuple[dict, dict]:
    """
    Walk the config to build two dicts:
      monthly_series: {col_name: fred_id}
      daily_series:   {col_name: fred_id}
    Includes both CPI item targets and predictor series.
    """
    monthly = {}
    daily = {}

    # --- Base macro series (always needed) ---
    BASE_MONTHLY = {
        "cpi": "CPIAUCSL",
        "core_cpi": "CPILFESL",
        "cpi_shelter": "CUSR0000SAH1",
        "pce": "PCEPI",
        "core_pce": "PCEPILFE",
        "exp_cleveland_1y": "EXPINF1YR",
        "exp_michigan": "MICH",
        "unrate": "UNRATE",
        "wages_ahe": "CES0500000003",
        "ppi_all": "PPIACO",
        "ppi_fd": "PPIFID",
    }
    # Weekly/daily series — resampled to monthly mean
    BASE_DAILY = {
        "oil_wti": "DCOILWTICO",
        "breakeven_5y": "T5YIE",
        "breakeven_10y": "T10YIE",
        "fwd_5y5y": "T5YIFR",
        "icsa": "ICSA",
    }
    monthly.update(BASE_MONTHLY)
    daily.update(BASE_DAILY)

    # --- CPI item target series ---
    items = config.get("items", {})
    for key, item in items.items():
        fred_id = item.get("fred_id", "")
        if fred_id and fred_id != "residual":
            # Derive column name from target_col (strip _yoy suffix)
            target = item.get("target_col", "")
            col_name = target.replace("_yoy", "") if target.endswith("_yoy") else key
            if col_name not in monthly:
                monthly[col_name] = fred_id

    # --- Additional FRED series (predictors) ---
    additional = config.get("additional_fred_series", {})
    for name, spec in additional.items():
        freq = spec.get("freq", "monthly")
        sid = spec.get("id", "")
        if not sid:
            continue
        if freq == "daily":
            daily[name] = sid
        else:
            monthly[name] = sid

    return monthly, daily


def fetch_all(config: dict = None, observation_start: str = "2010-01-01") -> pd.DataFrame:
    """
    Pull all FRED series defined in the config.
    Returns a DataFrame with level columns + YoY/MoM transforms.
    """
    from fredapi import Fred
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))

    if config is None:
        config = _load_config()

    monthly_series, daily_series = _collect_fred_series(config)
    obs_start = config.get("meta", {}).get("observation_start", observation_start)

    data = {}

    # Monthly series: resample to month-start, take last observation
    for name, sid in monthly_series.items():
        try:
            s = fred.get_series(sid, observation_start=obs_start)
            s = s.resample("MS").last()
            data[name] = s
        except Exception as e:
            print(f"  WARN: Could not fetch {name} ({sid}): {e}")

    # Daily series: resample to month-start, take mean
    for name, sid in daily_series.items():
        try:
            s = fred.get_series(sid, observation_start=obs_start)
            s = s.resample("MS").mean()
            data[name] = s
        except Exception as e:
            print(f"  WARN: Could not fetch {name} ({sid}): {e}")

    # Also pull JOLTS quit rate (useful for labor market analysis)
    try:
        jqr = fred.get_series("JTSQUR", observation_start="2001-01-01")
        jqr = jqr.resample("MS").last()
        data["jolts_quits_rt"] = jqr
    except Exception:
        pass

    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df.dropna(how="all")

    # Compute YoY and MoM for all level columns
    from inflation.data.transforms import compute_yoy_mom
    df = compute_yoy_mom(df)

    return df


def save_macro(df: pd.DataFrame, path: Path = None) -> Path:
    """Save the macro DataFrame to CSV."""
    if path is None:
        path = ROOT / "data" / "processed" / "macro_monthly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
