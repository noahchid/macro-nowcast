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

from shared.paths import ROOT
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
    df = apply_target_transforms(df, config)
    from labor.data.transforms import compute_all_transforms
    df = compute_all_transforms(df)
    return df


def apply_target_transforms(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """Apply target-level transforms idempotently.

    For diff-transform targets (NFP), FRED returns the raw level series
    (PAYEMS) under the target key. The level is stored explicitly as
    '<fred_id>_level' (e.g. 'payems_level') and the target column is always
    re-derived as the first difference of that level. Because the diff is
    always computed from the stored level — never from the target column —
    repeated application (e.g. consecutive --no-refresh runs on the saved
    CSV) cannot stack additional difference orders.
    """
    if config is None:
        config = _load_config()
    df = df.copy()
    for key, target in config.get("targets", {}).items():
        if target.get("transform") != "diff":
            continue
        level_col = f"{target.get('fred_id', key).lower()}_level"
        if level_col not in df.columns:
            if key not in df.columns:
                continue
            # Fresh fetch: the target column holds the raw levels.
            df[level_col] = df[key]
        df[key] = df[level_col].diff(1)
    return df


def validate_macro(df: pd.DataFrame) -> None:
    """Sanity checks on the monthly macro frame; raises ValueError on failure.

    Guards against the double-differencing failure mode where 'nfp' ends up
    as the second difference of payroll levels (and 'payems_level' is lost
    or corrupted into a diff itself).
    """
    if "nfp" in df.columns:
        if "payems_level" not in df.columns:
            raise ValueError(
                "macro frame has 'nfp' but no 'payems_level' column — cannot "
                "verify nfp is a first difference of payroll levels. "
                "Re-fetch with monthly_update.py --refresh."
            )
        level = df["payems_level"].dropna()
        if level.empty or level.iloc[-1] <= 100_000:
            raise ValueError(
                f"payems_level looks wrong (latest={level.iloc[-1] if not level.empty else 'NaN'}); "
                "expected total nonfarm payrolls > 100,000 thousand. "
                "The column may hold a differenced series. Re-fetch with --refresh."
            )
        nfp = df["nfp"].dropna()
        nfp_ex2020 = nfp[nfp.index.year != 2020]
        if not nfp_ex2020.empty and nfp_ex2020.abs().max() >= 5_000:
            raise ValueError(
                f"nfp magnitudes implausible (max |nfp| ex-2020 = {nfp_ex2020.abs().max():.0f}K); "
                "expected monthly payroll changes < 5,000K outside 2020. "
                "Re-fetch with --refresh."
            )


def save_macro(df: pd.DataFrame, path: Path = None) -> Path:
    validate_macro(df)
    if path is None:
        path = ROOT / "data" / "processed" / "labor_monthly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
