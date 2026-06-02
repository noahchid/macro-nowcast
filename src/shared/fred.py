"""Unified FRED fetcher — collects series from all system configs, fetches in one batch."""
import os
from pathlib import Path
import pandas as pd
import yaml
from shared.paths import ROOT, DATA_PROC

SYSTEM_CONFIGS = {
    "labor": ROOT / "src" / "labor" / "config" / "targets.yaml",
    "inflation": ROOT / "src" / "inflation" / "config" / "cpi_items.yaml",
}


def _collect_from_labor(config_path: Path) -> dict[str, str]:
    """Collect FRED series from labor targets.yaml."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    series = {}
    for key, target in config.get("targets", {}).items():
        if target.get("fred_id"):
            series[key] = target["fred_id"]
        for pred in target.get("predictors", []):
            if pred.get("fred_id") and pred.get("source") == "fred":
                series[pred["name"]] = pred["fred_id"]
        for pred in target.get("ensemble", {}).get("ridge_extra_predictors", []):
            if pred.get("fred_id") and pred.get("source") == "fred":
                series[pred["name"]] = pred["fred_id"]
    return series


def _collect_from_inflation(config_path: Path) -> dict[str, str]:
    """Collect FRED series from inflation cpi_items.yaml."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    series = {}
    for key, item in config.get("items", {}).items():
        if item.get("fred_id"):
            series[key] = item["fred_id"]
        for pred in item.get("predictors", []):
            if pred.get("fred_id"):
                series[pred["name"]] = pred["fred_id"]
    return series


def collect_all_series(configs: dict[str, Path] = None) -> dict[str, str]:
    """Collect all FRED series from all system configs, deduplicated."""
    if configs is None:
        configs = SYSTEM_CONFIGS
    all_series = {}
    collectors = {"labor": _collect_from_labor, "inflation": _collect_from_inflation}
    for system, path in configs.items():
        if path.exists() and system in collectors:
            all_series.update(collectors[system](path))
    return all_series


def batch_fetch(series: dict[str, str], observation_start: str = "2005-01-01") -> pd.DataFrame:
    """Fetch all series from FRED in one session."""
    from fredapi import Fred
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))

    data = {}
    for name, sid in series.items():
        try:
            s = fred.get_series(sid, observation_start=observation_start)
            s = s.resample("MS").last()
            data[name] = s
            print(f"  OK: {name} ({sid}) -- {len(s)} obs")
        except Exception as e:
            print(f"  WARN: {name} ({sid}): {e}")

    if data:
        df = pd.DataFrame(data)
        df.index.name = "date"
        return df
    return pd.DataFrame()


def batch_fetch_for_system(system: str, configs: dict[str, Path] = None) -> pd.DataFrame:
    """Fetch only the series needed by a specific system."""
    all_series = collect_all_series(configs)
    # For now, fetch everything — each system's interface filters to needed columns
    return batch_fetch(all_series)


def save_macro(df: pd.DataFrame, path: Path = None) -> None:
    if path is None:
        path = DATA_PROC / "macro_monthly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
