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
        for pred in model.get("predictors", []) + model.get("release_fallback_predictors", []):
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


def quarterly_source_specs(config=None):
    """Quarterly sources carried in the monthly bridge panel, with native units."""
    config = _load_config() if config is None else config
    specs = {}
    for comp in config.get('components', {}).values():
        model = comp.get('model', {})
        for pred in model.get('predictors', []) + model.get('release_fallback_predictors', []):
            if pred.get('freq') == 'quarterly' or pred.get('fred_id') == 'FGEXPND':
                specs[pred['name']] = dict(pred)
    for name, spec in config.get('additional_fred_series', {}).items():
        if spec.get('freq') == 'quarterly' or spec.get('id') == 'FGEXPND':
            specs[name] = dict(spec)
    return specs


def collapse_quarterly_levels(frame, config=None):
    """Remove synthetic intra-quarter repeats before merging new raw releases.

    A newer first-month level must not be overwritten by an old cached repeat
    in the second/third month when the quarter is reconstructed.
    """
    out = frame.copy()
    for name in quarterly_source_specs(config):
        if name in out and len(out):
            q = out[name].resample('QS').first()
            out[name] = q.reindex(out.index)
    return out


def prepare_gdp_inputs(frame, config=None, *, monthly_fill_method=None, compute_monthly=True):
    """Compute native quarterly changes, then expand known reference blocks.

    ``*_qoq`` is a nonannualized quarter-over-quarter percent change repeated
    within its reference quarter for bridge averaging. No ``*_mom`` is created
    for quarterly sources. Availability is supplied by fetched/vintage inputs;
    approximate replay applies its separate source-specific release mask.
    """
    from gdp.data.source_contracts import canonicalize_columns
    from gdp.data.transforms import SKIP_TRANSFORM, DERIVED_SUFFIXES
    config = _load_config() if config is None else config
    frame = canonicalize_columns(frame).sort_index()
    quarterly = quarterly_source_specs(config)
    ordinary = frame.drop(columns=[c for c in frame if any(c == name or c.startswith(name+'_') for name in quarterly)])
    for name in list(ordinary) if compute_monthly else []:
        if name not in SKIP_TRANSFORM and not name.endswith(DERIVED_SUFFIXES):
            for suffix, periods in [('mom', 1), ('yoy', 12)]:
                column = f'{name}_{suffix}'
                if column not in ordinary:
                    ordinary[column] = ordinary[name].pct_change(periods, fill_method=monthly_fill_method)*100
    blocks = {}
    for name in quarterly:
        if name not in frame or frame.empty:
            continue
        levels = frame[name].resample('QS').first()
        series = {name: levels, name+'_qoq': levels.pct_change(1, fill_method=None)*100,
                  name+'_yoy': levels.pct_change(4, fill_method=None)*100}
        for column, values in series.items():
            rows = {month: value for date, value in values.items()
                    for month in pd.date_range(date, periods=3, freq='MS')}
            blocks[column] = pd.Series(rows, dtype=float)
    out = ordinary.join(pd.DataFrame(blocks), how='outer') if blocks else ordinary
    out.index.name = 'date'
    return out.sort_index()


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
    df = prepare_gdp_inputs(df, config)

    return df


def save_macro(df: pd.DataFrame, path: Path = None) -> Path:
    """Save the macro DataFrame to CSV."""
    if path is None:
        path = ROOT / "data" / "processed" / "gdp_monthly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
