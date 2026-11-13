"""
calibration_store.py — Labor-Specific OOS Error Stores & Calibrator Wiring
============================================================================
Repo-specific glue around the shared `shared.calibration` module.

Error stores (data/processed/oos_errors_{target}.csv) hold the signed
out-of-sample walk-forward errors (error = actual - forecast, spec convention)
for each target: nfp (monthly, ex-COVID), icsa (weekly), unemployment
(monthly). They are (re)written by src/backtest/walk_forward.py and refreshed
whenever the walk-forward is regenerated.

The NFP isotonic history (raw calibrated probabilities vs outcomes, expanding,
no leakage) is read from results/backtest/walkforward_nfp.csv
(cal_raw_prob_gt_* columns).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shared.calibration import OOSCalibrator, MIN_PER_BUCKET

from shared.paths import ROOT
DATA_PROC = ROOT / "data" / "processed"
BACKTEST_DIR = ROOT / "results" / "backtest"

COVID_WINDOWS = (("2020-03-01", "2020-06-30"),)

TARGETS = ("nfp", "icsa", "unemployment")


# The emitted unemployment point is the adjusted forecast
# (labor.nowcast.unemployment_adjustment); its calibrator must use that
# forecast's own release-causal errors. They live under src/ because CI
# restores data/processed from its cache, which would overwrite a committed
# store with stale errors from the unadjusted bridge.
ERROR_STORE_OVERRIDES = {
    "unemployment": ROOT / "src" / "labor" / "config" / "unemployment_adjusted_errors.csv",
}


def error_store_path(target: str) -> Path:
    return ERROR_STORE_OVERRIDES.get(target, DATA_PROC / f"oos_errors_{target}.csv")


def save_error_store(target: str, df: pd.DataFrame) -> Path:
    """Persist an OOS error store. Expects columns: date, forecast, actual,
    error (= actual - forecast)."""
    path = error_store_path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_error_store(target: str) -> pd.DataFrame | None:
    path = error_store_path(target)
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def append_realized_error(target: str, date: str, forecast: float, actual: float) -> None:
    """Recap path: append a newly realized error as an actual lands."""
    if not (np.isfinite(forecast) and np.isfinite(actual)):
        return
    df = load_error_store(target)
    if df is None:
        df = pd.DataFrame(columns=["date", "forecast", "actual", "error"])
    ts = pd.Timestamp(date)
    if len(df) and (pd.to_datetime(df["date"]) == ts).any():
        return  # already recorded
    row = {"date": ts, "forecast": float(forecast), "actual": float(actual),
           "error": float(actual) - float(forecast)}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_error_store(target, df.sort_values("date").reset_index(drop=True))


def build_calibrator(target: str) -> OOSCalibrator | None:
    """Build a calibrator from a target's error store; None if the store is
    missing or below the small-sample guard."""
    df = load_error_store(target)
    if df is None or "error" not in df.columns:
        return None
    errors = df["error"].to_numpy(dtype=float)
    errors = errors[np.isfinite(errors)]
    if len(errors) < MIN_PER_BUCKET:
        return None
    return OOSCalibrator(errors)


def build_all_calibrators() -> dict:
    """Calibrators for every target with a usable error store."""
    out = {}
    for target in TARGETS:
        cal = build_calibrator(target)
        if cal is not None:
            out[target] = cal
    return out


def nfp_isotonic_history(threshold: int) -> tuple[np.ndarray, np.ndarray]:
    """Expanding isotonic history for P(NFP > threshold): the raw calibrated
    walk-forward probabilities vs realized outcomes (ex-COVID, no leakage —
    each raw prob was computed from strictly earlier OOS errors)."""
    path = BACKTEST_DIR / "walkforward_nfp.csv"
    col = f"cal_raw_prob_gt_{threshold}"
    if not path.exists():
        return np.array([]), np.array([])
    df = pd.read_csv(path, parse_dates=["date"])
    if col not in df.columns:
        return np.array([]), np.array([])
    keep = pd.Series(True, index=df.index)
    for start, end in COVID_WINDOWS:
        keep &= ~((df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end)))
    d = df[keep].dropna(subset=[col, "actual"])
    return d[col].to_numpy(dtype=float), (d["actual"] > threshold).to_numpy(dtype=float)
