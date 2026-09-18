"""
calibration_store.py — Repo-Specific Wiring for the Shared Calibration Module
===============================================================================
Builds inflation Calibrators (headline + core) from this repo's OOS error
sources and exposes the glue used by daily_update.py / monthly_update.py:

  Error sources:
    results/backtest/walkforward_results.csv  — walk-forward errors, h = 1..3
    data/processed/forecast_recaps.csv        — live realized errors appended
                                                via the existing recap path
  Exclusions:
    COVID shock window (matches src/backtest/walk_forward.py REGIMES).

The shared algorithm lives in src/calibration.py (content-identical across the
macro nowcasting repos); only this wiring is inflation-specific.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shared.calibration import (
    Calibrator,
    ErrorStore,
    IsotonicLayer,
    expanding_raw_probs,
)

from inflation.models.aggregator import CORE_DEFINITION
from shared.paths import ROOT
WALKFORWARD_CSV = ROOT / "results" / "backtest" / "walkforward_results.csv"
CORE_WALKFORWARD_CSV = ROOT / "results/backtest/inflation_core_v2/walkforward_results.csv"
RECAPS_CSV = ROOT / "data" / "processed" / "forecast_recaps.csv"
ERROR_STORE_CSV = ROOT / "data" / "processed" / "oos_errors.csv"

# COVID shock window already excluded from evaluation (walk_forward.py REGIMES)
COVID_EXCLUDE = [("2020-03-01", "2021-06-01")]

# Thresholds for the calibrated probability table (headline CPI YoY %).
# Mirrors nowcast.probability.DEFAULT_THRESHOLDS.
PROB_THRESHOLDS = [2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]

NOWCAST_MAX_HORIZON = 3  # calibrated horizons (matches the walk-forward)


def load_error_frame(series: str = "headline",
                     walkforward_csv: Path | None = None,
                     recaps_csv: Path = RECAPS_CSV,
                     training_policy_id: str | None = None) -> pd.DataFrame:
    """
    Tidy OOS error frame for one series ('headline' or 'core'):
    columns [known_time, date, horizon, forecast, actual].

    Walk-forward rows: known_time = train_end (the actual for `date` was
    published before models were refit at train_end + 1m, so errors with
    date <= train_end are knowable at train_end).

    Recap rows (live realized errors): the final pre-release nowcast vs the
    print — horizon 1, known at the release date. Walk-forward rows win on
    (date, horizon) collisions.
    """
    if walkforward_csv is None:
        walkforward_csv = CORE_WALKFORWARD_CSV if series == "core" else WALKFORWARD_CSV
    frames = []

    if walkforward_csv.exists():
        wf = pd.read_csv(walkforward_csv,
                         parse_dates=["train_end", "forecast_date"])
        wf = wf[wf.get("basket_version", pd.Series("legacy_17", index=wf.index)).fillna("legacy_17").eq("legacy_17")]
        wf = wf[~wf.get('research_only', pd.Series(False, index=wf.index)).isin([True, 'True', 'true', 1])]
        if training_policy_id is not None:
            wf = wf[wf.get('training_policy_id', pd.Series(index=wf.index, dtype=str)).eq(training_policy_id)]
        if series == "core":
            wf = wf[wf.get("core_definition", pd.Series(index=wf.index, dtype=str)).eq(CORE_DEFINITION)]
        frames.append(pd.DataFrame({
            "known_time": wf["train_end"],
            "date": wf["forecast_date"],
            "horizon": wf["horizon"].astype(int),
            "forecast": wf[f"predicted_{series}"],
            "actual": wf[f"actual_{series}"],
        }))

    if recaps_csv.exists():
        rc = pd.read_csv(recaps_csv)
        rc = rc[rc.get("basket_version", pd.Series("legacy_17", index=rc.index)).fillna("legacy_17").eq("legacy_17")]
        rc = rc[~rc.get('research_only', pd.Series(False, index=rc.index)).isin([True, 'True', 'true', 1])]
        if training_policy_id is not None:
            rc = rc[rc.get('training_policy_id', pd.Series(index=rc.index, dtype=str)).eq(training_policy_id)]
        if series == "core":
            rc = rc[rc.get("core_definition", pd.Series(index=rc.index, dtype=str)).eq(CORE_DEFINITION)]
        if len(rc) > 0:
            frames.append(pd.DataFrame({
                "known_time": pd.to_datetime(rc["release_date"]),
                "date": pd.to_datetime(rc["target_month"] + "-01"),
                "horizon": 1,
                "forecast": rc[f"final_fc_{series}"],
                "actual": rc[f"actual_{series}"],
            }))

    if not frames:
        return pd.DataFrame(
            columns=["known_time", "date", "horizon", "forecast", "actual"])

    frame = (pd.concat(frames, ignore_index=True)
             .dropna(subset=["forecast", "actual"])
             .drop_duplicates(subset=["date", "horizon"], keep="first")
             .sort_values("date")
             .reset_index(drop=True))
    return frame


def build_calibrator(series: str = "headline",
                     fit_isotonic: bool | None = None,
                     training_policy_id: str | None = None) -> Calibrator:
    """
    Build a Calibrator for one series from the walk-forward + recap errors.

    Isotonic layer (threshold probabilities) is fit for headline only by
    default — the probability table is headline; core only needs intervals.
    The isotonic is fit on the full expanding-raw-prob history available now;
    in live use everything it has seen is strictly in the past, so the
    no-leakage contract holds by construction.
    """
    if fit_isotonic is None:
        fit_isotonic = (series == "headline")

    frame = load_error_frame(series, training_policy_id=training_policy_id)
    store = ErrorStore(
        frame[["date", "horizon"]].assign(
            error=frame["actual"].values - frame["forecast"].values),
        exclude_windows=COVID_EXCLUDE,
    )

    isotonic = None
    if fit_isotonic and len(frame) > 0:
        raw = expanding_raw_probs(frame, PROB_THRESHOLDS,
                                  exclude_windows=COVID_EXCLUDE)
        pairs = {c: (raw[f"prob_{c}"].values, raw[f"outcome_{c}"].values)
                 for c in PROB_THRESHOLDS}
        isotonic = IsotonicLayer().fit(pairs)

    import hashlib
    error_digest = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    return Calibrator(store=store, isotonic=isotonic, use_vol=True,
                      meta={"series": series,
                            "training_policy_id": training_policy_id,
                            "error_frame_sha256": error_digest,
                            "core_definition": CORE_DEFINITION if series == "core" else None,
                            "n_errors": store.n(),
                            "built": pd.Timestamp.now().strftime("%Y-%m-%d")})


def compatible_calibrators(calibrators):
    """Replace legacy core errors without changing the headline calibration."""
    result = dict(calibrators or {})
    core = result.get("core")
    if core is None or core.meta.get("core_definition") != CORE_DEFINITION:
        result["core"] = build_calibrator("core")
    return result


def build_calibrators() -> dict[str, Calibrator]:
    """Headline + core calibrators (the pair persisted with fitted models)."""
    return {"headline": build_calibrator("headline"),
            "core": build_calibrator("core")}


def save_error_store(calibrators: dict[str, Calibrator],
                     path: Path = ERROR_STORE_CSV) -> None:
    """Persist the combined OOS error store alongside processed artifacts."""
    parts = []
    for series, cal in calibrators.items():
        f = cal.store.frame.copy()
        f.insert(0, "series", series)
        f["core_definition"] = cal.meta.get("core_definition")
        parts.append(f)
    pd.concat(parts, ignore_index=True).to_csv(path, index=False)


def nowcast_horizon(macro: pd.DataFrame, target_month: pd.Timestamp) -> int:
    """
    Horizon of the daily nowcast relative to the last published CPI month
    (matches the walk-forward convention: h=1 is one month past train_end).
    Clamped to the calibrated range 1..NOWCAST_MAX_HORIZON.
    """
    if "cpi_yoy" not in macro.columns:
        return 1
    actuals = macro["cpi_yoy"].dropna()
    if len(actuals) == 0:
        return 1
    last_actual = actuals.index[-1]
    h = ((target_month.year - last_actual.year) * 12
         + (target_month.month - last_actual.month))
    return int(np.clip(h, 1, NOWCAST_MAX_HORIZON))


def apply_calibrated_intervals(fc: pd.DataFrame,
                               calibrators: dict[str, Calibrator],
                               confidence: float = 0.90,
                               max_horizon: int = NOWCAST_MAX_HORIZON
                               ) -> pd.DataFrame:
    """
    Overwrite the bootstrap interval columns in a latest_forecast frame with
    calibrated (split-conformal) intervals for the nowcast horizons (1..3).
    Longer horizons keep the bootstrap intervals (no OOS errors there yet).
    """
    calibrators = compatible_calibrators(calibrators)
    fc = fc.copy()
    for h_idx in range(min(max_horizon, len(fc))):
        h = h_idx + 1
        fd = fc.index[h_idx]
        for series, prefix in (("headline", "headline_fc"), ("core", "core_fc")):
            cal = calibrators.get(series)
            point = fc.loc[fd, prefix] if prefix in fc.columns else np.nan
            if cal is None or pd.isna(point):
                continue
            lo, hi = cal.interval(float(point), h, confidence=confidence)
            if np.isfinite(lo) and np.isfinite(hi):
                fc.loc[fd, f"{prefix}_lower"] = lo
                fc.loc[fd, f"{prefix}_upper"] = hi
    return fc


def calibrated_threshold_probs(calibrator: Calibrator, forecast: float,
                               horizon: int,
                               thresholds: list[float] = PROB_THRESHOLDS
                               ) -> dict[str, float]:
    """Threshold probabilities keyed like nowcast.probability ('prob_gt_X.XX')."""
    probs = calibrator.threshold_probs(forecast, horizon, thresholds)
    return {f"prob_gt_{c:.2f}": p for c, p in probs.items()}
