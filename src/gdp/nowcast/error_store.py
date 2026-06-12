"""
error_store.py — GDP OOS Error Store (Phase 1, system-specific glue)
=====================================================================
Builds the GDP OOS-error calibrator from the corrected walk-forward results
(results/backtest/gdp_walkforward_results.csv), excluding the COVID quarters
listed in src/gdp/config/gdp_components.yaml.

Monorepo port: the quantile/probability math lives in shared/calibration.py
(it was ported there FROM the standalone gdp repo's oos_calibration.py — the
rank-capped conformal interval is `method="rank", cap_extremes=True`).
This module keeps only the GDP wiring: the horizon-bucketed error store with
its persistence schema ("oos_calibrator/1", unchanged so the standalone
data/processed/oos_error_store.json and pickled bundle state load as-is),
and the walk-forward CSV glue.

GDP specifics (per the Phase 1 common spec):
  - single horizon bucket (quarterly target, ~40 OOS quarters)
  - no vol-conditioning, no isotonic (n too small)
  - intervals only are wired into the daily report; threshold probabilities
    stay on the engine bootstrap (documented Phase-1 decision: "keep").
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT, DATA_PROC, BACKTEST_DIR
from shared.calibration import (
    MIN_PER_BUCKET,
    MIN_N_VOL,
    VOL_WINDOW,
    VOL_CLIP,
    _mad,
    conformal_quantiles,
    fit_t_params,
    t_blend_prob_above,
)

# GDP-flavor names for the shared constants (kept for ported tests/docs)
MIN_BUCKET_N = MIN_PER_BUCKET   # min OOS errors per horizon bucket
VOL_COND_MIN_N = MIN_N_VOL      # min errors before vol-conditioning is allowed

WALKFORWARD_CSV = BACKTEST_DIR / "gdp_walkforward_results.csv"
STORE_PATH = DATA_PROC / "gdp_oos_error_store.json"


class OOSCalibrator:
    """Split-conformal intervals + calibrated threshold probabilities from
    out-of-sample walk-forward errors (e = actual - forecast, signed).

    GDP flavor of the shared Phase-1 calibrator: dict-of-buckets error store
    with JSON persistence; interval/probability math delegates to
    shared.calibration (rank-capped conformal quantiles, 50/50 Student-t
    blend, 1/(2n) tail floors)."""

    def __init__(self, vol_conditioning: bool = False,
                 vol_window: int = VOL_WINDOW,
                 vol_clip: tuple[float, float] = VOL_CLIP,
                 min_bucket_n: int = MIN_BUCKET_N):
        self.vol_conditioning = vol_conditioning
        self.vol_window = vol_window
        self.vol_clip = tuple(vol_clip)
        self.min_bucket_n = min_bucket_n
        # horizon (int) -> time-ordered signed errors; None key = untagged pool
        self.errors_: dict[int | None, list[float]] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, errors, horizons=None) -> "OOSCalibrator":
        """Build the error store. `errors` time-ordered; `horizons` optional
        per-error integer tags (e.g. months- or days-to-release bucket)."""
        errors = [float(e) for e in np.asarray(errors, float) if np.isfinite(e)]
        self.errors_ = {}
        if horizons is None:
            self.errors_[None] = list(errors)
        else:
            horizons = list(horizons)
            if len(horizons) != len(np.asarray(errors)):
                raise ValueError("errors and horizons must be the same length")
            for e, h in zip(errors, horizons):
                self.errors_.setdefault(int(h), []).append(float(e))
        if self.n_total == 0:
            raise ValueError("no finite OOS errors supplied")
        return self

    def append_error(self, error: float, horizon: int | None = None) -> None:
        """Recap path: append a realized OOS error as a new actual lands."""
        if not np.isfinite(error):
            return
        key = int(horizon) if horizon is not None else (
            None if None in self.errors_ or not self.errors_ else
            min(self.errors_.keys())
        )
        self.errors_.setdefault(key, []).append(float(error))

    @property
    def n_total(self) -> int:
        return sum(len(v) for v in self.errors_.values())

    # --------------------------------------------------------- error bucket
    def _bucket(self, horizon: int | None) -> tuple[np.ndarray, int]:
        """Errors for a horizon with the small-sample guard.

        Returns (errors, n_native). Preference order:
          1. the horizon's own bucket if n >= min_bucket_n
          2. pooled adjacent horizons (expanding +/-1, +/-2, ...) until n is met
          3. all-horizon pool scaled by sqrt(h) relative dispersion
        """
        all_pool = np.array(
            [e for v in self.errors_.values() for e in v], float)
        if horizon is None or set(self.errors_.keys()) == {None}:
            return all_pool, len(all_pool)
        horizon = int(horizon)
        keys = sorted(k for k in self.errors_ if k is not None)
        native = np.array(self.errors_.get(horizon, []), float)
        if len(native) >= self.min_bucket_n:
            return native, len(native)
        # pool adjacent horizons outward
        for radius in range(1, (max(keys) - min(keys) + 1) if keys else 1):
            pooled = [e for k in keys if abs(k - horizon) <= radius
                      for e in self.errors_[k]]
            if len(pooled) >= self.min_bucket_n:
                return np.array(pooled, float), len(native)
        # fall back: all errors, scaled by sqrt(h) relative dispersion
        mean_h = float(np.mean([k for k in keys for _ in self.errors_[k]])) \
            if keys else float(horizon)
        scale = np.sqrt(max(horizon, 1) / max(mean_h, 1.0))
        return all_pool * scale, len(native)

    def _scaled_errors(self, horizon: int | None) -> np.ndarray:
        """Bucket errors with optional vol-conditioning applied."""
        errors, _ = self._bucket(horizon)
        if self.vol_conditioning and len(errors) >= VOL_COND_MIN_N:
            recent = errors[-self.vol_window:]
            full_mad = _mad(errors)
            if full_mad > 0:
                ratio = float(np.clip(_mad(recent) / full_mad, *self.vol_clip))
                errors = errors * ratio
        return errors

    # -------------------------------------------------------------- outputs
    def interval(self, forecast: float, level: float = 0.90,
                 horizon: int | None = None) -> tuple[float, float]:
        """Split-conformal interval from signed empirical OOS-error quantiles
        (shared.calibration rank method with GDP's [2, n-1] outlier caps).
        NOT centered — a biased forecast gets an asymmetric interval that
        covers anyway. eps=0.0 reproduces the standalone repo's raw
        floor/ceil rank arithmetic (see conformal_quantiles docstring)."""
        errors = self._scaled_errors(horizon)
        lo, hi = conformal_quantiles(errors, confidence=level,
                                     cap_extremes=True, eps=0.0)
        return forecast + lo, forecast + hi

    def prob_gt(self, forecast: float, threshold: float,
                horizon: int | None = None) -> float:
        """P(outcome > threshold): empirical error distribution shifted to the
        current forecast, blended 50/50 with a fitted Student-t (df >= 3) so
        tails are never thinner than the t, then tail-floored to
        [1/(2n), 1 - 1/(2n)] (shared.calibration.t_blend_prob_above)."""
        errors = self._scaled_errors(horizon)
        return t_blend_prob_above(forecast, errors, threshold,
                                  t_params=fit_t_params(errors))

    def prob_lt(self, forecast: float, threshold: float,
                horizon: int | None = None) -> float:
        """P(outcome < threshold). Complement of prob_gt (ties have measure
        zero under the t-blend; the shared tail floor keeps both ends sane)."""
        return 1.0 - self.prob_gt(forecast, threshold, horizon=horizon)

    # ---------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {
            "schema": "oos_calibrator/1",
            "vol_conditioning": self.vol_conditioning,
            "vol_window": self.vol_window,
            "vol_clip": list(self.vol_clip),
            "min_bucket_n": self.min_bucket_n,
            "errors": {("null" if k is None else str(k)): list(v)
                       for k, v in self.errors_.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OOSCalibrator":
        cal = cls(
            vol_conditioning=d.get("vol_conditioning", False),
            vol_window=d.get("vol_window", VOL_WINDOW),
            vol_clip=tuple(d.get("vol_clip", VOL_CLIP)),
            min_bucket_n=d.get("min_bucket_n", MIN_BUCKET_N),
        )
        cal.errors_ = {(None if k == "null" else int(k)): [float(x) for x in v]
                       for k, v in d.get("errors", {}).items()}
        return cal

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "OOSCalibrator":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ------------------------------------------------------------------- glue
def load_exclude_quarters() -> list[str]:
    """COVID quarters excluded from evaluation (gdp_components.yaml)."""
    import yaml
    config_path = ROOT / "src" / "gdp" / "config" / "gdp_components.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return [str(q) for q in config.get("meta", {}).get("exclude_quarters", [])]


def build_calibrator(csv_path: Path = WALKFORWARD_CSV,
                     before_date: str | None = None) -> OOSCalibrator:
    """OOSCalibrator from signed ensemble OOS errors (actual - forecast),
    ex-COVID. `before_date` restricts to quarters strictly earlier (used by
    the expanding validation; None = all quarters)."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    excl = pd.to_datetime(load_exclude_quarters())
    df = df[~df["date"].isin(excl)]
    if before_date is not None:
        df = df[df["date"] < pd.Timestamp(before_date)]
    errors = df.sort_values("date")["ensemble_error"].dropna()
    return OOSCalibrator(vol_conditioning=False).fit(errors.values)


def rebuild_store(csv_path: Path = WALKFORWARD_CSV,
                  store_path: Path = STORE_PATH) -> OOSCalibrator:
    """Rebuild and persist the calibrator (quarterly refit / walk-forward regen)."""
    cal = build_calibrator(csv_path)
    cal.save(store_path)
    return cal


def load_calibrator(store_path: Path = STORE_PATH) -> OOSCalibrator | None:
    """Load the persisted calibrator; build from the walk-forward CSV if the
    store is missing. Returns None only if neither source is available."""
    if Path(store_path).exists():
        return OOSCalibrator.load(store_path)
    if Path(WALKFORWARD_CSV).exists():
        return rebuild_store(store_path=store_path)
    return None
