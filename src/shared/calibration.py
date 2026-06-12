"""
calibration.py — OOS-Error-Based Intervals & Calibrated Probabilities (Phase 1)
================================================================================
Unified shared module for the macro-nowcast monorepo. Superset of the two
modules that diverged during the parallel Phase-1 implementations:

  * labor    src/nowcast/oos_calibration.py  (functional core + OOSCalibrator)
  * inflation src/calibration.py             (ErrorStore / IsotonicLayer /
                                              Calibrator / validation harness)

plus the finite-sample rank caps from the GDP repo's interval()
(gdp/src/nowcast/oos_calibration.py) so GDP can join later without a rename.

Principle: uncertainty comes from out-of-sample walk-forward errors
e_t = actual_t - forecast_t (signed; never centered — bias asymmetry is
signal), not from in-sample training residuals.

Where the parallel implementations differed, both behaviors are kept behind
explicit parameters/flags so each system's validated numbers are preserved:

  conformal quantile math   `method="quantile"` — np.quantile, linear
                            interpolation (labor's convention; default for
                            the functional API and OOSCalibrator).
                            `method="rank"` — finite-sample order statistics
                            floor((n+1)a/2) / ceil((n+1)(1-a/2)) (inflation's
                            convention; used by ErrorStore/Calibrator).
                            `cap_extremes=True` — additionally cap ranks to
                            [2, n-1] for n >= 4 so a single outlier error
                            cannot set the band (GDP's convention).
  probability sample floor  OOSCalibrator: MIN_PROB_N = 20 (labor — guarded
                            by the 1/(2n) tail floor; starting earlier lets
                            the isotonic layer accumulate history sooner).
                            Functional path / Calibrator: MIN_PROB_N_EMP = 12
                            (inflation).
  isotonic shrinkage        IsotonicLayer(shrinkage=ISO_SHRINKAGE) shrinks the
                            isotonic output toward the raw t-blend probability
                            (inflation; regularizes step jumps under regime
                            shifts). apply_isotonic/expanding_isotonic (labor)
                            use pure PAVA with the >= 60-pair guard and a tail
                            re-floor.
  vol-on-probabilities      OOSCalibrator vol-conditions the probability error
                            distribution too, keeping threshold probabilities
                            coherent with vol-conditioned intervals (labor).
                            Calibrator applies vol to intervals only
                            (inflation).

Conventions shared by every path:
  * Interval = [fc + q_{a/2}(e), fc + q_{1-a/2}(e)] from SIGNED quantiles.
  * P(y > c) = empirical error CDF shifted to the forecast, blended 50/50
    with a fitted Student-t (df >= 3), clamped to [1/(2n), 1 - 1/(2n)].
  * Isotonic recalibration only with >= 60 observations, fit strictly on the
    past (no leakage).
  * Vol-conditioning (trailing-24 MAD / full MAD, clipped to [0.6, 2.0]) only
    with n >= 80.
  * Small-sample guard: n >= 30 per horizon bucket, else pool adjacent
    horizons, else all-horizon errors scaled by sqrt(h) relative dispersion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# --- Spec constants (shared across all systems) ------------------------------
MIN_PER_BUCKET = 30      # min OOS errors per horizon bucket (intervals)
MIN_HORIZON_N = 30       # alias (inflation name) for MIN_PER_BUCKET
MIN_PROB_N = 20          # OOSCalibrator probability floor (labor)
MIN_PROB_N_EMP = 12      # functional-path / Calibrator probability floor
                         # (inflation; both are below the n>=30 interval guard
                         # because probs are protected by the 1/(2n) tail
                         # floor, and an earlier start feeds the isotonic
                         # layer's >= 60-pair history sooner)
VOL_WINDOW = 24          # trailing obs for vol-conditioning
VOL_CLIP = (0.6, 2.0)    # clip range for the vol scale factor
MIN_N_VOL = 80           # vol-conditioning requires n >= 80
MIN_VOL_N = 80           # alias (inflation name)
MIN_N_ISOTONIC = 60      # isotonic layer requires >= 60 OOS observations
MIN_ISOTONIC_N = 60      # alias (inflation name)
MIN_T_DF = 3.0           # Student-t df floor
T_BLEND_WEIGHT = 0.5     # 50/50 empirical / Student-t blend
ISO_SHRINKAGE = 0.5      # IsotonicLayer weight on iso(p) vs the raw p


# =============================================================================
# Core primitives
# =============================================================================

def _mad(x: np.ndarray) -> float:
    """Median absolute deviation (about the median, unscaled)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan
    return float(np.median(np.abs(x - np.median(x))))


def signed_error_quantiles(errors: np.ndarray, level: float) -> tuple[float, float]:
    """Signed empirical (np.quantile) error quantiles for a central interval."""
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    if len(errors) == 0:
        return (np.nan, np.nan)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(errors, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def conformal_quantiles(errors: np.ndarray, confidence: float = 0.90,
                        cap_extremes: bool = False,
                        eps: float = 1e-9) -> tuple[float, float]:
    """
    Signed finite-sample order-statistic quantiles (split-conformal ranks;
    NOT centered, so bias asymmetry is preserved).

    Lower: floor((n+1) * alpha/2)-th order statistic (1-indexed, min rank 1).
    Upper: ceil((n+1) * (1 - alpha/2))-th order statistic (max rank n).

    cap_extremes (GDP convention): for n >= 4, cap ranks to [2, n-1] so a
    single outlier error cannot set the band; realized two-sided coverage
    stays ~(k_hi-k_lo)/(n+1) and the caps are non-binding once n is
    comfortably above the bucket minimum.

    eps guards against float noise flipping floor/ceil by one rank
    (inflation's validated convention). GDP passes eps=0.0: its standalone
    repo used raw floor/ceil, and its validated gate numbers embed that
    arithmetic (e.g. floor(30 * 0.1) -> 2, not 3, at level 0.80, n=29) —
    the byte-comparison against the standalone calibration_validation.csv
    requires reproducing it exactly.
    """
    e = np.sort(np.asarray(errors, dtype=float))
    n = len(e)
    if n == 0:
        return (np.nan, np.nan)
    alpha = 1.0 - confidence
    lo_rank = int(np.floor((n + 1) * (alpha / 2) + eps))
    hi_rank = int(np.ceil((n + 1) * (1 - alpha / 2) - eps))
    lo_rank = min(max(lo_rank, 1), n)
    hi_rank = min(max(hi_rank, 1), n)
    if cap_extremes and n >= 4:
        lo_rank = max(lo_rank, 2)
        hi_rank = min(hi_rank, n - 1)
        hi_rank = max(hi_rank, lo_rank)
    return (float(e[lo_rank - 1]), float(e[hi_rank - 1]))


def conformal_interval(forecast: float, errors: np.ndarray,
                       level: float = 0.90, scale: float = 1.0,
                       confidence: float | None = None,
                       vol_scale: float | None = None,
                       method: str = "quantile",
                       cap_extremes: bool = False) -> tuple[float, float]:
    """Split-conformal interval: forecast + signed error quantiles (signed,
    not centered), optionally scaled by a vol factor.

    `confidence`/`vol_scale` are accepted as aliases of `level`/`scale`
    (the two source repos used different keyword names).
    `method` selects the quantile math — see the module docstring.
    """
    if confidence is not None:
        level = confidence
    if vol_scale is not None:
        scale = vol_scale
    if forecast is None or not np.isfinite(forecast):
        return (np.nan, np.nan)
    if method == "rank":
        lo, hi = conformal_quantiles(errors, level, cap_extremes=cap_extremes)
    else:
        lo, hi = signed_error_quantiles(errors, level)
    if not np.isfinite(lo):
        return (np.nan, np.nan)
    return (forecast + scale * lo, forecast + scale * hi)


def vol_scale_factor(errors: np.ndarray, window: int = VOL_WINDOW,
                     clip: tuple[float, float] = VOL_CLIP,
                     min_n: int = MIN_N_VOL) -> float:
    """Trailing-MAD / full-MAD scale factor; identity unless n >= min_n.

    `errors` must be in chronological order (oldest first).
    """
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    if len(errors) < min_n or len(errors) < window:
        return 1.0
    full = _mad(errors)
    recent = _mad(errors[-window:])
    if not np.isfinite(full) or full <= 0 or not np.isfinite(recent):
        return 1.0
    return float(np.clip(recent / full, clip[0], clip[1]))


def fit_t_params(errors: np.ndarray) -> tuple[float, float, float]:
    """Fit a Student-t (df, loc, scale) with a df floor of MIN_T_DF (labor
    convention: refits with f0=MIN_T_DF when the free fit lands below the
    floor; returns NaNs on degenerate inputs)."""
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    if len(errors) < 3 or float(np.std(errors)) <= 0:
        return (np.nan, np.nan, np.nan)
    try:
        df, loc, scale = stats.t.fit(errors)
        if not np.isfinite(df) or df < MIN_T_DF:
            df, loc, scale = stats.t.fit(errors, f0=MIN_T_DF)
    except Exception:
        return (np.nan, np.nan, np.nan)
    if not np.isfinite(scale) or scale <= 0:
        return (np.nan, np.nan, np.nan)
    return (float(df), float(loc), float(scale))


def fit_student_t(errors: np.ndarray) -> tuple[float, float, float]:
    """Fit a Student-t (df, loc, scale), df floored at MIN_T_DF (inflation
    convention: clamps df without refitting and falls back to moment
    estimates on failure — never returns NaNs)."""
    e = np.asarray(errors, dtype=float)
    try:
        df_, loc, scale = stats.t.fit(e)
    except Exception:
        df_, loc, scale = np.inf, float(np.mean(e)), float(np.std(e))
    if not np.isfinite(df_) or df_ < MIN_T_DF:
        df_ = MIN_T_DF
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.std(e)) if np.std(e) > 0 else 1e-6
    if not np.isfinite(loc):
        loc = float(np.mean(e))
    return float(df_), float(loc), float(scale)


def tail_floor(p: float, n: int) -> float:
    """Clamp a probability to [1/(2n), 1 - 1/(2n)]."""
    if n <= 0 or not np.isfinite(p):
        return p
    floor = 1.0 / (2.0 * n)
    return float(np.clip(p, floor, 1.0 - floor))


def t_blend_prob_above(forecast: float, errors: np.ndarray, threshold: float,
                       t_params: tuple[float, float, float] | None = None) -> float:
    """P(y > threshold): empirical OOS-error CDF shifted to the forecast,
    blended 50/50 with a fitted Student-t, then tail-floored."""
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    n = len(errors)
    if n == 0 or forecast is None or not np.isfinite(forecast):
        return np.nan
    p_emp = float(np.mean(forecast + errors > threshold))
    if t_params is None:
        t_params = fit_t_params(errors)
    df, loc, scale = t_params
    if np.isfinite(df) and np.isfinite(scale) and scale > 0:
        p_t = float(stats.t.sf((threshold - forecast - loc) / scale, df))
        p = T_BLEND_WEIGHT * p_emp + (1.0 - T_BLEND_WEIGHT) * p_t
    else:
        p = p_emp  # degenerate error set: empirical only
    return tail_floor(p, n)


def threshold_probability(forecast: float, errors: np.ndarray,
                          threshold: float,
                          t_params: tuple[float, float, float] | None = None,
                          apply_floor: bool = True,
                          min_n: int = MIN_PROB_N_EMP) -> float:
    """
    P(y > threshold) from the OOS error distribution shifted to the forecast
    (inflation functional path; NaN below `min_n` errors):
      empirical: mean(1[fc + e > c])
      smoothed:  blended 50/50 with the fitted Student-t survival function
      floored:   clamped to [1/(2n), 1 - 1/(2n)]
    """
    e = np.asarray(errors, dtype=float)
    n = len(e)
    if n < min_n or not np.isfinite(forecast):
        return np.nan
    emp = float(np.mean(forecast + e > threshold))
    if t_params is None:
        t_params = fit_student_t(e)
    df_, loc, scale = t_params
    t_tail = float(stats.t.sf(threshold - forecast, df_, loc=loc, scale=scale))
    p = (1.0 - T_BLEND_WEIGHT) * emp + T_BLEND_WEIGHT * t_tail
    return tail_floor(p, n) if apply_floor else p


# =============================================================================
# Isotonic recalibration — pure-numpy PAVA path (labor)
# =============================================================================

def _pava(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators. Returns (sorted unique x, isotonic fitted y)."""
    order = np.argsort(x, kind="mergesort")
    xs = np.asarray(x, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    vals: list[float] = []
    wts: list[float] = []
    counts: list[int] = []
    for yi in ys:
        vals.append(float(yi)); wts.append(1.0); counts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            c = counts[-2] + counts[-1]
            vals[-2:] = [v]; wts[-2:] = [w]; counts[-2:] = [c]
    fitted = np.repeat(np.array(vals), np.array(counts, dtype=int))
    # Collapse duplicate x (fitted is constant within a block, so mean is safe)
    ux, inv = np.unique(xs, return_inverse=True)
    uy = np.zeros(len(ux))
    cnt = np.zeros(len(ux))
    np.add.at(uy, inv, fitted)
    np.add.at(cnt, inv, 1.0)
    return ux, uy / cnt


def apply_isotonic(p: float, hist_probs, hist_outcomes,
                   min_obs: int = MIN_N_ISOTONIC) -> float:
    """Recalibrate probability `p` with isotonic regression fit on past
    (prob, outcome) pairs. Identity when history < min_obs (small-sample guard).
    Output is tail-floored at [1/(2m), 1 - 1/(2m)], m = history size."""
    if not np.isfinite(p):
        return p
    hp = np.asarray(hist_probs, dtype=float)
    ho = np.asarray(hist_outcomes, dtype=float)
    mask = np.isfinite(hp) & np.isfinite(ho)
    hp, ho = hp[mask], ho[mask]
    m = len(hp)
    if m < min_obs:
        return p
    ux, uy = _pava(hp, ho)
    out = float(np.interp(p, ux, uy))
    return tail_floor(out, m)


def expanding_isotonic(probs, outcomes, min_obs: int = MIN_N_ISOTONIC) -> np.ndarray:
    """Leak-free expanding isotonic: the value at index i is calibrated using
    only pairs strictly before i (identity until min_obs history exists)."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    out = np.empty(len(probs))
    for i in range(len(probs)):
        out[i] = apply_isotonic(probs[i], probs[:i], outcomes[:i], min_obs=min_obs)
    return out


# =============================================================================
# Isotonic recalibration — sklearn layer with shrinkage (inflation)
# =============================================================================

class IsotonicLayer:
    """
    Per-threshold isotonic recalibration of probabilities. A threshold's model
    is only fit when it has >= min_n (prob, outcome) pairs; otherwise transform
    is the identity for that threshold. No-leakage is the CALLER's contract:
    fit only on observations strictly before the point being scored (see
    validate_calibration for the expanding-window reference implementation).

    The output is shrunk toward the raw probability
    (shrinkage * iso(p) + (1 - shrinkage) * p): pure isotonic produces hard
    step jumps fit to past regimes that degrade Brier under regime shifts,
    while the shrunk layer keeps its monotone correction with bounded damage.
    """

    def __init__(self, min_n: int = MIN_ISOTONIC_N,
                 shrinkage: float = ISO_SHRINKAGE):
        self.min_n = min_n
        self.shrinkage = shrinkage
        self.models: dict[float, object] = {}

    def fit(self, pairs: dict[float, tuple[np.ndarray, np.ndarray]]) -> "IsotonicLayer":
        """pairs: {threshold: (probs, binary outcomes)}."""
        from sklearn.isotonic import IsotonicRegression
        self.models = {}
        for thr, (p, y) in pairs.items():
            p = np.asarray(p, dtype=float)
            y = np.asarray(y, dtype=float)
            mask = np.isfinite(p) & np.isfinite(y)
            if mask.sum() < self.min_n:
                continue
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p[mask], y[mask])
            self.models[thr] = iso
        return self

    def transform(self, threshold: float, prob: float) -> float:
        model = self.models.get(threshold)
        if model is None or not np.isfinite(prob):
            return prob
        iso_p = float(model.predict(np.array([prob]))[0])
        return self.shrinkage * iso_p + (1.0 - self.shrinkage) * prob

    def is_fitted(self, threshold: float) -> bool:
        return threshold in self.models


# =============================================================================
# ErrorStore — persistable, horizon-tagged, as-of filterable (inflation)
# =============================================================================

class ErrorStore:
    """
    Store of out-of-sample errors e = actual - forecast, tagged with the
    forecast horizon and the target date.

    `frame` columns: date (datetime64), horizon (int), error (float).
    Optional exclude_windows (e.g. COVID shock) are dropped on construction.
    """

    COLUMNS = ["date", "horizon", "error"]

    def __init__(self, frame: pd.DataFrame,
                 exclude_windows: list[tuple[str, str]] | None = None):
        f = frame.copy()
        f["date"] = pd.to_datetime(f["date"])
        f["horizon"] = f["horizon"].astype(int)
        f["error"] = f["error"].astype(float)
        f = f.dropna(subset=["error"])
        if exclude_windows:
            for start, end in exclude_windows:
                mask = (f["date"] >= pd.Timestamp(start)) & (f["date"] <= pd.Timestamp(end))
                f = f[~mask]
        self.frame = f[self.COLUMNS].sort_values("date").reset_index(drop=True)

    # -- construction / persistence -------------------------------------------
    @classmethod
    def from_records(cls, records: list[dict],
                     exclude_windows: list[tuple[str, str]] | None = None
                     ) -> "ErrorStore":
        return cls(pd.DataFrame(records, columns=cls.COLUMNS),
                   exclude_windows=exclude_windows)

    def append(self, date, horizon: int, error: float) -> None:
        """Append one realized error (e.g. from a post-release recap)."""
        row = pd.DataFrame([{"date": pd.Timestamp(date),
                             "horizon": int(horizon),
                             "error": float(error)}])
        self.frame = (pd.concat([self.frame, row], ignore_index=True)
                      .drop_duplicates(subset=["date", "horizon"], keep="last")
                      .sort_values("date").reset_index(drop=True))

    def save(self, path: Path | str) -> None:
        self.frame.to_csv(path, index=False)

    @classmethod
    def load(cls, path: Path | str,
             exclude_windows: list[tuple[str, str]] | None = None
             ) -> "ErrorStore":
        return cls(pd.read_csv(path), exclude_windows=exclude_windows)

    # -- selection -------------------------------------------------------------
    def _visible(self, as_of=None) -> pd.DataFrame:
        if as_of is None:
            return self.frame
        return self.frame[self.frame["date"] <= pd.Timestamp(as_of)]

    def select(self, horizon: int, as_of=None,
               min_n: int = MIN_HORIZON_N) -> np.ndarray:
        """
        Errors for one horizon, with the spec's small-sample guard:
          1. n(h) >= min_n            -> that horizon's errors
          2. pool adjacent horizons   -> h-1, h, h+1 if that reaches min_n
          3. fallback                 -> all-horizon errors scaled by the
                                         sqrt(h) relative-dispersion factor
        """
        vis = self._visible(as_of)
        own = vis[vis["horizon"] == horizon]["error"].values
        if len(own) >= min_n:
            return own

        pooled = vis[vis["horizon"].isin([horizon - 1, horizon, horizon + 1])]
        if len(pooled) >= min_n:
            return pooled["error"].values

        all_err = vis["error"].values
        if len(all_err) == 0:
            return all_err
        h_bar = float(vis["horizon"].mean())
        scale = np.sqrt(horizon / h_bar) if h_bar > 0 else 1.0
        return all_err * scale

    def vol_scale(self, as_of=None, window: int = VOL_WINDOW,
                  clip: tuple[float, float] = VOL_CLIP,
                  min_n: int = MIN_VOL_N) -> float:
        """
        Vol-conditioning factor: trailing `window`-obs error MAD over
        full-sample MAD, clipped. Identity (1.0) when n < min_n.
        """
        vis = self._visible(as_of)
        e = vis.sort_values("date")["error"].values
        if len(e) < min_n:
            return 1.0
        full_mad = _mad(e)
        recent_mad = _mad(e[-window:])
        if full_mad <= 0 or not np.isfinite(full_mad) or not np.isfinite(recent_mad):
            return 1.0
        return float(np.clip(recent_mad / full_mad, clip[0], clip[1]))

    def n(self, as_of=None) -> int:
        return len(self._visible(as_of))


# =============================================================================
# OOSCalibrator — array-based per-target calibrator (labor)
# =============================================================================

class OOSCalibrator:
    """Per-target calibrator built from chronologically ordered OOS errors
    (e = actual - forecast), optionally tagged with horizons."""

    def __init__(self, errors, horizons=None,
                 min_per_bucket: int = MIN_PER_BUCKET,
                 vol_window: int = VOL_WINDOW,
                 vol_clip: tuple[float, float] = VOL_CLIP,
                 min_n_vol: int = MIN_N_VOL,
                 min_n_isotonic: int = MIN_N_ISOTONIC,
                 min_prob_n: int = MIN_PROB_N):
        errors = np.asarray(errors, dtype=float)
        if horizons is not None:
            horizons = np.asarray(horizons, dtype=float)
            if len(horizons) != len(errors):
                raise ValueError("errors and horizons must have equal length")
        mask = np.isfinite(errors)
        if horizons is not None:
            mask &= np.isfinite(horizons)
            horizons = horizons[mask]
        self.errors = errors[mask]
        self.horizons = horizons
        self.min_per_bucket = min_per_bucket
        self.vol_window = vol_window
        self.vol_clip = vol_clip
        self.min_n_vol = min_n_vol
        self.min_n_isotonic = min_n_isotonic
        self.min_prob_n = min_prob_n
        self._t_cache: dict = {}

    # -- construction ----------------------------------------------------------
    @classmethod
    def from_walkforward(cls, df: pd.DataFrame, forecast_col: str = "forecast",
                         actual_col: str = "actual", date_col: str = "date",
                         horizon_col: str | None = None,
                         exclude_windows: tuple = (), **kwargs) -> "OOSCalibrator":
        """Build from a walk-forward results frame. `exclude_windows` is an
        iterable of (start, end) date strings excluded from the error store
        (e.g. COVID windows the repo already excludes from evaluation)."""
        d = df.dropna(subset=[forecast_col, actual_col]).copy()
        if date_col in d.columns:
            dates = pd.to_datetime(d[date_col])
            keep = pd.Series(True, index=d.index)
            for start, end in exclude_windows:
                keep &= ~((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)))
            d = d[keep]
            d = d.iloc[np.argsort(pd.to_datetime(d[date_col]).values, kind="mergesort")]
        errors = (d[actual_col] - d[forecast_col]).to_numpy(dtype=float)
        horizons = d[horizon_col].to_numpy(dtype=float) if horizon_col else None
        return cls(errors, horizons=horizons, **kwargs)

    # -- error-store maintenance (recap path) ----------------------------------
    def append_error(self, error: float, horizon: float | None = None) -> None:
        """Append a newly realized OOS error (actual - forecast)."""
        if not np.isfinite(error):
            return
        self.errors = np.append(self.errors, float(error))
        if self.horizons is not None:
            self.horizons = np.append(
                self.horizons, float(horizon) if horizon is not None else np.nan)
        self._t_cache.clear()

    def n_errors(self, horizon: float | None = None) -> int:
        errors, _ = self._select(horizon)
        return int(len(errors))

    # -- horizon bucket selection -----------------------------------------------
    def _select(self, horizon: float | None) -> tuple[np.ndarray, float]:
        """Return (errors, dispersion_scale) for a horizon. Falls back from the
        exact bucket -> pooled adjacent horizons -> all errors scaled by
        sqrt(h) relative dispersion."""
        if horizon is None or self.horizons is None:
            return self.errors, 1.0
        for k in (0, 1, 2):
            mask = np.abs(self.horizons - horizon) <= k
            if mask.sum() >= self.min_per_bucket:
                return self.errors[mask], 1.0
        h_ref = float(np.median(self.horizons)) if len(self.horizons) else 1.0
        scale = math.sqrt(max(float(horizon), 1e-9) / max(h_ref, 1e-9))
        return self.errors, scale

    def _t_params(self, key, errors: np.ndarray):
        if key not in self._t_cache:
            self._t_cache[key] = fit_t_params(errors)
        return self._t_cache[key]

    # -- intervals ----------------------------------------------------------------
    def interval(self, forecast: float, level: float = 0.90,
                 horizon: float | None = None,
                 vol_condition: bool | None = None) -> tuple[float, float]:
        """Signed split-conformal interval.

        vol_condition:
          None  — auto: apply vol-conditioning when n >= min_n_vol (per spec,
                  only where n >= 80).
          True  — series-level eligibility was established externally (the
                  target's full error store has n >= 80); used by expanding
                  evaluations whose history is temporarily smaller. The factor
                  itself still requires at least 2x the vol window of errors.
          False — never apply.
        """
        errors, hscale = self._select(horizon)
        if len(errors) == 0:
            return (np.nan, np.nan)
        e = errors * hscale
        if vol_condition is None:
            min_n_factor = self.min_n_vol
            vol_condition = len(e) >= self.min_n_vol
        else:
            min_n_factor = 2 * self.vol_window
        vol = vol_scale_factor(e, window=self.vol_window, clip=self.vol_clip,
                               min_n=min_n_factor) if vol_condition else 1.0
        return conformal_interval(forecast, e, level=level, scale=vol)

    # -- threshold probabilities ----------------------------------------------------
    def _prob_errors(self, horizon: float | None,
                     vol_condition: bool | None) -> tuple[np.ndarray, tuple]:
        """Error set (optionally vol-conditioned) + cached t-params for probs.
        Vol-conditioning the probability error distribution keeps the threshold
        probabilities coherent with the vol-conditioned intervals; same
        eligibility semantics as `interval`."""
        errors, hscale = self._select(horizon)
        e = errors * hscale
        if vol_condition is None:
            min_n_factor = self.min_n_vol
            vol_condition = len(e) >= self.min_n_vol
        else:
            min_n_factor = 2 * self.vol_window
        vol = vol_scale_factor(e, window=self.vol_window, clip=self.vol_clip,
                               min_n=min_n_factor) if vol_condition else 1.0
        e = e * vol
        key = ("p", horizon, round(hscale * vol, 9), len(e))
        return e, self._t_params(key, e)

    def prob_above(self, forecast: float, threshold: float,
                   horizon: float | None = None,
                   hist_probs=None, hist_outcomes=None,
                   vol_condition: bool | None = None) -> float:
        """P(y > threshold) via t-blended empirical OOS-error CDF + tail floor.
        Pass (hist_probs, hist_outcomes) to add the expanding isotonic layer
        (applied only when history >= min_n_isotonic). NaN below min_prob_n."""
        e, t_params = self._prob_errors(horizon, vol_condition)
        if len(e) < self.min_prob_n:
            return np.nan
        p = t_blend_prob_above(forecast, e, threshold, t_params=t_params)
        if hist_probs is not None and hist_outcomes is not None:
            p = apply_isotonic(p, hist_probs, hist_outcomes,
                               min_obs=self.min_n_isotonic)
        return p

    def prob_below(self, forecast: float, threshold: float,
                   horizon: float | None = None,
                   hist_probs=None, hist_outcomes=None,
                   vol_condition: bool | None = None) -> float:
        """P(y < threshold). The isotonic history, if given, must be stated in
        below-threshold terms (prob of being below vs outcome y < threshold)."""
        e, t_params = self._prob_errors(horizon, vol_condition)
        if len(e) < self.min_prob_n:
            return np.nan
        p_above_or_eq = t_blend_prob_above(forecast, e, threshold, t_params=t_params)
        if not np.isfinite(p_above_or_eq):
            return np.nan
        p = tail_floor(1.0 - p_above_or_eq, len(e))
        if hist_probs is not None and hist_outcomes is not None:
            p = apply_isotonic(p, hist_probs, hist_outcomes,
                               min_obs=self.min_n_isotonic)
        return p


# =============================================================================
# Calibrator — wraps ErrorStore + IsotonicLayer; persisted with models
# =============================================================================

@dataclass
class Calibrator:
    """
    Bundles an ErrorStore with an optional isotonic layer (inflation wiring).
    Pickled alongside the fitted-models artifact and refit at the system's
    refit cadence.
    """
    store: ErrorStore
    isotonic: IsotonicLayer | None = None
    use_vol: bool = True
    meta: dict = field(default_factory=dict)

    def interval(self, forecast: float, horizon: int,
                 confidence: float = 0.90, as_of=None) -> tuple[float, float]:
        errors = self.store.select(horizon, as_of=as_of)
        vol = self.store.vol_scale(as_of=as_of) if self.use_vol else 1.0
        return conformal_interval(forecast, errors, level=confidence,
                                  scale=vol, method="rank")

    def threshold_probs(self, forecast: float, horizon: int,
                        thresholds: list[float], as_of=None) -> dict[float, float]:
        """Calibrated P(y > c) for each threshold c (isotonic applied last,
        then re-floored so the tails never collapse to exactly 0 or 1)."""
        errors = self.store.select(horizon, as_of=as_of)
        if len(errors) < MIN_PROB_N_EMP:
            return {c: np.nan for c in thresholds}
        t_params = fit_student_t(errors)
        n = len(errors)
        out = {}
        for c in thresholds:
            p = threshold_probability(forecast, errors, c, t_params=t_params)
            if self.isotonic is not None:
                p = tail_floor(self.isotonic.transform(c, p), n)
            out[c] = p
        return out


# =============================================================================
# Expanding-window validation harness (the Phase-1 gate; inflation)
# =============================================================================

def expanding_raw_probs(frame: pd.DataFrame, thresholds: list[float],
                        exclude_windows: list[tuple[str, str]] | None = None
                        ) -> pd.DataFrame:
    """
    Compute raw (pre-isotonic) calibrated probabilities for every row of a
    walk-forward frame, each using only errors known at that row's known_time.

    `frame` columns: known_time, date, horizon, forecast, actual.
    Returns frame + prob_{c} and outcome_{c} columns (NaN where the error
    store visible at known_time is too small).
    """
    store = ErrorStore(
        frame[["date", "horizon"]].assign(
            error=frame["actual"].values - frame["forecast"].values),
        exclude_windows=exclude_windows,
    )
    out = frame.copy().reset_index(drop=True)
    t_cache: dict = {}
    for c in thresholds:
        out[f"prob_{c}"] = np.nan
        out[f"outcome_{c}"] = (out["actual"] > c).astype(float)

    for i, row in out.iterrows():
        errors = store.select(int(row["horizon"]), as_of=row["known_time"])
        if len(errors) < MIN_PROB_N_EMP:
            continue
        key = (row["known_time"], int(row["horizon"]))
        if key not in t_cache:
            t_cache[key] = fit_student_t(errors)
        for c in thresholds:
            out.loc[i, f"prob_{c}"] = threshold_probability(
                row["forecast"], errors, c, t_params=t_cache[key])
    return out


def validate_calibration(frame: pd.DataFrame, thresholds: list[float],
                         eval_start, confidences=(0.90, 0.80),
                         exclude_windows: list[tuple[str, str]] | None = None,
                         use_vol: bool = True,
                         isotonic_min_n: int = MIN_ISOTONIC_N) -> pd.DataFrame:
    """
    Expanding evaluation: for each row with date >= eval_start, build intervals
    and probabilities using ONLY information available at that row's
    known_time (error store as-of filter; isotonic fit on raw-prob pairs with
    date <= known_time, strictly before the evaluation point).

    Returns a per-row detail frame with covered_{conf}, width_{conf},
    cal_prob_{c}, outcome_{c} columns for downstream summarization.
    """
    store = ErrorStore(
        frame[["date", "horizon"]].assign(
            error=frame["actual"].values - frame["forecast"].values),
        exclude_windows=exclude_windows,
    )
    raw = expanding_raw_probs(frame, thresholds, exclude_windows=exclude_windows)

    eval_rows = raw[raw["date"] >= pd.Timestamp(eval_start)].copy()
    t_cache: dict = {}
    records = []
    for _, row in eval_rows.iterrows():
        known = row["known_time"]
        h = int(row["horizon"])
        errors = store.select(h, as_of=known)
        if len(errors) < MIN_PROB_N_EMP:
            continue
        vol = store.vol_scale(as_of=known) if use_vol else 1.0

        rec = {"date": row["date"], "known_time": known, "horizon": h,
               "forecast": row["forecast"], "actual": row["actual"],
               "n_errors": len(errors), "vol_scale": vol}

        for conf in confidences:
            lo, hi = conformal_interval(row["forecast"], errors, level=conf,
                                        scale=vol, method="rank")
            rec[f"lower_{conf}"] = lo
            rec[f"upper_{conf}"] = hi
            rec[f"width_{conf}"] = hi - lo
            rec[f"covered_{conf}"] = float(lo <= row["actual"] <= hi)

        # Isotonic fit strictly on pairs known before this row (no leakage).
        hist = raw[raw["date"] <= known]
        pairs = {c: (hist[f"prob_{c}"].values, hist[f"outcome_{c}"].values)
                 for c in thresholds}
        iso = IsotonicLayer(min_n=isotonic_min_n).fit(pairs)

        key = (known, h)
        if key not in t_cache:
            t_cache[key] = fit_student_t(errors)
        for c in thresholds:
            p = threshold_probability(row["forecast"], errors, c,
                                      t_params=t_cache[key])
            p = tail_floor(iso.transform(c, p), len(errors))
            rec[f"cal_prob_{c}"] = p
            rec[f"outcome_{c}"] = row[f"outcome_{c}"]
            rec[f"brier_{c}"] = (p - row[f"outcome_{c}"]) ** 2
        records.append(rec)

    return pd.DataFrame(records)


# =============================================================================
# Evaluation helpers (validation gates / backtests)
# =============================================================================

def empirical_coverage(actuals, lows, highs) -> float:
    actuals = np.asarray(actuals, dtype=float)
    lows = np.asarray(lows, dtype=float)
    highs = np.asarray(highs, dtype=float)
    mask = np.isfinite(actuals) & np.isfinite(lows) & np.isfinite(highs)
    if mask.sum() == 0:
        return np.nan
    inside = (actuals[mask] >= lows[mask]) & (actuals[mask] <= highs[mask])
    return float(np.mean(inside))


def mean_interval_width(lows, highs) -> float:
    lows = np.asarray(lows, dtype=float)
    highs = np.asarray(highs, dtype=float)
    mask = np.isfinite(lows) & np.isfinite(highs)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(highs[mask] - lows[mask]))


def brier_score(probs, outcomes) -> float:
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    mask = np.isfinite(probs) & np.isfinite(outcomes)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean((probs[mask] - outcomes[mask]) ** 2))
