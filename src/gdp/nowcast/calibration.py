#!/usr/bin/env python3
"""
calibration.py — Expanding-Window Calibration (Phase 5)
========================================================
Two post-hoc calibrators applied out-of-sample in the walk-forward, fit only on
quarters strictly before the one being scored (no lookahead):

  IntervalCalibrator    — conformal-style scaling of (lo, hi) around the center so
                          empirical coverage approaches the target (fixes F2: the
                          90% interval is under-covered at 84%/75%).
  ProbabilityCalibrator — per-threshold Platt (logistic-in-logit) recalibration so
                          predicted P(GDP>T) matches realized frequency (fixes F1:
                          probabilities are biased low, esp. the >2% band).

Both expose fit(history) / transform(current). Calibration that has seen fewer
than `min_obs` past points falls back to the identity, so early quarters are
unchanged.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


PROB_COLS = [(0.0, "prob_gt_0.0"), (1.0, "prob_gt_1.0"),
             (2.0, "prob_gt_2.0"), (3.0, "prob_gt_3.0")]


def apply_calibration(results, prob_cols=PROB_COLS, min_obs: int = 8,
                      shrink: float = 0.5, actual_col: str = "actual"):
    """Add expanding-window calibrated probability columns to a walk-forward
    results DataFrame (no lookahead: row t uses only rows < t to fit).

    Returns a copy with `cal_<col>` for each probability column. Point estimates
    and intervals are unchanged (calibration is a post-hoc layer on probabilities).
    """
    import pandas as pd  # local import keeps module dependency-light

    df = results.sort_values("date").reset_index(drop=True).copy() if "date" in results \
        else results.reset_index().sort_values("date").reset_index(drop=True).copy()
    out = {f"cal_{c}": [] for _, c in prob_cols}
    for t in range(len(df)):
        hist = df.iloc[:t]
        cal = ProbabilityCalibrator(min_obs=min_obs, shrink=shrink)
        if len(hist) >= min_obs:
            raw = {c: hist[c].values for _, c in prob_cols}
            outc = {c: (hist[actual_col].values > T).astype(float) for T, c in prob_cols}
            cal.fit(raw, outc)
        for _, c in prob_cols:
            v = df.loc[t, c]
            out[f"cal_{c}"].append(cal.transform(c, v) if len(hist) >= min_obs else v)
    for k, v in out.items():
        df[k] = v
    return df


def fit_conditional_scale(abserr, disagreement, target: float = 0.90,
                          floor_frac: float = 0.5) -> dict:
    """Fit the conditional-interval scale from historical (|error|, disagreement).

    Returns {a, b, floor, q90}: half-width(disagreement) = max(a+b*disagreement, floor)*q90,
    where q90 is the empirical `target`-quantile of standardized |error|.
    This fitted-sample scaling alone provides no coverage guarantee. Used live: fit
    on the backtest history at quarterly refit, apply to each day's model disagreement.
    """
    import numpy as np
    ae = np.asarray(abserr, float); dis = np.asarray(disagreement, float)
    ok = np.isfinite(ae) & np.isfinite(dis)
    ae, dis = ae[ok], dis[ok]
    if len(ae) < 8:
        # too little history: unconditional fallback (flat scale)
        q = float(np.quantile(ae, target)) if len(ae) else 1.0
        return {"a": q, "b": 0.0, "floor": q, "q90": 1.0}
    if np.all(ae == 0):
        return {"a": 0.0, "b": 0.0, "floor": 0.0, "q90": 1.0}
    a, b = np.linalg.lstsq(np.column_stack([np.ones(len(dis)), dis]), ae, rcond=None)[0]
    floor = floor_frac * float(np.median(ae))
    scale = np.maximum(a + b * dis, max(floor, np.finfo(float).eps))
    q90 = float(np.quantile(ae / scale, target))
    return {"a": float(a), "b": float(b), "floor": float(floor), "q90": q90}


def conditional_band(disagreement: float, params: dict) -> float:
    """Half-width for a given model disagreement, from fit_conditional_scale params."""
    if params is None or disagreement is None or (isinstance(disagreement, float) and np.isnan(disagreement)):
        return np.nan
    s = max(params["a"] + params["b"] * disagreement, params["floor"])
    return s * params["q90"]


def conditional_interval(df, target: float = 0.90, min_obs: int = 12,
                         floor_frac: float = 0.5, smooth_span: int = 6, min_quarters: int = 1):
    """Empirical conditional intervals using outcomes released before each forecast.

    This timing-only policy retains the legacy row-count minimum and frozen first
    available error floor. Optional min_quarters imposes a unique-target minimum
    (default one preserves the timing-only comparison). Repeated rows are not
    independent quarters, and fitting
    a scale and empirical quantile on them provides no conformal coverage guarantee.
    Rows without sufficient eligible history retain their bootstrap intervals.
    Date-only releases are usable strictly after release day. Missing or conflicting
    timing metadata fails closed. Output preserves caller row order and index.
    """
    import pandas as pd

    if not 0 < target < 1 or min_obs < 1 or min_quarters < 1 or floor_frac < 0:
        raise ValueError("Invalid conditional interval calibration parameters")
    d = df.reset_index(drop=True).copy()
    original_index = df.index.copy()
    if "quarter" not in d:
        d["quarter"] = None
    def quarter(value):
        try:
            return pd.Period(str(value).replace("-Q", "Q"), freq="Q")
        except (ValueError, TypeError):
            return pd.NaT
    d["_q"] = d.quarter.map(quarter)
    d["_ref"] = pd.to_datetime(d.get("ref_date", pd.Series(pd.NaT, index=d.index)), errors="coerce", utc=True).dt.normalize()
    if d[d["_ref"].notna()].duplicated(["_q", "_ref"]).any():
        raise ValueError("Duplicate quarter/reference-date interval keys")
    explicit = pd.to_datetime(d.get("release_date", pd.Series(pd.NaT, index=d.index)), errors="coerce", utc=True).dt.normalize()
    days = pd.to_numeric(d.get("days_to_release", pd.Series(np.nan, index=d.index)), errors="coerce")
    valid_days = np.isfinite(days) & (days >= 0) & (days % 1 == 0)
    derived = d["_ref"] + pd.to_timedelta(days.where(valid_days), unit="D")
    conflict = explicit.notna() & derived.notna() & (explicit != derived)
    d["_release"] = explicit.fillna(derived).mask(conflict)
    # A target has one actual first-release date. Conflicting receipts cannot
    # establish its availability; quarantine that target across all rows.
    conflicting_target = d.groupby("_q")["_release"].transform("nunique") > 1
    target_with_conflict = conflict.groupby(d["_q"]).transform("any").fillna(False)
    d.loc[conflicting_target | target_with_conflict, "_release"] = pd.NaT

    def disagree(row):
        values = [value for value in (row.get("bridge"), row.get("factor"), row.get("kalman"))
                  if value is not None and np.isfinite(value)]
        return max(values)-min(values) if len(values) >= 2 else np.nan
    d["disagreement_raw"] = d.apply(disagree, axis=1)
    d["disagreement"] = d["disagreement_raw"]
    order = d.sort_values(["_ref", "_q"], kind="stable", na_position="last").index
    dated = [i for i in order if pd.notna(d.at[i, "_ref"])]
    if smooth_span and smooth_span > 1:
        smooth = d.loc[dated, "disagreement_raw"].ewm(span=smooth_span, adjust=False).mean()
        d.loc[dated, "disagreement"] = smooth
    d["_abserr"] = (d["nowcast"]-d["actual_advance"]).abs()
    d["ci_lower_cond"], d["ci_upper_cond"] = d["ci_lower"], d["ci_upper"]
    d["band_cond"] = (d["ci_upper"]-d["ci_lower"])/2
    d["conditional_history_rows"] = 0
    d["conditional_history_quarters"] = 0
    d["conditional_status"] = "bootstrap_insufficient_history"
    valid_history = (d["_ref"].notna() & d["_release"].notna() & d["_q"].notna()
                     & (d["_ref"] < d["_release"])
                     & np.isfinite(d["_abserr"]) & np.isfinite(d["disagreement"]))
    global_floor = None
    for i in order:
        ref, q = d.at[i, "_ref"], d.at[i, "_q"]
        if pd.isna(ref) or pd.isna(q) or pd.isna(d.at[i, "_release"]):
            d.at[i, "conditional_status"] = "bootstrap_missing_timing"
            continue
        past = d[valid_history & (d["_q"] < q) & (d["_release"] < ref)].sort_values(["_ref", "_q"], kind="stable")
        d.at[i, "conditional_history_rows"] = len(past)
        d.at[i, "conditional_history_quarters"] = past["_q"].nunique()
        if global_floor is None and len(past):
            global_floor = floor_frac * float(past["_abserr"].median())
        if len(past) < min_obs or past["_q"].nunique() < min_quarters or global_floor is None:
            continue
        if not np.isfinite(d.at[i, "nowcast"]) or not np.isfinite(d.at[i, "disagreement"]):
            d.at[i, "conditional_status"] = "bootstrap_missing_prediction"
            continue
        X = np.column_stack([np.ones(len(past)), past["disagreement"].values])
        a, b = np.linalg.lstsq(X, past["_abserr"].values, rcond=None)[0]
        scale = np.maximum(a+b*past["disagreement"].values, global_floor)
        # Degenerate zero-error histories cannot support a finite standardized
        # scale; retain bootstrap rather than divide by zero or claim zero risk.
        if not np.isfinite(scale).all() or (scale <= 0).any():
            d.at[i, "conditional_status"] = "bootstrap_degenerate_scale"
            continue
        quantile = float(np.quantile(past["_abserr"].values/scale, target))
        width = max(a+b*d.at[i, "disagreement"], global_floor)*quantile
        if not np.isfinite(width) or width < 0:
            d.at[i, "conditional_status"] = "bootstrap_degenerate_scale"
            continue
        d.at[i, "band_cond"] = width
        d.at[i, "ci_lower_cond"] = d.at[i, "nowcast"]-width
        d.at[i, "ci_upper_cond"] = d.at[i, "nowcast"]+width
        d.at[i, "conditional_status"] = "conditional_released_history"
    d = d.drop(columns=["_q", "_ref", "_release", "_abserr"])
    d.index = original_index
    return d


class IntervalCalibrator:
    """Conformal scaling of prediction intervals to hit a target coverage.

    For each past quarter, the 'required scale' to just contain the actual is
        s_i = (actual_i - center_i) / (hi_i - center_i)   if actual_i >= center_i
        s_i = (center_i - actual_i) / (center_i - lo_i)   otherwise
    The applied scale is the `target`-quantile of {s_i}; intervals are then
    stretched around the center by that factor. This is distribution-free and
    stable on small samples.
    """

    def __init__(self, target: float = 0.90, min_obs: int = 6):
        self.target = target
        self.min_obs = min_obs
        self.scale_ = 1.0

    def fit(self, center, lo, hi, actual) -> "IntervalCalibrator":
        center, lo, hi, actual = map(lambda a: np.asarray(a, float), (center, lo, hi, actual))
        ok = ~(np.isnan(center) | np.isnan(lo) | np.isnan(hi) | np.isnan(actual))
        center, lo, hi, actual = center[ok], lo[ok], hi[ok], actual[ok]
        if len(actual) < self.min_obs:
            self.scale_ = 1.0
            return self
        up = hi - center
        dn = center - lo
        s = np.where(
            actual >= center,
            np.divide(actual - center, up, out=np.zeros_like(up), where=up > _EPS),
            np.divide(center - actual, dn, out=np.zeros_like(dn), where=dn > _EPS),
        )
        # target-quantile scale, capped to a sane band so a few extreme (e.g. COVID)
        # residuals can't balloon the interval. May widen or tighten toward target.
        self.scale_ = float(np.clip(np.quantile(s, self.target), 0.5, 2.0))
        return self

    def transform(self, center: float, lo: float, hi: float) -> tuple[float, float]:
        if any(np.isnan(v) for v in (center, lo, hi)):
            return lo, hi
        return (center - self.scale_ * (center - lo),
                center + self.scale_ * (hi - center))


class ProbabilityCalibrator:
    """Per-key single-parameter debiasing in logit space.

    The diagnostic shows a systematic *level* bias (predicted P(GDP>T) below
    realized frequency at every band), not a slope problem. A 2-parameter Platt
    fit diverges on the ~10-25 expanding points available. Instead we fit ONE
    parameter — a logit-space shift `b` — by matching the mean calibrated
    probability to the realized frequency over history:

        calibrated = sigmoid(logit(raw) + b),  b solved so mean(calibrated) ~ mean(outcome)

    This is robust on tiny samples, cannot diverge, and directly removes the
    measured bias. Falls back to identity when too few points or one class only.
    Optional `shrink` (0..1) damps the correction toward identity.
    """

    # shrink=0.5 chosen by expanding-window OOS sweep on walkforward_results.csv:
    # best mean Brier (0.228 vs raw 0.235) without overshooting per-band gaps.
    def __init__(self, min_obs: int = 8, shrink: float = 0.5):
        self.min_obs = min_obs
        self.shrink = shrink
        self.shift_: dict[str, float] = {}

    def fit(self, raw_probs: dict[str, np.ndarray], outcomes: dict[str, np.ndarray]):
        self.shift_ = {}
        for key, p in raw_probs.items():
            y = np.asarray(outcomes[key], float)
            p = np.asarray(p, float)
            ok = ~(np.isnan(p) | np.isnan(y))
            p, y = p[ok], y[ok]
            if len(y) < self.min_obs or y.min() == y.max():
                self.shift_[key] = 0.0  # identity
                continue
            self.shift_[key] = (1.0 - self.shrink) * self._solve_shift(p, y.mean())
        return self

    def transform(self, key: str, raw_prob: float) -> float:
        b = self.shift_.get(key, 0.0)
        if b == 0.0 or np.isnan(raw_prob):
            return raw_prob
        return float(_sigmoid(_logit(np.array([raw_prob]))[0] + b))

    @staticmethod
    def _solve_shift(p: np.ndarray, target_mean: float) -> float:
        """Find b so mean(sigmoid(logit(p)+b)) == target_mean. Monotone -> bisection."""
        target_mean = float(np.clip(target_mean, _EPS, 1 - _EPS))
        lz = _logit(p)
        f = lambda b: np.mean(_sigmoid(lz + b)) - target_mean
        lo, hi = -10.0, 10.0
        if f(lo) > 0:  # already above target at extreme low shift
            return lo
        if f(hi) < 0:
            return hi
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
