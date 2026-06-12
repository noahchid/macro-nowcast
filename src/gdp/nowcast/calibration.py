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
    where q90 is the conformal `target`-quantile of standardized |error|. Used live: fit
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
    a, b = np.linalg.lstsq(np.column_stack([np.ones(len(dis)), dis]), ae, rcond=None)[0]
    floor = floor_frac * float(np.median(ae))
    scale = np.maximum(a + b * dis, floor)
    q90 = float(np.quantile(ae / scale, target))
    return {"a": float(a), "b": float(b), "floor": float(floor), "q90": q90}


def conditional_band(disagreement: float, params: dict) -> float:
    """Half-width for a given model disagreement, from fit_conditional_scale params."""
    if params is None or disagreement is None or (isinstance(disagreement, float) and np.isnan(disagreement)):
        return np.nan
    s = max(params["a"] + params["b"] * disagreement, params["floor"])
    return s * params["q90"]


def conditional_interval(df, target: float = 0.90, min_obs: int = 12,
                         floor_frac: float = 0.5, smooth_span: int = 6):
    """Expanding-window conformal CONDITIONAL prediction interval.

    Goal: a confident baseline (tight when the models agree) that widens only when
    there is a real signal the nowcast is in trouble. Model disagreement is that
    signal (corr +0.48 with |error|; external vol adds nothing incremental).

    For each quarter (in time order), using only PRIOR quarters:
      1. scale_t  = a + b * disagreement_t   (OLS of |error| on disagreement, clipped
                    to a floor so it never collapses to ~0)
      2. u_i      = |error_i| / scale_i        (conformal nonconformity scores, past)
      3. band_t   = scale_t * quantile(u_past, target)
      4. ci       = nowcast ± band_t

    This is conformal (≈`target` coverage by construction) AND conditional (tight when
    scale_t is low, wide when high). Rows before `min_obs` history keep their existing
    bootstrap ci (passed through). Returns df with ci_lower_cond / ci_upper_cond /
    band_cond and a `disagreement` column. No lookahead: quarter Q never sees Q.
    """
    import numpy as np
    import pandas as pd

    d = df.copy()

    def _disagree(r):
        vals = [v for v in (r.get("bridge"), r.get("factor"), r.get("kalman"))
                if v is not None and not pd.isna(v)]
        return (max(vals) - min(vals)) if len(vals) >= 2 else np.nan
    d["disagreement_raw"] = d.apply(_disagree, axis=1)
    # Causal EWMA smoothing of disagreement so a single release that momentarily splits
    # the models doesn't whipsaw the band width (no lookahead — ewm uses past+current).
    # smooth_span<=1 disables.
    if smooth_span and smooth_span > 1 and "ref_date" in d.columns:
        s = d.sort_values("ref_date")["disagreement_raw"].ewm(span=smooth_span, adjust=False).mean()
        d["disagreement"] = s.reindex(d.index)
    else:
        d["disagreement"] = d["disagreement_raw"]
    d["_abserr"] = (d["nowcast"] - d["actual_advance"]).abs()

    # quarter time-order
    d["_q"] = pd.PeriodIndex(d["quarter"].str.replace("-Q", "Q"), freq="Q")
    qorder = sorted(d["_q"].unique())

    lo, hi, band = {}, {}, {}
    global_floor = None
    for q in qorder:
        past = d[(d["_q"] < q) & d["_abserr"].notna() & d["disagreement"].notna()]
        cur = d[d["_q"] == q]
        if global_floor is None and len(past):
            global_floor = floor_frac * past["_abserr"].median()
        if len(past) < min_obs or global_floor is None:
            for i in cur.index:  # fall back to existing bootstrap ci
                lo[i] = d.at[i, "ci_lower"]; hi[i] = d.at[i, "ci_upper"]
                band[i] = (d.at[i, "ci_upper"] - d.at[i, "ci_lower"]) / 2
            continue
        # 1. fit conditional scale  |error| ~ a + b*disagreement  on past
        X = np.column_stack([np.ones(len(past)), past["disagreement"].values])
        a, b = np.linalg.lstsq(X, past["_abserr"].values, rcond=None)[0]
        floor = global_floor
        scale_past = np.maximum(a + b * past["disagreement"].values, floor)
        # 2-3. conformal quantile of standardized scores
        u = past["_abserr"].values / scale_past
        qq = float(np.quantile(u, target))
        for i in cur.index:
            dis = d.at[i, "disagreement"]
            s = max(a + b * (dis if not pd.isna(dis) else 0.0), floor)
            bw = s * qq
            band[i] = bw
            lo[i] = d.at[i, "nowcast"] - bw
            hi[i] = d.at[i, "nowcast"] + bw
    d["ci_lower_cond"] = pd.Series(lo)
    d["ci_upper_cond"] = pd.Series(hi)
    d["band_cond"] = pd.Series(band)
    return d.drop(columns=["_q", "_abserr"])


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
