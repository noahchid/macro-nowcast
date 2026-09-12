"""
hf_adjust.py — High-Frequency Component Adjustment Layer
========================================================
Wires the daily/weekly high-frequency (HF) panel (financial conditions, credit
spreads, USD, yield curve, equities, VIX, jobless claims) into the component
bridge forecasts so the nowcast *moves intra-quarter* as HF data arrives —
between the monthly hard-data releases the bridges rely on.

Design (bounded adjustments can still improve or worsen forecasts):

1. `predictor_component_map` in `daily_sources.yaml` maps each HF feature to the
   GDP components it should inform.
2. `build_hf_quarterly` aggregates the daily levels to quarterly features
   (level / yoy / mom), including the *current partial quarter* (quarter-to-date
   mean) so the last row updates every day.
3. `HFAdjuster` learns, per component, the marginal relationship between the
   z-scored HF features and the component's *bridge residual* (the part the
   bridge misses) via ridge with no intercept. Regressing on the OLS residual
   estimates an incremental association; it does not establish independent
   information or out-of-sample forecasting skill.
4. At nowcast time the fitted map turns the current quarter-to-date HF z-scores
   into a small, clipped additive nudge on each component point forecast.

Clipping bounds each component adjustment, but does not guarantee accuracy.
Deployment choices require explicit trajectory comparisons; no automatic skill
promotion gate is implemented here. Ensemble weights reflect combined bridge
performance rather than separately validating each HF adjustment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError, OverflowError):
        return False


def feature_specs(daily_config: dict) -> dict:
    """{feature_key: (daily_series, transform)} for every mapped HF feature."""
    series_transform = {}
    for section in ("daily_fred", "weekly_fred"):
        for name, spec in daily_config.get(section, {}).items():
            series_transform[name] = spec.get("transform", "level")
    specs = {}
    for feat_key, spec in daily_config.get("predictor_component_map", {}).items():
        series = spec.get("daily_series")
        if series is None:
            continue
        specs[feat_key] = (series, series_transform.get(series, "level"))
    return specs


def component_feature_map(daily_config: dict) -> dict:
    """{component_key: [feature_key, ...]} inverted from predictor_component_map."""
    out = {}
    for feat_key, spec in daily_config.get("predictor_component_map", {}).items():
        for comp in spec.get("components", []):
            out.setdefault(comp, []).append(feat_key)
    return out


def build_hf_quarterly(daily_hf: pd.DataFrame, daily_config: dict) -> pd.DataFrame:
    """Aggregate the raw daily HF panel to quarterly feature columns.

    Levels are quarter means; ``yoy`` is a 4-quarter percent change of the mean
    level, ``mom`` a 1-quarter percent change. The final row is the current
    quarter-to-date value (mean of whatever daily obs have arrived), so it moves
    as new HF data lands. Returns an empty frame if no HF data is available.
    """
    if daily_hf is None or daily_hf.empty:
        return pd.DataFrame()
    specs = feature_specs(daily_config)
    q_level = daily_hf.resample("QS").mean()
    cols = {}
    for feat_key, (series, transform) in specs.items():
        if series not in q_level.columns:
            continue
        lvl = q_level[series]
        if transform == "yoy":
            cols[feat_key] = lvl.pct_change(4, fill_method=None) * 100.0
        elif transform == "mom":
            cols[feat_key] = lvl.pct_change(1, fill_method=None) * 100.0
        else:  # level
            cols[feat_key] = lvl
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols)


class HFAdjuster:
    """Per-component ridge nudge from quarter-to-date HF features."""

    def __init__(self, ridge_alpha: float = 5.0, clip_pp: float = 1.5,
                 min_obs: int = 16, component_scales: dict | None = None):
        self.ridge_alpha = float(ridge_alpha)
        self.clip_pp = float(clip_pp)
        self.min_obs = int(min_obs)
        self.component_scales = dict(component_scales or {})
        for component, value in self.component_scales.items():
            if not _finite(value) or not 0 <= float(value) <= 1:
                raise ValueError(f"HF scale for {component} must be finite and between 0 and 1")
            self.component_scales[component] = float(value)
        self.last_diagnostics = {}
        # Fitted state (all plain python -> picklable / JSON-able)
        self.coefs = {}     # comp -> {feat: beta}
        self.means = {}     # feat -> mean (training)
        self.stds = {}      # feat -> std (training)

    # ---- fit -------------------------------------------------------------
    def fit(self, hf_quarterly, component_residuals, comp_feature_map,
            exclude_quarters=None, train_end=None):
        """Learn per-component HF->residual maps on data up to ``train_end``.

        component_residuals: {comp: Series(index=quarter)} of bridge residuals
        (actual - fitted). comp_feature_map: {comp: [feature_key,...]}.
        """
        from sklearn.linear_model import Ridge

        self.coefs, self.means, self.stds = {}, {}, {}
        self.last_diagnostics = {}
        if hf_quarterly is None or hf_quarterly.empty:
            return self
        exclude_ts = {pd.Timestamp(q) for q in (exclude_quarters or [])}
        hfq = hf_quarterly.replace([np.inf, -np.inf], np.nan)
        if train_end is not None:
            hfq = hfq[hfq.index <= pd.Timestamp(train_end)]

        # Feature standardisation from the training HF sample (ex-excluded qtrs).
        train_mask = ~hfq.index.isin(exclude_ts)
        for feat in hfq.columns:
            col = hfq.loc[train_mask, feat].dropna()
            if len(col) >= self.min_obs and col.std(ddof=0) > 1e-9:
                self.means[feat] = float(col.mean())
                self.stds[feat] = float(col.std(ddof=0))

        for comp, feats in comp_feature_map.items():
            resid = component_residuals.get(comp)
            if resid is None or len(resid) == 0:
                continue
            usable = [f for f in feats if f in self.means]
            if not usable:
                continue
            y = resid.replace([np.inf, -np.inf], np.nan).copy()
            y.index = pd.to_datetime(y.index)
            df = hfq[usable].join(y.rename("_resid"), how="inner")
            df = df[~df.index.isin(exclude_ts)].dropna()
            if len(df) < self.min_obs:
                # Fall back to whichever leading features keep >= min_obs rows.
                chosen = None
                for k in range(len(usable) - 1, 0, -1):
                    sub = usable[:k]
                    d2 = hfq[sub].join(y.rename("_resid"), how="inner")
                    d2 = d2[~d2.index.isin(exclude_ts)].dropna()
                    if len(d2) >= self.min_obs:
                        chosen, df = sub, d2
                        break
                if chosen is None:
                    continue
                usable = chosen
            Z = np.column_stack([
                (df[f].values - self.means[f]) / self.stds[f] for f in usable
            ])
            model = Ridge(alpha=self.ridge_alpha, fit_intercept=False)
            model.fit(Z, df["_resid"].values)
            self.coefs[comp] = {f: float(b) for f, b in zip(usable, model.coef_)}
        return self

    # ---- predict ---------------------------------------------------------
    def adjust(self, component_fcs, hf_row):
        """Return (adjusted_fcs, applied, adjustments) for one QTD HF row."""
        adjusted = dict(component_fcs)
        applied = {k: False for k in component_fcs}
        adjustments = {}
        self.last_diagnostics = {}
        if not self.coefs or hf_row is None:
            return adjusted, applied, adjustments
        for comp, betas in self.coefs.items():
            if comp not in component_fcs:
                continue
            scale = getattr(self, "component_scales", {}).get(comp, 1.0)
            diagnostics = {"feature_contributions": {}, "skipped_features": [],
                           "raw": None, "scaled": None, "applied": 0.0,
                           "clipped": False, "scale": scale, "status": "no_usable_features"}
            self.last_diagnostics[comp] = diagnostics
            if not _finite(component_fcs[comp]):
                diagnostics["status"] = "nonfinite_forecast"
                continue
            nudge = 0.0
            for feat, beta in betas.items():
                val = hf_row.get(feat, np.nan)
                mean, std = self.means.get(feat), self.stds.get(feat)
                if not all(_finite(v) for v in (val, beta, mean, std)) or float(std) <= 0:
                    diagnostics["skipped_features"].append(feat)
                    continue
                z = (float(val) - float(mean)) / float(std)
                contribution = float(beta) * z
                if not _finite(contribution) or not _finite(nudge + contribution):
                    diagnostics["skipped_features"].append(feat)
                    continue
                nudge += contribution
                diagnostics["feature_contributions"][feat] = float(contribution)
            if not diagnostics["feature_contributions"]:
                continue
            scaled = nudge * scale
            final = float(np.clip(scaled, -self.clip_pp, self.clip_pp))
            if not _finite(component_fcs[comp] + final):
                diagnostics["status"] = "nonfinite_adjusted_forecast"
                continue
            adjusted[comp] = component_fcs[comp] + final
            if scale != 0:
                applied[comp] = True
                adjustments[comp] = final
            diagnostics.update(raw=float(nudge), scaled=float(scaled), applied=final,
                               clipped=bool(scaled != final),
                               status="disabled" if scale == 0 else "applied")
        return adjusted, applied, adjustments

    # ---- (de)serialise ---------------------------------------------------
    def to_dict(self):
        return {
            "ridge_alpha": self.ridge_alpha,
            "clip_pp": self.clip_pp,
            "min_obs": self.min_obs,
            "component_scales": getattr(self, "component_scales", {}),
            "coefs": self.coefs,
            "means": self.means,
            "stds": self.stds,
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(ridge_alpha=d.get("ridge_alpha", 5.0),
                  clip_pp=d.get("clip_pp", 1.5),
                  min_obs=d.get("min_obs", 16),
                  component_scales=d.get("component_scales", {}))
        obj.coefs = d.get("coefs", {})
        obj.means = d.get("means", {})
        obj.stds = d.get("stds", {})
        return obj


    @classmethod
    def from_config(cls, daily_config):
        """Create an unfitted adjuster from optional explicit HF settings."""
        settings = daily_config.get("hf_adjustment", {})
        return cls(ridge_alpha=settings.get("ridge_alpha", 5.0),
                   clip_pp=settings.get("clip_pp", 1.5),
                   min_obs=settings.get("min_obs", 16),
                   component_scales=settings.get("component_scales", {}))
