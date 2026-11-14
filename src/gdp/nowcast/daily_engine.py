"""
daily_nowcast_engine.py — GDP Daily Nowcast Engine
====================================================
Recomputes the current-quarter GDP nowcast using:
1. Bridge models with latest monthly data + daily updates
2. Factor model with latest indicator panel
3. Ensemble combination

Does NOT refit models — uses pre-fitted models from quarterly run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from gdp.models.bridge_model import BridgeModel
from gdp.models.factor_model import FactorModel
from gdp.models.ensemble import EnsembleCombiner
from gdp.models.aggregator import GDPAggregator


@dataclass
class NowcastResult:
    date: str
    target_quarter: str
    bridge_headline: float
    factor_headline: float
    kalman_headline: float
    ensemble_headline: float
    ci_lower: float
    ci_upper: float
    component_forecasts: dict = field(default_factory=dict)
    component_is_daily_updated: dict = field(default_factory=dict)
    probabilities: dict = field(default_factory=dict)
    headline_samples: Optional[np.ndarray] = None
    freshness: dict = field(default_factory=dict)
    hf_adjustments: dict = field(default_factory=dict)
    hf_diagnostics: dict = field(default_factory=dict)
    degradations: list = field(default_factory=list)
    release_fallbacks: dict = field(default_factory=dict)
    input_alignment: dict = field(default_factory=dict)
    ensemble_audit: dict = field(default_factory=dict)
    bridge_state: dict = field(default_factory=dict)


def _bridge_state_of(model) -> dict:
    """Features/coefficients behind a bridge model's last forecast (never raises)."""
    state = {"model_kind": "main", "coefficients": {}, "features": {},
             "feature_predictors": {}}
    try:
        kind = getattr(model, "last_model_kind", "main")
        features = getattr(model, "last_features", {})
        predictors = getattr(model, "last_feature_predictors", {})
        coefs = model.coefficients() if callable(getattr(model, "coefficients", None)) else {}
        if isinstance(kind, str):
            state["model_kind"] = kind
        if isinstance(features, dict):
            state["features"] = dict(features)
        if isinstance(predictors, dict):
            state["feature_predictors"] = dict(predictors)
        if isinstance(coefs, dict):
            state["coefficients"] = dict(coefs)
    except Exception:
        pass
    return state


class DailyNowcastEngine:
    """
    Produces daily GDP nowcast updates by combining bridge and factor models.
    """

    def __init__(
        self,
        bridge_models: dict,
        factor_model: FactorModel,
        ensemble: EnsembleCombiner,
        aggregator: GDPAggregator,
        daily_config: dict,
        kalman_model=None,
        hf_adjuster=None,
    ):
        self.bridge_models = bridge_models
        self.factor_model = factor_model
        self.kalman_model = kalman_model
        self.ensemble = ensemble
        self.aggregator = aggregator
        self.daily_config = daily_config
        self.hf_adjuster = hf_adjuster

    @staticmethod
    def _current_quarter_label(today: pd.Timestamp) -> str:
        quarter = (today.month - 1) // 3 + 1
        return f"{today.year}-Q{quarter}"

    def compute_nowcast(
        self,
        quarterly_df: pd.DataFrame,
        monthly_df: pd.DataFrame,
        daily_hf: pd.DataFrame,
        today: pd.Timestamp,
        n_boot: int = 2000,
        confidence: float = 0.90,
        seed: int = 42,
        target_quarter: Optional[pd.Timestamp] = None,
    ) -> NowcastResult:
        """
        Run the full daily nowcast pipeline.

        Args:
            quarterly_df: Historical quarterly GDP + component growth rates
            monthly_df: Monthly macro indicators
            daily_hf: Daily/weekly high-frequency data
            today: Current date
            seed: RNG seed for the residual bootstrap (default 42, the
                standalone value — same seed => bit-identical samples)
        """
        # Replays may still forecast Q after the calendar has rolled to Q+1.
        forecast_period = pd.Timestamp(target_quarter) if target_quarter is not None else today
        target_q = self._current_quarter_label(forecast_period)
        rng = np.random.default_rng(seed)

        # --- Bridge model forecasts ---
        component_fcs = {}
        component_daily = {}
        component_samples = {}
        release_fallbacks = {}
        input_alignment = {}
        bridge_state = {}

        for key, model in self.bridge_models.items():
            # Get latest quarterly-frequency data for this component
            fc = model.forecast_one(quarterly_df, forecast_period)
            component_fcs[key] = fc
            input_alignment[key] = getattr(model, "last_feature_audit", [])
            release_fallbacks[key] = bool(getattr(model, "last_release_fallback", False))
            component_daily[key] = False
            bridge_state[key] = _bridge_state_of(model)
            component_samples[key] = model.bootstrap_samples(fc, n_boot=n_boot, rng=rng)

        # --- High-frequency adjustment (intra-quarter movement) ---
        # Nudge mapped components by the current quarter-to-date HF signal, then
        # shift their bootstrap draws by the same amount so intervals track.
        hf_adjustments = {}
        hf_diagnostics = {}
        if self.hf_adjuster is not None:
            self.hf_adjuster.last_diagnostics = {}
        degradations = []
        if self.hf_adjuster is not None and daily_hf is not None and not daily_hf.empty:
            try:
                from gdp.nowcast.hf_adjust import build_hf_quarterly
                hfq = build_hf_quarterly(daily_hf, self.daily_config)
                cq = pd.Timestamp(year=forecast_period.year,
                                  month=((forecast_period.month - 1) // 3) * 3 + 1, day=1)
                if not hfq.empty and cq in hfq.index:
                    hf_row = hfq.loc[cq]
                    # HF coefficients describe primary-model residuals, not the
                    # legacy backup used before current-quarter releases arrive.
                    adjustable = {key: value for key, value in component_fcs.items()
                                  if not release_fallbacks[key]}
                    adjusted, applied, hf_adjustments = self.hf_adjuster.adjust(adjustable, hf_row)
                    component_fcs.update(adjusted)
                    hf_diagnostics = dict(getattr(self.hf_adjuster, "last_diagnostics", {}))
                    for key, adj in hf_adjustments.items():
                        component_daily[key] = True
                        if key in component_samples:
                            component_samples[key] = component_samples[key] + adj
            except Exception as exc:
                hf_adjustments = {}
                hf_diagnostics = {}
                self.hf_adjuster.last_diagnostics = {}
                degradations.append(f"GDP HF adjustment failed: {exc}")

        for key, state in bridge_state.items():
            on_fallback = release_fallbacks.get(key, False)
            state["hf_adjustment"] = 0.0 if on_fallback else float(hf_adjustments.get(key, 0.0))
            state["forecast"] = component_fcs[key]

        bridge_headline = self.aggregator.headline(component_fcs)

        # --- Factor model forecast ---
        # Use latest available monthly indicators, bridged to quarterly
        from gdp.data.transforms import bridge_monthly_to_quarterly
        quarterly_indicators = monthly_df.resample("QS").mean()
        quarter = forecast_period.to_period("Q")
        trained_columns = getattr(self.factor_model, "_indicator_cols", list(quarterly_indicators.columns))
        factor_panel = quarterly_indicators.reindex(columns=trained_columns).replace([np.inf, -np.inf], np.nan)
        eligible = factor_panel.notna().any(axis=1) & (factor_panel.index <= quarter.start_time)
        factor_row = factor_panel.loc[eligible].tail(1)
        present_columns = sum(column in quarterly_indicators for column in trained_columns)
        factor_age = (quarter.ordinal - factor_row.index[0].to_period("Q").ordinal) if len(factor_row) else None
        input_alignment["factor"] = {"expected_quarter": str(quarter.start_time.date()),
            "used_quarter": str(factor_row.index[0].date()) if len(factor_row) else None,
            "status": "exact" if factor_age == 0 else "carried" if factor_age == 1 else "missing",
            "observed_indicators": int(factor_row.notna().sum(axis=1).iloc[0]) if len(factor_row) else 0,
            "expected_indicators": len(trained_columns), "present_indicator_columns": present_columns}
        factor_usable = factor_age in (0, 1) and present_columns >= len(trained_columns)*0.5
        if not factor_usable:
            input_alignment["factor"]["status"] = "missing"
        factor_headline = self.factor_model.predict(factor_row) if factor_usable else np.nan

        # --- Kalman DFM forecast ---
        kalman_headline = np.nan
        kalman_panel = monthly_df.loc[monthly_df.index <= quarter.end_time]
        if self.kalman_model is not None:
            try:
                kalman_headline = self.kalman_model.predict(kalman_panel, target_quarter=quarter.start_time)
                input_alignment["kalman"] = getattr(self.kalman_model, "prediction_diagnostics", {})
                if not np.isfinite(kalman_headline):
                    degradations.append("GDP Kalman forecast unavailable for the requested quarter")
            except Exception:
                degradations.append("GDP Kalman prediction failed for the requested quarter")
                kalman_headline = np.nan

        # --- Ensemble and predictive distribution: identical membership/weights ---
        bridge_samples = self.aggregator.aggregate_samples(component_samples)
        missing_component_samples = [key for key, point in component_fcs.items()
                                     if np.isfinite(point) and not np.isfinite(
                                         np.asarray(component_samples.get(key, []), dtype=float)).any()]
        if missing_component_samples:
            # Aggregation can skip missing arrays; that would omit a component
            # present in the bridge point and understate its uncertainty.
            bridge_samples = np.full(n_boot, np.nan)
            input_alignment['bridge_missing_component_samples'] = missing_component_samples
        factor_samples = self.factor_model.bootstrap_samples(factor_headline, n_boot=n_boot, rng=rng)
        forecasts = {'bridge': bridge_headline, 'factor': factor_headline}
        samples = {'bridge': bridge_samples, 'factor': factor_samples}
        if hasattr(self.ensemble, 'kalman_weight'):
            forecasts['kalman'] = kalman_headline
            samples['kalman'] = np.full(n_boot, np.nan)
            if self.kalman_model is not None and np.isfinite(kalman_headline):
                try:
                    samples['kalman'] = self.kalman_model.get_samples(
                        n_samples=n_boot, rng=rng, monthly_panel=kalman_panel,
                        target_quarter=quarter.start_time)
                except Exception:
                    degradations.append('GDP Kalman predictive samples unavailable')
        ensemble_headline, headline_samples, ensemble_audit = self.ensemble.combine_distribution(forecasts, samples)
        if ensemble_audit['distribution_status'] != 'available':
            degradations.append('GDP bootstrap uncertainty unavailable: ' + ensemble_audit['distribution_status'])
        alpha = (1 - confidence) / 2
        if len(headline_samples) and np.isfinite(headline_samples).all():
            ci_lower = float(np.percentile(headline_samples, alpha * 100))
            ci_upper = float(np.percentile(headline_samples, (1 - alpha) * 100))
        else:
            ci_lower, ci_upper = np.nan, np.nan

        # --- Freshness ---
        from gdp.data.daily_fetcher import get_data_freshness
        freshness = {}
        if not daily_hf.empty:
            raw_fresh = get_data_freshness(daily_hf)
            freshness = {k: str(v)[:10] for k, v in raw_fresh.items()}

        return NowcastResult(
            date=today.strftime("%Y-%m-%d"),
            target_quarter=target_q,
            bridge_headline=bridge_headline,
            factor_headline=factor_headline,
            kalman_headline=kalman_headline,
            ensemble_headline=ensemble_headline,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            component_forecasts=component_fcs,
            component_is_daily_updated=component_daily,
            headline_samples=headline_samples,
            ensemble_audit=ensemble_audit,
            bridge_state=bridge_state,
            freshness=freshness,
            hf_adjustments=hf_adjustments,
            hf_diagnostics=hf_diagnostics,
            degradations=degradations,
            release_fallbacks=release_fallbacks,
            input_alignment=input_alignment,
        )
