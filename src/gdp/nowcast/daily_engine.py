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

        for key, model in self.bridge_models.items():
            # Get latest quarterly-frequency data for this component
            fc = model.forecast_one(quarterly_df, forecast_period)
            component_fcs[key] = fc
            release_fallbacks[key] = bool(getattr(model, "last_release_fallback", False))
            component_daily[key] = False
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

        bridge_headline = self.aggregator.headline(component_fcs)

        # --- Factor model forecast ---
        # Use latest available monthly indicators, bridged to quarterly
        from gdp.data.transforms import bridge_monthly_to_quarterly
        quarterly_indicators = monthly_df.resample("QS").mean()
        # Use the last row (current partial quarter) for prediction
        if len(quarterly_indicators) > 0:
            factor_headline = self.factor_model.predict(quarterly_indicators.iloc[-1:])
        else:
            factor_headline = np.nan

        # --- Kalman DFM forecast ---
        kalman_headline = np.nan
        if self.kalman_model is not None:
            try:
                kalman_headline = self.kalman_model.predict(monthly_df)
            except Exception:
                kalman_headline = np.nan

        # --- Ensemble ---
        has_kalman = self.kalman_model is not None and not np.isnan(kalman_headline)
        if has_kalman and hasattr(self.ensemble, "kalman_weight"):
            ensemble_headline = self.ensemble.combine_three(
                bridge_headline, factor_headline, kalman_headline,
            )
        else:
            ensemble_headline = self.ensemble.combine(bridge_headline, factor_headline)

        # --- Bootstrap / parametric intervals ---
        bridge_samples = self.aggregator.aggregate_samples(component_samples)
        factor_samples = self.factor_model.bootstrap_samples(factor_headline, n_boot=n_boot, rng=rng)

        if has_kalman and hasattr(self.ensemble, "kalman_weight"):
            kalman_samples = self.kalman_model.get_samples(n_samples=n_boot, rng=rng)
            headline_samples = self.ensemble.combine_three_samples(
                bridge_samples, factor_samples, kalman_samples,
            )
        else:
            headline_samples = self.ensemble.combine_samples(bridge_samples, factor_samples)

        alpha = (1 - confidence) / 2
        ci_lower = float(np.percentile(headline_samples, alpha * 100))
        ci_upper = float(np.percentile(headline_samples, (1 - alpha) * 100))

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
            freshness=freshness,
            hf_adjustments=hf_adjustments,
            hf_diagnostics=hf_diagnostics,
            degradations=degradations,
            release_fallbacks=release_fallbacks,
        )
