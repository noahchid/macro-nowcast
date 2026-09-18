"""
daily_nowcast_engine.py — Intra-Month CPI Nowcast Using Daily Data
===================================================================
Recomputes item-level forecasts for CPI items that have daily predictors
(energy, airfares, transport services). All other items carry forward
from the monthly forecast.

Does NOT refit models — uses fitted models from the last monthly run.
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import yaml

from inflation.models.item_model import ItemModel
from inflation.models.aggregator import Aggregator
from inflation.data.daily_fetcher import compute_yoy_from_daily, get_data_freshness


@dataclass
class NowcastResult:
    """Output of a single daily nowcast run."""
    date: pd.Timestamp
    target_month: pd.Timestamp       # The CPI month being nowcast
    item_nowcasts: dict               # {item_key: yoy_forecast}
    headline: float
    core: float
    group_subtotals: dict             # {group_name: weighted_avg}
    data_freshness: dict              # {series_name: last_obs_date}
    item_is_daily_updated: dict       # {item_key: True if updated with daily data}
    # Prediction intervals (populated when compute_intervals=True)
    headline_lower: float = None
    headline_upper: float = None
    core_lower: float = None
    core_upper: float = None
    confidence: float = 0.90
    item_intervals: dict = field(default_factory=dict)  # {item_key: {"lower", "upper"}}
    # Raw bootstrap samples (for probability computation, not saved to CSV)
    headline_samples: np.ndarray = field(default=None, repr=False)
    core_samples: np.ndarray = field(default=None, repr=False)
    # Threshold probabilities (populated by daily_update.py)
    threshold_probs: dict = field(default_factory=dict)  # {"prob_gt_2.00": 0.85, ...}
    # True when CI / probabilities come from the OOS-error calibrator
    # (split conformal + t-blend) rather than the in-sample bootstrap.
    core_calibrated: bool = False
    calibrated: bool = False
    horizon: int = 1  # nowcast horizon vs last published CPI month


class DailyNowcastEngine:
    """
    Generates an updated CPI nowcast by combining:
    - Daily data for items with high-frequency predictors
    - Monthly forecast for items with only monthly predictors
    """

    def __init__(self, models: dict[str, ItemModel], aggregator: Aggregator,
                 cpi_config: dict, daily_config: dict,
                 stale_predictors: set[str] | None = None):
        self.models = models
        self.aggregator = aggregator
        self.cpi_config = cpi_config
        self.daily_config = daily_config
        # Predictor names (e.g. "manheim_yoy") flagged as stale by the
        # freshness guard. Stale predictors are treated as unavailable (NaN)
        # rather than silently substituted with their last (ancient) value,
        # so the normal fallback mechanics kick in.
        self.stale_predictors = stale_predictors or set()
        self._daily_predictor_map = self._build_predictor_map()

    def _build_predictor_map(self) -> dict[str, str]:
        """
        Build mapping from predictor name → daily series name.
        e.g., {"oil_wti_yoy": "oil_wti", "jet_fuel_yoy": "jet_fuel"}
        """
        mapping = {}
        pred_map = self.daily_config.get("predictor_item_map", {})
        for pred_name, spec in pred_map.items():
            daily_series = spec.get("daily_series", "")
            if daily_series:
                mapping[pred_name] = daily_series
        return mapping

    def _items_with_daily_data(self) -> set[str]:
        """Return set of item keys that have at least one daily predictor."""
        pred_map = self.daily_config.get("predictor_item_map", {})
        daily_items = set()
        for spec in pred_map.values():
            for item_key in spec.get("items", []):
                daily_items.add(item_key)
        return daily_items

    def compute_nowcast(
        self,
        macro_monthly: pd.DataFrame,
        daily_hf: pd.DataFrame,
        monthly_forecast: pd.DataFrame,
        today: pd.Timestamp = None,
        compute_intervals: bool = True,
        confidence: float = 0.90,
        n_boot: int = 2000,
    ) -> NowcastResult:
        """
        Main entry point. Produces an updated nowcast for the current CPI month.
        """
        if today is None:
            today = pd.Timestamp(date.today())

        # Target month: the current month's CPI (what will be released next)
        target_month = today.replace(day=1)

        daily_items = self._items_with_daily_data()
        freshness = get_data_freshness(daily_hf) if not daily_hf.empty else {}

        item_nowcasts = {}
        item_is_daily = {}

        for key, model in self.models.items():
            if key in daily_items and not daily_hf.empty and model.model is not None:
                # Recompute with daily data
                fc = self._nowcast_daily_item(
                    key, model, macro_monthly, daily_hf, target_month
                )
                if not np.isnan(fc):
                    item_nowcasts[key] = fc
                    item_is_daily[key] = True
                    continue

            # Carry forward monthly forecast
            fc = self._carry_forward(key, monthly_forecast, target_month)
            item_nowcasts[key] = fc
            item_is_daily[key] = False

        # Aggregate
        headline = self.aggregator.headline(item_nowcasts)
        core = self.aggregator.core(item_nowcasts)
        groups = self.aggregator.group_subtotals(item_nowcasts)

        # Prediction intervals via correlated bootstrap
        headline_lower = None
        headline_upper = None
        core_lower = None
        core_upper = None
        item_intervals = {}

        headline_samples = None
        core_samples = None

        if compute_intervals:
            rng = np.random.default_rng(42)
            item_samples = {}
            for key, model in self.models.items():
                pt = item_nowcasts.get(key, np.nan)
                item_samples[key] = model.bootstrap_samples(pt, n_boot=n_boot, rng=rng)
                # Item-level intervals
                pi = model.prediction_interval(pt, confidence=confidence, n_boot=n_boot)
                if not np.isnan(pi["lower"]):
                    item_intervals[key] = pi

            headline_int = self.aggregator.headline_interval(item_samples, confidence)
            core_int = self.aggregator.core_interval(item_samples, confidence)
            headline_lower = headline_int["lower"]
            headline_upper = headline_int["upper"]
            core_lower = core_int["lower"]
            core_upper = core_int["upper"]

            # Store raw draws for probability computation
            headline_samples = self.aggregator.aggregate_samples(item_samples, include_energy=True)
            core_samples = self.aggregator.aggregate_samples(item_samples, include_energy=False)

        return NowcastResult(
            date=today,
            target_month=target_month,
            item_nowcasts=item_nowcasts,
            headline=headline,
            core=core,
            group_subtotals=groups,
            data_freshness=freshness,
            item_is_daily_updated=item_is_daily,
            headline_lower=headline_lower,
            headline_upper=headline_upper,
            core_lower=core_lower,
            core_upper=core_upper,
            confidence=confidence,
            item_intervals=item_intervals,
            headline_samples=headline_samples,
            core_samples=core_samples,
        )

    def _nowcast_daily_item(
        self,
        item_key: str,
        model: ItemModel,
        macro_monthly: pd.DataFrame,
        daily_hf: pd.DataFrame,
        target_month: pd.Timestamp,
    ) -> float:
        """
        Recompute one item's forecast using daily data for its predictors.
        Builds a feature dict matching ItemModel.predict_value() interface.

        For the legacy (v1) energy model only — whose sole exogenous
        predictor is oil_wti_yoy — a blended gasoline/nat-gas/oil signal is
        substituted for oil_wti_yoy as a better proxy of the energy basket.
        The v2 energy model is trained on per-series predictors
        (gasoline_retail_yoy, nat_gas_yoy, oil_wti_yoy, electricity_price_yoy),
        so each coefficient must receive its own series, never a blend.
        """
        features = {}

        # The blend is only valid when oil_wti_yoy is the model's ONLY
        # exogenous predictor (v1 shape). Feeding a blend into a model whose
        # coefficients were trained on distinct per-series predictors would
        # mis-scale the forecast.
        exog_names = [
            p.get("name", "") for p in model.config.predictors
            if not p.get("name", "").startswith("_ar")
        ]
        use_energy_blend = (item_key == "energy" and exog_names == ["oil_wti_yoy"])

        for pred in model.config.predictors:
            name = pred.get("name", "")
            lag = pred.get("lag", 0)

            if name.startswith("_ar"):
                # AR term: use last known actual value
                ar_col = f"{model.config.key}_{name[1:]}"
                target = model.config.target_col
                if target in macro_monthly.columns:
                    vals = macro_monthly[target].dropna()
                    features[ar_col] = float(vals.iloc[-1]) if len(vals) > 0 else np.nan
                else:
                    features[ar_col] = np.nan
                continue

            lagged_col = f"{name}_lag{lag}"

            # For the v1 energy model only: try blended signal first
            if use_energy_blend and name == "oil_wti_yoy":
                blended = self._blended_energy_yoy(daily_hf, target_month, lag)
                if not np.isnan(blended):
                    features[lagged_col] = blended
                    continue

            daily_series = self._daily_predictor_map.get(name)

            if daily_series is not None and daily_series in daily_hf.columns:
                # Compute predictor value from daily data
                src_month = target_month - pd.DateOffset(months=lag)

                if name.endswith("_yoy"):
                    val = compute_yoy_from_daily(daily_hf, src_month, daily_series)
                else:
                    from inflation.data.daily_fetcher import compute_monthly_from_daily
                    val = compute_monthly_from_daily(daily_hf, src_month, daily_series)

                if not np.isnan(val):
                    features[lagged_col] = val
                else:
                    # Fall back to monthly
                    features[lagged_col] = self._monthly_predictor(
                        name, lag, target_month, macro_monthly
                    )
            else:
                # Monthly-only predictor
                features[lagged_col] = self._monthly_predictor(
                    name, lag, target_month, macro_monthly
                )

        # Handle fallback AR(1) model
        if model._using_fallback:
            ar_col = f"{model.config.key}_ar1"
            if ar_col not in features:
                target = model.config.target_col
                if target in macro_monthly.columns:
                    vals = macro_monthly[target].dropna()
                    features[ar_col] = float(vals.iloc[-1]) if len(vals) > 0 else np.nan

        # Build monthly fallback dict from latest non-NaN macro values
        # so predict_value can recover when a feature is NaN.
        monthly_fallback = {}
        for pred in model.config.predictors:
            name = pred.get("name", "")
            if name.startswith("_ar"):
                continue
            if name in self.stale_predictors:
                continue  # never substitute a stale predictor's ancient value
            if name in macro_monthly.columns:
                vals = macro_monthly[name].dropna()
                if len(vals) > 0:
                    monthly_fallback[name] = float(vals.iloc[-1])

        return model.predict_value(features, monthly_fallback=monthly_fallback)

    def _blended_energy_yoy(
        self,
        daily_hf: pd.DataFrame,
        target_month: pd.Timestamp,
        lag: int,
    ) -> float:
        """
        Compute blended energy YoY signal from gasoline, nat gas, and oil.

        The energy CPI basket is roughly:
          ~50% gasoline, ~15% natural gas, ~35% other (oil proxy)

        The model was trained on oil_wti_yoy, so we need to produce a
        value on the same scale. We blend the YoY signals from all
        available daily energy series, weighted by their CPI basket share.
        If gasoline or nat gas aren't available, falls back to oil-only.
        """
        enrichment = self.daily_config.get("energy_enrichment", {})
        if not enrichment:
            return np.nan

        src_month = target_month - pd.DateOffset(months=lag)

        weighted_sum = 0.0
        weight_sum = 0.0

        for series_key, spec in enrichment.items():
            daily_series = spec.get("daily_series", "")
            weight = spec.get("weight", 0)

            if daily_series not in daily_hf.columns or weight == 0:
                continue

            yoy = compute_yoy_from_daily(daily_hf, src_month, daily_series)
            if not np.isnan(yoy):
                weighted_sum += weight * yoy
                weight_sum += weight

        if weight_sum == 0:
            return np.nan

        return weighted_sum / weight_sum

    def _monthly_predictor(
        self, name: str, lag: int,
        target_month: pd.Timestamp,
        macro_monthly: pd.DataFrame,
    ) -> float:
        """Look up a predictor value from the monthly macro DataFrame.

        Stale predictors (per the freshness guard) return NaN instead of
        their last observed value, so the item falls back via the normal
        mechanics (monthly carry-forward / AR(1)) rather than silently
        consuming an ancient observation.
        """
        if name in self.stale_predictors:
            return np.nan
        src_date = target_month - pd.DateOffset(months=lag)
        if name in macro_monthly.columns and src_date in macro_monthly.index:
            val = macro_monthly.loc[src_date, name]
            if not pd.isna(val):
                return float(val)
        # Fall back to last available
        if name in macro_monthly.columns:
            vals = macro_monthly[name].dropna()
            if len(vals) > 0:
                return float(vals.iloc[-1])
        return np.nan

    def _carry_forward(
        self, item_key: str,
        monthly_forecast: pd.DataFrame,
        target_month: pd.Timestamp,
    ) -> float:
        """Carry forward the monthly forecast for this item."""
        fc_col = f"{item_key}_fc"
        if fc_col in monthly_forecast.columns:
            if target_month in monthly_forecast.index:
                val = monthly_forecast.loc[target_month, fc_col]
                if not pd.isna(val):
                    return float(val)
            # Use nearest available forecast
            if len(monthly_forecast) > 0:
                return float(monthly_forecast[fc_col].iloc[0])
        return np.nan
