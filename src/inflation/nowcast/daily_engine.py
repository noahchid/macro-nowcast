"""
daily_nowcast_engine.py — Intra-Month CPI Nowcast Using Daily Data
===================================================================
Recomputes item-level forecasts for CPI items that have daily predictors
(energy, airfares, transport services). All other items carry forward
from the monthly forecast.

Does NOT refit models — uses fitted models from the last monthly run.
"""

from dataclasses import dataclass, field

import zlib
import numpy as np
import pandas as pd
import yaml

from inflation.models.item_model import ItemModel
from inflation.data.calendar import (CALENDAR_POLICY, month_start, monthly_frame, lookup,
                                     available_cpi, next_release_month, eastern)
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
    asof: pd.Timestamp = None
    feature_provenance: dict = field(default_factory=dict)
    forecast_path: dict = field(default_factory=dict)
    next_unpublished_month: pd.Timestamp = None
    last_observed_cpi_month: pd.Timestamp = None
    target_mode: str = 'current_month'
    calendar_policy: str = CALENDAR_POLICY
    horizon: int = 1  # nowcast horizon vs last published CPI month
    basket_coverage: dict = field(default_factory=dict)  # {"headline"/"core": {weight_share, missing}}
    item_fallbacks: dict = field(default_factory=dict)   # {item: reason} for the target month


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
        target_mode: str = 'current_month',
    ) -> NowcastResult:
        """
        Main entry point. Produces an updated nowcast for the current CPI month.
        """
        if today is None:
            today = pd.Timestamp.now(tz='America/New_York')

        asof = eastern(today)
        today = asof.tz_localize(None)
        upcoming = next_release_month(asof)
        if target_mode not in {'current_month', 'next_release'}:
            raise ValueError('Unknown CPI target mode')
        if target_mode == 'next_release' and upcoming is None:
            raise ValueError('No verified upcoming CPI release in calendar')
        target_month = month_start(today) if target_mode == 'current_month' else upcoming
        columns = [m.target_col for m in self.models.values()] + ['cpi_yoy','core_cpi_yoy']
        macro_monthly = available_cpi(macro_monthly, columns, asof)
        daily_hf = daily_hf.loc[daily_hf.index <= today].copy() if not daily_hf.empty else daily_hf.copy()
        monthly_forecast = monthly_frame(monthly_forecast)
        actual_cpi = macro_monthly.get('cpi_yoy', pd.Series(dtype=float)).dropna()
        last_cpi = actual_cpi.index[-1] if not actual_cpi.empty else None
        horizon = ((target_month.year-last_cpi.year)*12+target_month.month-last_cpi.month) if last_cpi is not None else 0
        daily_items = self._items_with_daily_data()
        freshness = get_data_freshness(daily_hf) if not daily_hf.empty else {}
        item_nowcasts, item_is_daily, provenance, path_items = {}, {}, {}, {}
        item_fallbacks = {}
        for key, model in self.models.items():
            actual = macro_monthly.get(model.target_col, pd.Series(dtype=float)).dropna()
            history = {}
            provenance[key] = {}
            start = actual.index[-1]+pd.offsets.MonthBegin(1) if not actual.empty else target_month
            last_daily = False
            for month in pd.date_range(start, target_month, freq='MS'):
                is_daily = False
                if key in daily_items and not daily_hf.empty and model.model is not None:
                    value = self._nowcast_daily_item(key, model, macro_monthly, daily_hf, month, history)
                    detail = model.last_feature_provenance.copy()
                    is_daily = any(d.get('status') == 'daily' for d in detail.values()) and pd.notna(value)
                else:
                    value, detail = np.nan, {}
                if pd.isna(value):
                    value = self._carry_forward(key, monthly_forecast, month)
                    if pd.notna(value):
                        detail = {'monthly_forecast': {'required_month':month.strftime('%Y-%m'),
                                  'source_month':month.strftime('%Y-%m'), 'status':'saved_forecast'}}
                    elif model.model is not None:
                        safe_macro = macro_monthly.drop(columns=list(self.stale_predictors), errors='ignore')
                        value = model.forecast_one(safe_macro, month, history=history)
                        detail = model.last_feature_provenance.copy()
                        if pd.isna(value):
                            # Inputs missing or too stale (#41): keep the item at its own last
                            # rate rather than renormalizing it out of the basket.
                            value, source = lookup(macro_monthly, model.target_col, month-pd.offsets.MonthBegin(1), history)
                            detail = {'persistence': source, 'reason': 'model_inputs_missing', 'model_features': detail}
                    else:
                        value, source = lookup(macro_monthly, model.target_col, month-pd.offsets.MonthBegin(1), history)
                        detail = {'persistence': source}
                if month == target_month and detail.get('reason'):
                    item_fallbacks[key] = detail['reason']
                history[month] = value
                provenance[key][month.strftime('%Y-%m')] = detail
                path_items.setdefault(month.strftime('%Y-%m'), {})[key] = value
                last_daily = is_daily
            item_nowcasts[key] = history.get(target_month, np.nan)
            item_is_daily[key] = last_daily
        forecast_path = {}
        for month, items in path_items.items():
            # Fill items observed in this month; do not invent an older forecast.
            for key, model in self.models.items():
                if key not in items:
                    items[key], _ = lookup(macro_monthly, model.target_col, month)
            forecast_path[month] = {'headline':self.aggregator.headline(items),
                                    'core':self.aggregator.core(items), 'items':items}

        # Aggregate
        headline = self.aggregator.headline(item_nowcasts)
        core = self.aggregator.core(item_nowcasts)
        groups = self.aggregator.group_subtotals(item_nowcasts)
        coverage = self.aggregator.coverage(item_nowcasts)

        # Prediction intervals via independent item residual bootstrap (item 40)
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
                # Per-item seed keeps item bands reproducible and off the aggregate stream.
                item_rng = np.random.default_rng([42, zlib.crc32(key.encode())])
                pi = model.prediction_interval(pt, confidence=confidence, n_boot=n_boot, rng=item_rng)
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
            date=today.normalize(),
            asof=asof,
            feature_provenance=provenance,
            forecast_path=forecast_path,
            next_unpublished_month=upcoming,
            last_observed_cpi_month=last_cpi,
            target_mode=target_mode,
            horizon=horizon,
            basket_coverage=coverage,
            item_fallbacks=item_fallbacks,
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
        history: dict = None,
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
        features = model.forecast_features(macro_monthly, target_month, history)
        provenance = model.last_feature_provenance
        specs = [] if model._using_fallback else model.config.predictors
        exog = [p.get('name','') for p in specs if not p.get('name','').startswith('_ar')]
        use_blend = item_key == 'energy' and exog == ['oil_wti_yoy']
        for pred in specs:
            name, lag = pred.get('name',''), pred.get('lag',0)
            if name.startswith('_ar'):
                continue
            col = f'{name}_lag{lag}'
            source_month = month_start(target_month)-pd.DateOffset(months=lag)
            series = self._daily_predictor_map.get(name)
            value = np.nan
            if use_blend:
                value = self._blended_energy_yoy(daily_hf, target_month, lag)
            if pd.isna(value) and series in daily_hf:
                from inflation.data.daily_fetcher import compute_monthly_from_daily
                func = compute_yoy_from_daily if name.endswith('_yoy') else compute_monthly_from_daily
                value = func(daily_hf, source_month, series)
            if pd.notna(value):
                features[col] = value
                used = daily_hf.loc[(daily_hf.index >= source_month) &
                                    (daily_hf.index < source_month+pd.offsets.MonthBegin(1))]
                last = used[series].last_valid_index() if series in used else None
                provenance[col] = {'required_month':source_month.strftime('%Y-%m'),
                                   'source_month':source_month.strftime('%Y-%m'), 'status':'daily',
                                   'series':'energy_blend' if use_blend else series,
                                   'last_observation':str(last) if last is not None else None}
                if series and series+'_source_date' in used:
                    from inflation.data.daily_fetcher import source_observation_date
                    reference = source_observation_date(used, series)
                    provenance[col]['reference_date'] = str(reference) if reference is not None else None
                    provenance[col]['aggregation_month'] = source_month.strftime('%Y-%m')
                    provenance[col]['source_month'] = reference.strftime('%Y-%m') if reference is not None else None
            elif name in self.stale_predictors:
                features[col] = np.nan
                provenance[col]['status'] = 'stale'
        # No generic latest-value substitution: it can replace a lagged feature
        # with an observation from a later month than the feature requires.
        return model.predict_value(features)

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
        value, _ = lookup(monthly_frame(macro_monthly), name,
                          month_start(target_month)-pd.DateOffset(months=lag), carry=True)
        return value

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

        return np.nan
