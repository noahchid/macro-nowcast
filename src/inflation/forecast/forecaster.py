"""
forecaster.py — Config-Driven Multi-Horizon Recursive Forecaster
=================================================================
Replaces the old generate_forecasts() with a generic engine that
works with any number of ItemModel instances.
"""

import numpy as np
import pandas as pd

from inflation.models.item_model import ItemModel
from inflation.models.aggregator import Aggregator


class Forecaster:
    """
    Generates multi-horizon forecasts for all CPI items and aggregates
    into headline and core.
    """

    def __init__(self, models: dict[str, ItemModel], aggregator: Aggregator):
        self.models = models
        self.aggregator = aggregator

    def forecast(self, macro: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
        """
        Generate horizon-month forward forecasts for all items.

        Returns DataFrame with columns:
          - {item_key}_fc for each item
          - headline_fc, core_fc
          - group subtotals: shelter_fc, supercore_services_fc, etc.
        """
        # Find last date with actual data across all items
        last_dates = []
        for key, model in self.models.items():
            target = model.config.target_col
            if target in macro.columns:
                vals = macro[target].dropna()
                if len(vals) > 0:
                    last_dates.append(vals.index[-1])

        if not last_dates:
            return pd.DataFrame()

        fc_start = max(last_dates) + pd.DateOffset(months=1)
        fc_idx = pd.date_range(fc_start, periods=horizon, freq="MS")

        # Track history for AR models (list per item, newest-first)
        # Need enough history for the max AR lag (typically 3)
        MAX_AR_HISTORY = 12
        prev_history: dict[str, list[float]] = {}
        for key, model in self.models.items():
            target = model.config.target_col
            if target in macro.columns:
                vals = macro[target].dropna()
                if len(vals) > 0:
                    # Store last N values, newest first
                    hist = vals.iloc[-MAX_AR_HISTORY:].values[::-1].tolist()
                    prev_history[key] = hist

        rows = []
        for fd in fc_idx:
            row = {"date": fd}
            item_fcs = {}

            for key, model in self.models.items():
                if model.model is None:
                    # No fitted model — carry forward last value
                    hist = prev_history.get(key, [])
                    fc_val = hist[0] if hist else np.nan
                else:
                    fc_val = model.forecast_one(
                        macro, fd,
                        prev_values=prev_history.get(key),
                    )

                item_fcs[key] = fc_val
                row[f"{key}_fc"] = fc_val
                # Prepend new forecast to history
                hist = prev_history.get(key, [])
                prev_history[key] = [fc_val] + hist[:MAX_AR_HISTORY - 1]

            # Aggregate
            row["headline_fc"] = self.aggregator.headline(item_fcs)
            row["core_fc"] = self.aggregator.core(item_fcs)

            # Group subtotals
            group_subs = self.aggregator.group_subtotals(item_fcs)
            for gname, gval in group_subs.items():
                row[f"{gname}_group_fc"] = gval

            rows.append(row)

        return pd.DataFrame(rows).set_index("date")

    def forecast_with_intervals(self, macro: pd.DataFrame, horizon: int = 12,
                                confidence: float = 0.90,
                                n_boot: int = 2000) -> pd.DataFrame:
        """
        Generate forecasts with bootstrap prediction intervals.

        For each horizon month, runs the point forecast then bootstraps
        item-level residuals (correlated across items) to produce
        headline/core intervals.

        Returns same DataFrame as forecast() plus columns:
          - headline_fc_lower, headline_fc_upper
          - core_fc_lower, core_fc_upper
          - {item_key}_fc_lower, {item_key}_fc_upper
        """
        # Get point forecasts first
        fc = self.forecast(macro, horizon=horizon)
        if fc.empty:
            return fc

        alpha = (1 - confidence) / 2
        rng = np.random.default_rng(42)

        for fd in fc.index:
            # Get item-level point forecasts for this date
            item_fcs = {
                key: fc.loc[fd, f"{key}_fc"]
                for key in self.models
                if f"{key}_fc" in fc.columns
            }

            # Generate correlated bootstrap samples across items
            # Use shared random indices so items that co-move stay correlated
            item_samples = {}
            for key, model in self.models.items():
                pt = item_fcs.get(key, np.nan)
                item_samples[key] = model.bootstrap_samples(pt, n_boot=n_boot, rng=rng)

                # Item-level intervals
                if not np.isnan(pt) and len(model.residuals) >= 10:
                    fc.loc[fd, f"{key}_fc_lower"] = float(np.percentile(item_samples[key], alpha * 100))
                    fc.loc[fd, f"{key}_fc_upper"] = float(np.percentile(item_samples[key], (1 - alpha) * 100))

            # Aggregate intervals
            headline_int = self.aggregator.headline_interval(item_samples, confidence)
            core_int = self.aggregator.core_interval(item_samples, confidence)

            fc.loc[fd, "headline_fc_lower"] = headline_int["lower"]
            fc.loc[fd, "headline_fc_upper"] = headline_int["upper"]
            fc.loc[fd, "core_fc_lower"] = core_int["lower"]
            fc.loc[fd, "core_fc_upper"] = core_int["upper"]

        fc["confidence"] = confidence
        return fc
