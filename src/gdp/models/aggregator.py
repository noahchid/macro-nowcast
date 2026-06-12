"""
aggregator.py — Weighted GDP Component Aggregation
====================================================
Aggregates component-level forecasts into headline GDP growth.

Two kinds of components:
- Growth-rate components (PCE, fixed investment, government): enter the
  headline as weight * growth, where weight is the approximate expenditure
  share of GDP.
- Contribution components (inventories, net exports — config.is_contribution):
  forecast directly in pp contribution to GDP growth (BEA T10102), so they
  enter the headline additively with no weight.

headline ≈ sum(weight_i * growth_i) + sum(contribution_j)
which mirrors the BEA accounting identity for real GDP growth.
"""

import numpy as np
import pandas as pd

from gdp.models.bridge_model import ComponentConfig


class GDPAggregator:
    """Weighted aggregation of GDP component forecasts."""

    def __init__(self, configs: dict[str, ComponentConfig], groups: dict[str, list[str]]):
        self.configs = configs
        self.groups = groups
        # Total weight of growth-rate components (~1.0; excludes
        # contribution-unit components, which carry no share weight).
        self._total_weight = sum(
            c.weight for c in configs.values() if not c.is_contribution
        )

    def _growth_scale(self, available_keys) -> float:
        """
        Rescale factor for missing growth-rate components: scale the available
        weighted sum up to the full growth-component weight so the headline
        is not biased low when a component is missing.
        """
        avail = sum(
            self.configs[k].weight for k in available_keys
            if k in self.configs and not self.configs[k].is_contribution
        )
        if avail == 0:
            return np.nan
        return self._total_weight / avail

    def headline(self, component_forecasts: dict[str, float]) -> float:
        """
        Compute headline GDP forecast: weight * growth for growth-rate
        components (rescaled if some are missing) plus pp contributions
        for contribution-unit components.
        """
        valid = {k: v for k, v in component_forecasts.items()
                 if not np.isnan(v) and k in self.configs}
        scale = self._growth_scale(valid.keys())
        if np.isnan(scale):
            # Only contribution components available — not a meaningful headline
            return np.nan

        total = 0.0
        for key, fc in valid.items():
            cfg = self.configs[key]
            if cfg.is_contribution:
                total += fc
            else:
                total += cfg.weight * fc * scale
        return total

    def group_subtotals(self, component_forecasts: dict[str, float]) -> dict[str, float]:
        """
        Compute a subtotal per group: weighted-average growth for growth-rate
        groups, summed pp contribution for contribution-unit groups.
        """
        result = {}
        for group_name, comp_keys in self.groups.items():
            total = 0.0
            weight_sum = 0.0
            contrib_total = 0.0
            has_contrib = False
            has_growth = False
            for key in comp_keys:
                fc = component_forecasts.get(key, np.nan)
                cfg = self.configs.get(key)
                if np.isnan(fc) or cfg is None:
                    continue
                if cfg.is_contribution:
                    contrib_total += fc
                    has_contrib = True
                else:
                    total += cfg.weight * fc
                    weight_sum += cfg.weight
                    has_growth = True
            if has_growth and weight_sum != 0:
                result[group_name] = total / weight_sum
            elif has_contrib:
                result[group_name] = contrib_total
            else:
                result[group_name] = np.nan
        return result

    def item_contributions(self, component_forecasts: dict[str, float]) -> dict[str, float]:
        """Each component's contribution to headline (in pp); sums to headline."""
        valid = {k: v for k, v in component_forecasts.items()
                 if not np.isnan(v) and k in self.configs}
        scale = self._growth_scale(valid.keys())
        if np.isnan(scale):
            return {}
        result = {}
        for key, fc in valid.items():
            cfg = self.configs[key]
            if cfg.is_contribution:
                result[key] = fc
            else:
                result[key] = cfg.weight * fc * scale
        return result

    def aggregate_samples(self, component_samples: dict[str, np.ndarray]) -> np.ndarray:
        """Aggregate component-level bootstrap samples into headline distribution."""
        valid = {k: v for k, v in component_samples.items() if k in self.configs}
        scale = self._growth_scale(valid.keys())
        if np.isnan(scale) or not valid:
            return np.array([np.nan])

        n_boot = len(next(iter(valid.values())))
        weighted_sum = np.zeros(n_boot)
        for key, samples in valid.items():
            cfg = self.configs[key]
            if cfg.is_contribution:
                weighted_sum += samples
            else:
                weighted_sum += cfg.weight * samples * scale
        return weighted_sum

    def headline_interval(
        self, component_samples: dict[str, np.ndarray], confidence: float = 0.90,
    ) -> dict:
        draws = self.aggregate_samples(component_samples)
        alpha = (1 - confidence) / 2
        return {
            "point": float(np.mean(draws)),
            "lower": float(np.percentile(draws, alpha * 100)),
            "upper": float(np.percentile(draws, (1 - alpha) * 100)),
            "std": float(np.std(draws)),
        }
