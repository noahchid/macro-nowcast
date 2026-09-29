"""
aggregator.py — Weighted CPI Aggregation
==========================================
Aggregates item-level forecasts into headline, core, and group subtotals.
Weights are normalized at runtime so they don't need to sum exactly to 1.0.
"""

import numpy as np
import pandas as pd

from inflation.models.item_model import ItemConfig


CORE_DEFINITION = "cpi_ex_food_energy_v2"


class Aggregator:
    """Weighted aggregation of CPI item forecasts."""

    CORE_EXCLUDED_GROUPS = frozenset({"food", "energy"})

    def __init__(self, item_configs: dict[str, ItemConfig], groups: dict[str, list[str]]):
        self.configs = item_configs
        self.groups = groups

        # Total weight for normalization
        self._total_weight = sum(c.weight for c in item_configs.values())
        # Core weight (everything except food and energy)
        self._core_weight = sum(
            c.weight for c in item_configs.values()
            if c.group not in self.CORE_EXCLUDED_GROUPS
        )

    def headline(self, item_forecasts: dict[str, float]) -> float:
        """
        Compute headline CPI forecast:  Σ(w_i × fc_i) / Σ(w_i)
        Gracefully handles missing items by re-normalizing.
        """
        return self._weighted_sum(item_forecasts, include_energy=True)

    def core(self, item_forecasts: dict[str, float]) -> float:
        """
        Compute core CPI forecast (exclude food and energy).
        """
        return self._weighted_sum(item_forecasts, include_energy=False)

    def _weighted_sum(self, forecasts: dict[str, float],
                      include_energy: bool = True) -> float:
        total = 0.0
        weight_sum = 0.0

        for key, fc in forecasts.items():
            if np.isnan(fc):
                continue
            cfg = self.configs.get(key)
            if cfg is None:
                continue
            if not include_energy and cfg.group in self.CORE_EXCLUDED_GROUPS:
                continue
            total += cfg.weight * fc
            weight_sum += cfg.weight

        if weight_sum == 0:
            return np.nan
        return total / weight_sum

    def group_subtotals(self, item_forecasts: dict[str, float]) -> dict[str, float]:
        """Compute weighted forecast for each group."""
        result = {}
        for group_name, item_keys in self.groups.items():
            total = 0.0
            weight_sum = 0.0
            for key in item_keys:
                fc = item_forecasts.get(key, np.nan)
                cfg = self.configs.get(key)
                if np.isnan(fc) or cfg is None:
                    continue
                total += cfg.weight * fc
                weight_sum += cfg.weight
            result[group_name] = total / weight_sum if weight_sum > 0 else np.nan
        return result

    def aggregate_samples(self, item_samples: dict[str, np.ndarray],
                          include_energy: bool = True) -> np.ndarray:
        """
        Aggregate item-level bootstrap samples into headline/core distribution.
        Each item_samples[key] is an array of n_boot draws.
        Draw i of every item is combined; items are drawn independently (item 40).
        Returns array of n_boot aggregate forecast draws.
        """
        n_boot = None
        weighted_sum = None
        weight_sum = 0.0

        for key, samples in item_samples.items():
            cfg = self.configs.get(key)
            if cfg is None:
                continue
            if not include_energy and cfg.group in self.CORE_EXCLUDED_GROUPS:
                continue
            samples = np.asarray(samples, dtype=float)
            if not np.isfinite(samples).all():
                continue  # same item set as the point: missing items are renormalized away (#41)
            if n_boot is None:
                n_boot = len(samples)
                weighted_sum = np.zeros(n_boot)
            weighted_sum += cfg.weight * samples
            weight_sum += cfg.weight

        if weight_sum == 0 or weighted_sum is None:
            return np.array([np.nan])
        return weighted_sum / weight_sum

    def coverage(self, item_forecasts: dict[str, float]) -> dict:
        """Share of configured basket weight with a finite forecast, per target."""
        out = {}
        for target, include_energy in (("headline", True), ("core", False)):
            keys = [k for k, cfg in self.configs.items()
                    if include_energy or cfg.group not in self.CORE_EXCLUDED_GROUPS]
            total = sum(self.configs[k].weight for k in keys)
            missing = [k for k in keys if not np.isfinite(item_forecasts.get(k, np.nan))]
            present = total - sum(self.configs[k].weight for k in missing)
            out[target] = {"weight_share": float(present / total) if total else float("nan"),
                           "missing": missing}
        return out

    def headline_interval(self, item_samples: dict[str, np.ndarray],
                          confidence: float = 0.90) -> dict:
        """Compute headline prediction interval from item-level bootstrap samples."""
        draws = self.aggregate_samples(item_samples, include_energy=True)
        alpha = (1 - confidence) / 2
        return {
            "point": float(np.mean(draws)),
            "lower": float(np.percentile(draws, alpha * 100)),
            "upper": float(np.percentile(draws, (1 - alpha) * 100)),
            "std": float(np.std(draws)),
        }

    def core_interval(self, item_samples: dict[str, np.ndarray],
                      confidence: float = 0.90) -> dict:
        """Compute core prediction interval from item-level bootstrap samples."""
        draws = self.aggregate_samples(item_samples, include_energy=False)
        alpha = (1 - confidence) / 2
        return {
            "point": float(np.mean(draws)),
            "lower": float(np.percentile(draws, alpha * 100)),
            "upper": float(np.percentile(draws, (1 - alpha) * 100)),
            "std": float(np.std(draws)),
        }

    def item_contributions(self, item_forecasts: dict[str, float]) -> dict[str, float]:
        """
        Compute each item's contribution to headline (in pp).
        contribution_i = w_i * fc_i / Σ(w_j)
        """
        # Compute effective weight sum (only items with valid forecasts)
        weight_sum = sum(
            self.configs[k].weight
            for k, v in item_forecasts.items()
            if not np.isnan(v) and k in self.configs
        )
        if weight_sum == 0:
            return {}

        return {
            key: self.configs[key].weight * fc / weight_sum
            for key, fc in item_forecasts.items()
            if not np.isnan(fc) and key in self.configs
        }
