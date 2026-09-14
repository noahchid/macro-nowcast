"""
ensemble.py — Inverse-MSE Ensemble Combiner
=============================================
Combines bridge equation and factor model forecasts using
inverse-MSE weighting from walk-forward backtests.
"""

import numpy as np


class EnsembleCombiner:
    """
    Combines two GDP forecasts via inverse-MSE weights:
        w_bridge = (1/MSE_bridge) / (1/MSE_bridge + 1/MSE_factor)
    """

    def __init__(self, min_factor_weight: float = 0.80):
        self.bridge_weight: float = 0.5
        self.factor_weight: float = 0.5
        self.bridge_mse: float = np.nan
        self.factor_mse: float = np.nan
        self._min_factor_weight = min_factor_weight

    def set_weights(self, bridge_mse: float, factor_mse: float) -> None:
        """Compute inverse-MSE^2 weights from backtest MSEs.

        Uses squared inverse-MSE to more aggressively penalize the
        worse-performing model. If factor MSE is 2x better than bridge,
        factor gets 4x the weight instead of 2x.
        """
        self.bridge_mse = bridge_mse
        self.factor_mse = factor_mse

        if bridge_mse <= 0 or factor_mse <= 0:
            self.bridge_weight = 0.5
            self.factor_weight = 0.5
            return

        inv_bridge = 1.0 / (bridge_mse ** 2)
        inv_factor = 1.0 / (factor_mse ** 2)
        total = inv_bridge + inv_factor

        self.factor_weight = max(inv_factor / total, self._min_factor_weight)
        self.bridge_weight = 1.0 - self.factor_weight

    def combine(self, bridge_forecast: float, factor_forecast: float) -> float:
        """Normalize stored weights over finite available point forecasts."""
        return self._combine_points([bridge_forecast, factor_forecast],
                                    [self.bridge_weight, self.factor_weight])

    @staticmethod
    def _normalized_weights(weights, available):
        weights = np.asarray(weights, dtype=float)
        available = np.asarray(available, dtype=bool)
        clean = np.where(available & np.isfinite(weights) & (weights > 0), weights, 0.)
        if not available.any():
            return np.zeros(len(weights))
        if not clean.any():
            clean = available.astype(float)
        # Scale first to avoid overflow from large but finite stored weights.
        clean = clean / clean.max()
        return clean / clean.sum()

    @classmethod
    def _combine_points(cls, forecasts, weights):
        values = np.asarray(forecasts, dtype=float)
        available = np.isfinite(values)
        effective = cls._normalized_weights(weights, available)
        return float(np.dot(values[available], effective[available])) if available.any() else np.nan

    def combine_samples(
        self,
        bridge_samples: np.ndarray,
        factor_samples: np.ndarray,
    ) -> np.ndarray:
        """Weighted MIXTURE of the two predictive distributions (see
        combine_three_samples) so the interval reflects model disagreement."""
        return self._mixture([
            (bridge_samples, self.bridge_weight),
            (factor_samples, self.factor_weight),
        ])

    # --- Three-model ensemble (bridge + factor + kalman) ---

    def set_weights_three(
        self, bridge_mse: float, factor_mse: float, kalman_mse: float,
        min_bridge_cap: float = 0.15,
    ) -> None:
        """Compute inverse-MSE^2 weights for three models.

        Caps bridge at min_bridge_cap to prevent it from dominating.
        Remaining weight is split between factor and kalman by inv-MSE^2.
        """
        self.bridge_mse = bridge_mse
        self.factor_mse = factor_mse
        self.kalman_mse = kalman_mse

        mses = {"bridge": bridge_mse, "factor": factor_mse, "kalman": kalman_mse}
        valid = {k: v for k, v in mses.items() if v > 0 and not np.isnan(v)}

        if len(valid) < 2:
            # Not enough valid models for weighting
            n = max(len(valid), 1)
            self.bridge_weight = 1.0 / 3
            self.factor_weight = 1.0 / 3
            self.kalman_weight = 1.0 / 3
            return

        inv = {k: 1.0 / (v ** 2) for k, v in valid.items()}
        total = sum(inv.values())
        raw_weights = {k: inv[k] / total for k in inv}

        # Cap bridge, redistribute to factor + kalman
        w_b = min(raw_weights.get("bridge", 0.0), min_bridge_cap)
        remaining = 1.0 - w_b
        # Split remaining between factor and kalman proportionally
        fk_total = raw_weights.get("factor", 0.0) + raw_weights.get("kalman", 0.0)
        if fk_total > 0:
            w_f = remaining * raw_weights.get("factor", 0.0) / fk_total
            w_k = remaining * raw_weights.get("kalman", 0.0) / fk_total
        else:
            w_f = remaining / 2
            w_k = remaining / 2

        self.bridge_weight = w_b
        self.factor_weight = w_f
        self.kalman_weight = w_k

    def set_weights_skill(self, mses: dict, power: int = 3,
                          min_models: int = 1) -> None:
        """Concentrate weight on the best available model(s) by inverse-MSE^power.

        `mses` maps model name ('bridge'|'factor'|'kalman') -> MSE. Only models with
        a positive, finite MSE are weighted; missing/invalid models get weight 0.
        Higher `power` concentrates harder on the lowest-MSE model. Default power=3
        was chosen from the intra-quarter trajectory: the Kalman DFM dominates and a
        blend with the weaker factor/bridge raises MAE, so the ensemble should track
        the best model closely rather than average toward the field.
        """
        self.bridge_mse = mses.get("bridge", np.nan)
        self.factor_mse = mses.get("factor", np.nan)
        self.kalman_mse = mses.get("kalman", np.nan)

        valid = {k: v for k, v in mses.items()
                 if v is not None and np.isfinite(v) and v > 0}
        weights = {"bridge": 0.0, "factor": 0.0, "kalman": 0.0}
        if valid and len(valid) >= min_models:
            inv = {k: (1.0 / v) ** power for k, v in valid.items()}
            total = sum(inv.values())
            for k in valid:
                weights[k] = inv[k] / total
        else:
            weights = {k: 1.0 / 3 for k in weights}

        self.bridge_weight = weights["bridge"]
        self.factor_weight = weights["factor"]
        self.kalman_weight = weights["kalman"]

    def combine_three(
        self, bridge_fc: float, factor_fc: float, kalman_fc: float,
    ) -> float:
        """Normalize the same way as the two-model fallback path."""
        return self._combine_points([bridge_fc, factor_fc, kalman_fc],
                                    [self.bridge_weight, self.factor_weight,
                                     getattr(self, "kalman_weight", 0.)])

    def combine_distribution(self, forecasts, samples):
        """Use one point-availability contract for both forecast and distribution.

        A finite point with missing uncertainty does not disappear silently from
        the mixture: retain its point weight but report the distribution missing.
        Sample means need not exactly equal model points (finite bootstrap error).
        """
        names = list(forecasts)
        values = np.asarray([forecasts[name] for name in names], dtype=float)
        stored = [getattr(self, name + '_weight', 0.) for name in names]
        weights = self._normalized_weights(stored, np.isfinite(values))
        point = self._combine_points(values, stored)
        arrays = [np.asarray(samples[name], dtype=float).reshape(-1)
                  if samples.get(name) is not None else np.array([]) for name in names]
        n = max((len(array) for array in arrays), default=0)
        missing = [name for name, array, weight in zip(names, arrays, weights)
                   if weight > 0 and not np.isfinite(array).any()]
        status = 'unavailable' if not np.isfinite(point) else 'missing_member_samples' if missing else 'available'
        if status != 'available':
            distribution = np.full(n, np.nan)
        else:
            distribution = self._mixture([(array, weight) for array, weight in zip(arrays, weights)], n_samples=n)
        audit = {'policy': 'finite_available_models_normalized_v2',
                 'effective_weights': dict(zip(names, map(float, weights))),
                 'point_available': dict(zip(names, map(bool, np.isfinite(values)))),
                 'distribution_status': status, 'missing_member_samples': missing,
                 'sample_counts': dict(zip(names, [int(np.isfinite(array).sum()) for array in arrays]))}
        return point, distribution, audit

    def combine_three_samples(
        self,
        bridge_samples: np.ndarray,
        factor_samples: np.ndarray,
        kalman_samples: np.ndarray,
    ) -> np.ndarray:
        """Build the ensemble predictive distribution as a weighted MIXTURE of the
        per-model sample distributions (not a weighted average of the arrays).

        A weighted average, sum_i w_i * samples_i, shrinks variance toward the best
        model and ignores that the model point forecasts differ — so the interval
        stays narrow even when the models violently disagree (a regime-stress signal).
        Stress testing showed this directly: interval coverage was 98% when models
        agreed but 68% when they disagreed, because width ignored disagreement.

        A mixture (draw from model i with probability w_i) has the same mean as the
        blended point but a variance that adds the BETWEEN-model dispersion to the
        within-model residual spread — so the interval widens automatically when the
        models disagree. Unavailable (all-NaN) models are dropped and weights
        renormalized.
        """
        members = [
            (bridge_samples, self.bridge_weight),
            (factor_samples, self.factor_weight),
            (kalman_samples, getattr(self, "kalman_weight", 0.0)),
        ]
        return self._mixture(members)

    @classmethod
    def _mixture(cls, members, n_samples=None) -> np.ndarray:
        arrays = [np.asarray(s, dtype=float).reshape(-1) if s is not None else np.array([])
                  for s, _ in members]
        n = max((len(s) for s in arrays), default=0) if n_samples is None else n_samples
        clean = [s[np.isfinite(s)] for s in arrays]
        available = [len(s) > 0 for s in clean]
        if not any(available):
            return np.full(n, np.nan)
        weights = cls._normalized_weights([w for _, w in members], available)
        # Largest-remainder allocation preserves exactly n draws. Ties follow
        # member order for deterministic runs; each count differs by <1 from n*w.
        expected = n * weights
        counts = np.floor(expected).astype(int)
        remainder = n - int(counts.sum())
        order = np.argsort(-(expected-counts), kind='stable')
        counts[order[:remainder]] += 1
        parts = [np.resize(s, int(k)) for s, k in zip(clean, counts) if k > 0]
        return np.concatenate(parts) if parts else np.array([], dtype=float)

    def summary(self) -> dict:
        result = {
            "bridge_weight": round(self.bridge_weight, 3),
            "factor_weight": round(self.factor_weight, 3),
            "bridge_mse": round(self.bridge_mse, 4) if not np.isnan(self.bridge_mse) else None,
            "factor_mse": round(self.factor_mse, 4) if not np.isnan(self.factor_mse) else None,
        }
        if hasattr(self, "kalman_weight"):
            result["kalman_weight"] = round(self.kalman_weight, 3)
        if hasattr(self, "kalman_mse") and not np.isnan(getattr(self, "kalman_mse", np.nan)):
            result["kalman_mse"] = round(self.kalman_mse, 4)
        return result
