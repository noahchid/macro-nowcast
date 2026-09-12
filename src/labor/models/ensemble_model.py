# src/models/ensemble_model.py
"""
ensemble_model.py — Ensemble NFP Model (OLS + Ridge)
======================================================
Wraps OLS and ridge bridge models with configured equal or inverse-MSE blending.
Production retains equal weights while dated observed errors support a shadow
adaptive comparison. COVID exclusion in child-model fitting is always on.
"""
from __future__ import annotations

import copy
from collections import deque

import numpy as np
import pandas as pd

from labor.models.bridge_model import BridgeModel
from labor.models.model_registry import TargetConfig


class EnsembleNFPModel:
    """Two-model ensemble for NFP forecasting."""

    def __init__(self, config: TargetConfig, window: int = 12):
        self.config = config
        self._window = window
        self.weighting_policy = config.ensemble.get("weighting_policy", "inverse_mse")
        if self.weighting_policy not in {"equal", "inverse_mse"}:
            raise ValueError("Unknown NFP weighting policy")
        self.learning_history = []

        # Build OLS config (base predictors from YAML)
        self._ols_config = config

        # Build ridge config (base + extra predictors from ensemble block)
        extra = config.ensemble.get("ridge_extra_predictors", [])
        ridge_config = copy.deepcopy(config)
        ridge_config.predictors = list(config.predictors) + list(extra)
        self._ridge_config = ridge_config

        # Child models — COVID exclusion always on
        self.ols_model = BridgeModel(self._ols_config, exclude_covid=True, estimator="ols")
        self.ridge_model = BridgeModel(self._ridge_config, exclude_covid=True, estimator="ridge")

        # Inverse-MSE tracking
        self._ols_errors: deque = deque(maxlen=window)
        self._ridge_errors: deque = deque(maxlen=window)

        # Cache last component forecasts for bootstrap centering
        self._last_ols_fc: float = np.nan
        self._last_ridge_fc: float = np.nan

    def fit(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        ols_ok = self.ols_model.fit(monthly_df, train_end)
        ridge_ok = self.ridge_model.fit(monthly_df, train_end)
        return ols_ok or ridge_ok

    def get_weights(self) -> tuple[float, float]:
        """Return (w_ols, w_ridge) based on trailing OOS errors."""
        if getattr(self, "weighting_policy", "inverse_mse") == "equal":
            return 0.5, 0.5
        return self.get_adaptive_weights()

    def get_adaptive_weights(self) -> tuple[float, float]:
        """Shadow candidate, requiring a complete window of paired outcomes."""
        if len(self._ols_errors) < self._window:
            return 0.5, 0.5
        ols_mse = float(np.mean(np.array(self._ols_errors) ** 2))
        ridge_mse = float(np.mean(np.array(self._ridge_errors) ** 2))
        # Guard against zero MSE
        if ols_mse == 0 and ridge_mse == 0:
            return 0.5, 0.5
        if ols_mse == 0:
            return 1.0, 0.0
        if ridge_mse == 0:
            return 0.0, 1.0
        inv_ols = 1.0 / ols_mse
        inv_ridge = 1.0 / ridge_mse
        total = inv_ols + inv_ridge
        return inv_ols / total, inv_ridge / total

    def record_oos_error(self, ols_error: float, ridge_error: float) -> None:
        """Record out-of-sample errors for weight updating."""
        if not np.isfinite([ols_error, ridge_error]).all():
            return
        self._ols_errors.append(float(ols_error))
        self._ridge_errors.append(float(ridge_error))

    def set_learning_history(self, records: list) -> None:
        """Replace queues from validated, dated pairs; refits do not erase history.

        Runtime callers use ensemble_history's release/receipt validation. Legacy
        anonymous walk-forward queues are never imported as observed history.
        """
        records = copy.deepcopy(records)
        if len({row["target_period"] for row in records}) != len(records):
            raise ValueError("Duplicate NFP learning target")
        if any(not np.isfinite([row["ols_error"], row["ridge_error"]]).all() for row in records):
            raise ValueError("Nonfinite NFP learning error")
        self.learning_history = sorted(records, key=lambda row: (row["release_date"], row["target_period"]))
        self._ols_errors = deque(maxlen=self._window)
        self._ridge_errors = deque(maxlen=self._window)
        for row in self.learning_history:
            self.record_oos_error(row["ols_error"], row["ridge_error"])

    def forecast_diagnostics(self) -> dict:
        ols, ridge = self._last_ols_fc, self._last_ridge_fc
        weights = self.get_weights()
        if np.isfinite(ols) and not np.isfinite(ridge):
            weights = (1., 0.)
        elif np.isfinite(ridge) and not np.isfinite(ols):
            weights = (0., 1.)
        return {"ols": float(ols) if np.isfinite(ols) else None,
                "ridge": float(ridge) if np.isfinite(ridge) else None,
                "weights": dict(zip(("ols", "ridge"), weights)),
                "shadow_adaptive_weights": dict(zip(("ols", "ridge"), self.get_adaptive_weights())),
                "policy": getattr(self, "weighting_policy", "inverse_mse"),
                "window": self._window,
                "scored_targets": len(getattr(self, "learning_history", [])),
                "weight_pairs": len(self._ols_errors)}

    def forecast_one(self, monthly_df: pd.DataFrame,
                     forecast_date: pd.Timestamp,
                     prev_values: list = None) -> float:
        ols_fc = self.ols_model.forecast_one(monthly_df, forecast_date, prev_values)
        ridge_fc = self.ridge_model.forecast_one(monthly_df, forecast_date, prev_values)
        self._last_ols_fc = ols_fc
        self._last_ridge_fc = ridge_fc
        if not np.isfinite(ols_fc) and not np.isfinite(ridge_fc):
            return np.nan
        if not np.isfinite(ols_fc):
            return ridge_fc
        if not np.isfinite(ridge_fc):
            return ols_fc
        w_ols, w_ridge = self.get_weights()
        return w_ols * ols_fc + w_ridge * ridge_fc

    def forecast_components(self, monthly_df: pd.DataFrame,
                            forecast_date: pd.Timestamp,
                            prev_values: list = None) -> dict:
        """Return individual model forecasts (for walk-forward error tracking)."""
        return {
            "ols": self.ols_model.forecast_one(monthly_df, forecast_date, prev_values),
            "ridge": self.ridge_model.forecast_one(monthly_df, forecast_date, prev_values),
        }

    def bootstrap_samples(self, point_forecast: float, n_boot: int = 2000,
                          rng: np.random.Generator = None,
                          residual_scale: float = 1.0) -> np.ndarray:
        w_ols, w_ridge = self.get_weights()
        # An unavailable child cannot contribute residuals to a one-model point.
        if np.isfinite(self._last_ols_fc) and not np.isfinite(self._last_ridge_fc):
            return self.ols_model.bootstrap_samples(
                self._last_ols_fc, n_boot=n_boot, rng=rng, residual_scale=residual_scale)
        if np.isfinite(self._last_ridge_fc) and not np.isfinite(self._last_ols_fc):
            return self.ridge_model.bootstrap_samples(
                self._last_ridge_fc, n_boot=n_boot, rng=rng, residual_scale=residual_scale)
        # Each child gets its own point forecast so bootstrap centers are correct.
        # The last forecast_one() stores component forecasts.
        ols_center = self._last_ols_fc if not np.isnan(self._last_ols_fc) else point_forecast
        ridge_center = self._last_ridge_fc if not np.isnan(self._last_ridge_fc) else point_forecast
        ols_samples = self.ols_model.bootstrap_samples(
            ols_center, n_boot=n_boot, rng=rng, residual_scale=residual_scale,
        )
        ridge_samples = self.ridge_model.bootstrap_samples(
            ridge_center, n_boot=n_boot, rng=rng, residual_scale=residual_scale,
        )
        return w_ols * ols_samples + w_ridge * ridge_samples

    def summary(self) -> dict:
        w_ols, w_ridge = self.get_weights()
        return {
            "ols": self.ols_model.summary(),
            "ridge": self.ridge_model.summary(),
            "weights": {"ols": w_ols, "ridge": w_ridge},
            "n_oos_errors": len(self._ols_errors),
        }
