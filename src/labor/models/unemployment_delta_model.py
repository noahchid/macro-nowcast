"""Claims-based ΔUNRATE ridge model: level = released M-1 rate + predicted change.

Research challenger ported from the retired labor repo (commit 6443f26).
U-3 is persistent and rounded to 0.1 pp, so a level bridge must beat
"last month = this month". This model regresses the one-month change on
current-month claims (level and change; partial-month proxies live) and the
prior level, with TimeSeriesSplit-CV ridge on standardized inputs. Too little
history falls back to no change. Inputs share the calendar-month builder in
``unemployment_change_features``. Not a production forecast.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from labor.models.unemployment_change_features import (
    CHANGE_FEATURE_VERSION, DELTA_PREDICTORS, forecast_inputs, training_panel)
from shared.ridge_fit import fit_ridge_with_cv

ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def delta_config(config):
    result = copy.deepcopy(config)
    result.predictors = copy.deepcopy(DELTA_PREDICTORS)
    result.model_type = 'delta_ridge'
    return result


class UnemploymentDeltaModel:
    def __init__(self, config, exclude_covid: bool = True, alpha_grid=None, min_train: int = 60):
        self.config = config
        self._exclude_covid = exclude_covid
        self._alpha_grid = alpha_grid or ALPHA_GRID
        self._min_train = min_train
        self.model = None
        self.feature_cols: list[str] = []
        self._x_mean = pd.Series(dtype=float)
        self._x_std = pd.Series(dtype=float)
        self.delta_residuals = pd.Series(dtype=float)
        self._using_fallback = False
        self.n_train = 0
        self.last_feature_audit: dict = {}

    @property
    def key(self) -> str:
        return self.config.key

    def fit(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        self.feature_version = CHANGE_FEATURE_VERSION
        frame, columns = training_panel(monthly_df, self.key, self.config.predictors,
                                        train_end, self._exclude_covid)
        if len(frame) < self._min_train or not columns:
            return self._fit_fallback(monthly_df, train_end)
        X, y = frame[columns], frame['_delta']
        try:
            self._x_mean = X.mean()
            self._x_std = X.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
            result = fit_ridge_with_cv((X - self._x_mean) / self._x_std, y, alpha_grid=self._alpha_grid,
                                       n_splits=min(5, max(2, len(X) // 24)))
        except Exception as exc:  # pragma: no cover - defensive
            print(f'  WARN: delta model fit failed: {exc}')
            return self._fit_fallback(monthly_df, train_end)
        self.model = result
        self.feature_cols = columns
        self.delta_residuals = result.residuals
        self._using_fallback = False
        self.n_train = len(frame)
        return True

    def _fit_fallback(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        """No-change forecast; residuals are the historical one-month changes."""
        frame, _ = training_panel(monthly_df, self.key, [], train_end, self._exclude_covid)
        if len(frame) < 12:
            return False
        self.model = None
        self.feature_cols = []
        self.delta_residuals = frame['_delta'].rename('residual')
        self._using_fallback = True
        self.n_train = len(frame)
        return True

    def predict_delta(self, monthly_df: pd.DataFrame, forecast_date) -> tuple[float, float]:
        """(predicted change, released M-1 anchor level)."""
        if getattr(self, 'feature_version', None) != CHANGE_FEATURE_VERSION:
            raise ValueError('Unemployment change feature schema changed; refit the delta model')
        features, audit, anchor = forecast_inputs(monthly_df, self.key, self.config.predictors,
                                                  forecast_date, self.feature_cols)
        self.last_feature_audit = audit
        if not np.isfinite(anchor):
            return np.nan, anchor
        if self._using_fallback:
            return 0.0, anchor
        X = pd.DataFrame([{c: features.get(c, np.nan) for c in self.feature_cols}])
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            return np.nan, anchor
        return float(self.model.predict((X - self._x_mean) / self._x_std)[0]), anchor

    def forecast_one(self, monthly_df: pd.DataFrame, forecast_date, prev_values=None) -> float:
        del prev_values  # BridgeModel-compatible signature; no recursion here
        delta, anchor = self.predict_delta(monthly_df, forecast_date)
        return float(anchor + delta) if np.isfinite(delta) else np.nan

    def bootstrap_samples(self, point_forecast: float, n_boot: int = 2000,
                          rng: np.random.Generator | None = None) -> np.ndarray:
        """In-sample residual bootstrap (same convention as BridgeModel)."""
        resid = self.delta_residuals.dropna().to_numpy()
        if len(resid) < 5 or not np.isfinite(point_forecast):
            return np.full(n_boot, point_forecast)
        rng = rng or np.random.default_rng()
        return point_forecast + resid[rng.integers(0, len(resid), size=n_boot)]

    def summary(self) -> dict:
        info = {'key': self.key, 'model_type': 'delta_ridge', 'using_fallback': self._using_fallback,
                'features': self.feature_cols, 'n_train': self.n_train,
                'target': 'one_month_change_added_to_released_prior_level'}
        if self.model is not None:
            info['alpha'] = self.model.alpha
            info['coefficients_standardized'] = self.model.coefs.to_dict()
        return info
