"""Differenced unemployment bridge: Δu on month-on-month predictor changes.

Root-cause fix for the levels bridge's upward bias (docs/LABOR_UNEMPLOYMENT_BIAS.md).
The levels equation u_t = a + b·u_{t-1} + Σc·x_t with b < 1 mean-reverts every
forecast toward the long-sample average rate (~5.7%); once level predictors
(sentiment, temp help, quits) drifted away from unemployment after 2022,
nothing offset that pull. Here b is fixed at 1 and every predictor enters as a
calendar month-on-month change, so neither a sample mean nor drifting levels
can accumulate into a level offset.

Inputs reuse the production predictor list and bounded carries
(``labor-monthly-calendar-v1``): carries apply to *levels* before differencing,
so a carried (unreleased) month contributes a zero change. The level forecast
is the released prior-month rate (carried at most one month, as the levels
bridge's ``unemployment_ar1`` is) plus the predicted change. Drop-in for
``BridgeModel`` in the fit/forecast/bootstrap/summary interface.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from labor.models.monthly_features import calendar_frame, feature_specs

FEATURE_VERSION = 'labor-unemployment-differenced-v1'
COVID_START = pd.Timestamp('2020-03-01')
COVID_END = pd.Timestamp('2020-06-01')


class DifferencedBridgeModel:
    model_kind = 'differenced_bridge'

    def __init__(self, config, exclude_covid: bool = True, min_train: int = 36):
        self.config = config
        self.model = None
        self.feature_cols: list[str] = []
        self.residuals = pd.Series(dtype=float)
        self._using_fallback = False
        self._exclude_covid = exclude_covid
        self._min_train = min_train
        self.last_feature_audit: dict = {}

    @property
    def key(self) -> str:
        return self.config.key

    @property
    def target_col(self) -> str:
        return self.config.key

    # ----------------------------------------------------------------- features
    def _specs(self):
        for name, column, lag, carry in feature_specs(self.config):
            own = column == self.key
            yield (f'{self.key}_d_lag{lag}' if own else f'{column}_d_lag{lag}'), column, lag, carry

    def _panel(self, monthly_df, through=None, prev_values=None, period=None):
        panel = calendar_frame(monthly_df, through)
        if prev_values and period is not None:
            for i, value in enumerate(prev_values):
                panel.loc[(period - i - 1).start_time, self.key] = value
        values, origins = {}, {}
        for name, column, lag, carry in self._specs():
            if column not in panel:
                continue
            level = pd.to_numeric(panel[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
            origin = pd.Series(panel.index, index=panel.index).where(level.notna())
            if carry:
                level, origin = level.ffill(limit=carry), origin.ffill(limit=carry)
            values[name] = level.diff().shift(lag)
            origins[name] = origin.shift(lag)
        target = pd.to_numeric(panel[self.key], errors='coerce') if self.key in panel else pd.Series(np.nan, index=panel.index)
        return pd.DataFrame(values, index=panel.index), pd.DataFrame(origins, index=panel.index), target

    def prepare_features(self, monthly_df: pd.DataFrame) -> pd.DataFrame:
        features, _, target = self._panel(monthly_df)
        self.feature_cols = list(features.columns)
        frame = features.copy()
        frame['_delta'] = target.diff()
        return frame.dropna()

    def _mask(self, frame):
        if not self._exclude_covid:
            return frame
        return frame[~((frame.index >= COVID_START) & (frame.index <= COVID_END))]

    # ----------------------------------------------------------------- fit
    def fit(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        self.feature_version = FEATURE_VERSION
        if self.key not in monthly_df:
            return False
        frame = self.prepare_features(monthly_df)
        train = self._mask(frame[frame.index <= pd.Timestamp(train_end)])
        if len(train) < self._min_train or not self.feature_cols:
            return self._fit_fallback(monthly_df, train_end)
        try:
            ols = sm.OLS(train['_delta'], sm.add_constant(train[self.feature_cols], has_constant='add')).fit(
                cov_type='HAC', cov_kwds={'maxlags': 4})
        except Exception as exc:  # pragma: no cover - mirrors BridgeModel
            print(f'  WARN: Failed to fit {self.key} differenced bridge: {exc}')
            return self._fit_fallback(monthly_df, train_end)
        self.model = ols
        self.residuals = ols.resid.rename('r')
        self._using_fallback = False
        return True

    def _fit_fallback(self, monthly_df, train_end) -> bool:
        """No change; residuals are historical one-month changes."""
        target = calendar_frame(monthly_df)[self.key]
        delta = self._mask(pd.to_numeric(target, errors='coerce').diff().loc[:pd.Timestamp(train_end)].dropna().to_frame('r'))['r']
        if len(delta) < 12:
            return False
        self.model = None
        self.feature_cols = []
        self.residuals = delta
        self._using_fallback = True
        return True

    # ----------------------------------------------------------------- forecast
    def _anchor(self, monthly_df, period, prev_values=None):
        """Released prior-month level, carried at most one month."""
        carry = next((c for _, col, _, c in self._specs() if col == self.key), 1)
        panel = calendar_frame(monthly_df, period.start_time)
        if prev_values:
            for i, value in enumerate(prev_values):
                panel.loc[(period - i - 1).start_time, self.key] = value
        level = pd.to_numeric(panel[self.key], errors='coerce') if self.key in panel else pd.Series(dtype=float)
        level = level.loc[:(period - 1).start_time]
        known = level.dropna()
        if known.empty:
            return np.nan, None
        source = known.index.max().to_period('M')
        if (period - 1).ordinal - source.ordinal > carry:
            return np.nan, str(source)
        return float(known.iloc[-1]), str(source)

    def predict_delta(self, monthly_df, forecast_date, prev_values=None) -> float:
        period = pd.Timestamp(forecast_date).to_period('M')
        if self._using_fallback:
            self.last_feature_audit = {}
            return 0.0
        features, origins, _ = self._panel(monthly_df, through=period.start_time,
                                           prev_values=prev_values, period=period)
        row, audit = {}, {}
        for name, column, lag, carry in self._specs():
            if name not in self.feature_cols:
                continue
            value = features[name].get(period.start_time, np.nan) if name in features else np.nan
            origin = origins[name].get(period.start_time, pd.NaT) if name in origins else pd.NaT
            requested = period - lag
            source = origin.to_period('M') if pd.notna(origin) else None
            age = requested.ordinal - source.ordinal if source is not None else None
            row[name] = float(value)
            audit[name] = {'requested_period': str(requested), 'source_period': str(source) if source else None,
                           'carried_months': age, 'transform': 'month_on_month_change',
                           'status': 'missing' if not np.isfinite(value) else 'carried_forward' if age else 'observed',
                           'value': float(value) if np.isfinite(value) else None}
        self.last_feature_audit = audit
        X = pd.DataFrame([{'const': 1.0, **row}])[['const'] + self.feature_cols]
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            return np.nan
        return float(self.model.predict(X)[0])

    def forecast_one(self, monthly_df: pd.DataFrame, forecast_date, prev_values: list = None) -> float:
        if self.model is None and not self._using_fallback:
            return np.nan
        if getattr(self, 'feature_version', None) != FEATURE_VERSION:
            raise ValueError('Unemployment differenced-bridge schema changed; refit the labor models')
        period = pd.Timestamp(forecast_date).to_period('M')
        delta = self.predict_delta(monthly_df, forecast_date, prev_values)
        anchor, source = self._anchor(monthly_df, period, prev_values)
        self.last_feature_audit['_anchor'] = {'requested_period': str(period - 1), 'source_period': source,
                                              'value': anchor if np.isfinite(anchor) else None,
                                              'status': 'observed' if source == str(period - 1) else
                                              'carried_forward' if np.isfinite(anchor) else 'missing'}
        if not (np.isfinite(delta) and np.isfinite(anchor)):
            return np.nan
        return float(anchor + delta)

    def bootstrap_samples(self, point_forecast: float, n_boot: int = 2000,
                          rng: np.random.Generator = None, residual_scale: float = 1.0) -> np.ndarray:
        resid = self.residuals.dropna().to_numpy() * residual_scale
        if len(resid) < 5 or not np.isfinite(point_forecast):
            return np.full(n_boot, point_forecast)
        idx = rng.integers(0, len(resid), size=n_boot) if rng is not None else np.random.randint(0, len(resid), size=n_boot)
        return point_forecast + resid[idx]

    def summary(self) -> dict:
        info = {'key': self.key, 'label': self.config.label, 'model_type': self.model_kind,
                'using_fallback': self._using_fallback, 'n_residuals': len(self.residuals),
                'features': self.feature_cols, 'feature_version': getattr(self, 'feature_version', None)}
        if self.model is not None:
            info['r2'] = float(self.model.rsquared)
        return info
