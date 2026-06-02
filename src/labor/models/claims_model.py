"""
claims_model.py — Weekly Claims Forecasting Model
===================================================
Short-horizon forecaster for initial jobless claims (ICSA).
OLS + HAC on weekly data with AR lags, 4-week MA, and financial proxies.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm
from labor.models.model_registry import TargetConfig
from labor.data.transforms import compute_4wk_ma


class ClaimsModel:
    def __init__(self, config: TargetConfig):
        self.config = config
        self.model = None
        self.fitted_values: pd.Series = pd.Series(dtype=float)
        self.residuals: pd.Series = pd.Series(dtype=float)
        self.feature_cols: list = []
        self._using_fallback = False

    @property
    def key(self) -> str:
        return self.config.key

    @property
    def target_col(self) -> str:
        return self.config.key

    def prepare_features(self, weekly_df: pd.DataFrame) -> pd.DataFrame:
        target = self.target_col
        if target not in weekly_df.columns:
            return pd.DataFrame()
        feature_df = weekly_df[[target]].copy()
        predictor_cols = []
        for pred in self.config.predictors:
            name = pred.get("name", "")
            lag = pred.get("lag", 0)
            source = pred.get("source", "")
            transform = pred.get("transform", "")
            if source == "self" and transform == "ma4":
                col = f"{self.config.key}_4wma"
                feature_df[col] = compute_4wk_ma(weekly_df[target])
                predictor_cols.append(col)
            elif source == "self":
                col = f"{self.config.key}_ar{lag}"
                feature_df[col] = weekly_df[target].shift(lag)
                predictor_cols.append(col)
            elif source in ("fred", "daily"):
                src_col = name
                if src_col not in weekly_df.columns:
                    continue
                lagged_col = f"{name}_lag{lag}"
                feature_df[lagged_col] = weekly_df[src_col].shift(lag)
                predictor_cols.append(lagged_col)
        self.feature_cols = predictor_cols
        return feature_df.dropna()

    def fit(self, weekly_df: pd.DataFrame, train_end: str) -> bool:
        df = self.prepare_features(weekly_df)
        if df.empty or len(self.feature_cols) == 0:
            return self._fit_fallback(weekly_df, train_end)
        ar_prefix = f"{self.config.key}_ar"
        external_cols = [c for c in self.feature_cols
                         if not c.startswith(ar_prefix) and c != f"{self.config.key}_4wma"]
        if self.config.model_type == "multivariate" and len(external_cols) == 0:
            return self._fit_fallback(weekly_df, train_end)
        target = self.target_col
        tr = df[df.index <= train_end]
        if len(tr) < 52:
            return self._fit_fallback(weekly_df, train_end)
        y_train = tr[target]
        X_train = tr[self.feature_cols]
        try:
            X_const = sm.add_constant(X_train)
            ols = sm.OLS(y_train, X_const).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
            self.model = ols
            X_full = sm.add_constant(df[self.feature_cols])
            self.fitted_values = pd.Series(ols.predict(X_full), index=df.index, name=f"{self.config.key}_fit")
            self._using_fallback = False
        except Exception as e:
            print(f"  WARN: Failed to fit {self.config.key}: {e}")
            return self._fit_fallback(weekly_df, train_end)
        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()
        return True

    def _fit_fallback(self, weekly_df: pd.DataFrame, train_end: str) -> bool:
        target = self.target_col
        if target not in weekly_df.columns:
            return False
        df = weekly_df[[target]].copy()
        ar_cols = []
        for lag in [1, 2, 4]:
            col = f"{self.config.key}_ar{lag}"
            df[col] = df[target].shift(lag)
            ar_cols.append(col)
        df = df.dropna()
        tr = df[df.index <= train_end]
        if len(tr) < 26:
            return False
        try:
            X = sm.add_constant(tr[ar_cols])
            ols = sm.OLS(tr[target], X).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
            self.model = ols
            self.feature_cols = ar_cols
            X_full = sm.add_constant(df[ar_cols])
            self.fitted_values = pd.Series(ols.predict(X_full), index=df.index, name=f"{self.config.key}_fit")
            self._using_fallback = True
        except Exception:
            return False
        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()
        return True

    def predict_value(self, features: dict) -> float:
        if self.model is None:
            return np.nan
        row = {"const": 1.0}
        for c in self.feature_cols:
            row[c] = features.get(c, np.nan)
        X = pd.DataFrame([row])
        if X.isna().any().any():
            return np.nan
        return float(self.model.predict(X)[0])

    def forecast_one(self, weekly_df: pd.DataFrame, forecast_date: pd.Timestamp, prev_values: list = None) -> float:
        if self.model is None:
            return np.nan
        target = self.target_col
        if prev_values is None:
            prev_values = []
        features = {}
        for pred in self.config.predictors:
            name = pred.get("name", "")
            lag = pred.get("lag", 0)
            source = pred.get("source", "")
            transform = pred.get("transform", "")
            if source == "self" and transform == "ma4":
                col = f"{self.config.key}_4wma"
                if target in weekly_df.columns:
                    ma = compute_4wk_ma(weekly_df[target]).dropna()
                    features[col] = float(ma.iloc[-1]) if len(ma) > 0 else np.nan
            elif source == "self":
                col = f"{self.config.key}_ar{lag}"
                idx = lag - 1
                if idx < len(prev_values):
                    features[col] = prev_values[idx]
                elif target in weekly_df.columns:
                    vals = weekly_df[target].dropna()
                    if len(vals) >= lag:
                        features[col] = float(vals.iloc[-lag])
                    elif len(vals) > 0:
                        features[col] = float(vals.iloc[-1])
                    else:
                        features[col] = np.nan
            else:
                src_col = name
                lagged_col = f"{name}_lag{lag}"
                if src_col in weekly_df.columns:
                    vals = weekly_df[src_col].dropna()
                    if len(vals) >= lag + 1:
                        features[lagged_col] = float(vals.iloc[-(lag + 1)])
                    elif len(vals) > 0:
                        features[lagged_col] = float(vals.iloc[-1])
                    else:
                        features[lagged_col] = np.nan
                else:
                    features[lagged_col] = np.nan
        if self._using_fallback:
            for lag in [1, 2, 4]:
                col = f"{self.config.key}_ar{lag}"
                if col not in features:
                    if prev_values and lag - 1 < len(prev_values):
                        features[col] = prev_values[lag - 1]
                    elif target in weekly_df.columns:
                        vals = weekly_df[target].dropna()
                        features[col] = float(vals.iloc[-lag]) if len(vals) >= lag else np.nan
        return self.predict_value(features)

    def bootstrap_samples(self, point_forecast: float, n_boot: int = 2000, rng: np.random.Generator = None) -> np.ndarray:
        if self.residuals is None or len(self.residuals) < 5 or np.isnan(point_forecast):
            return np.full(n_boot, point_forecast)
        resid_vals = self.residuals.dropna().values
        if rng is not None:
            indices = rng.integers(0, len(resid_vals), size=n_boot)
        else:
            indices = np.random.randint(0, len(resid_vals), size=n_boot)
        return point_forecast + resid_vals[indices]

    def summary(self) -> dict:
        info = {"key": self.config.key, "label": self.config.label,
                "model_type": self.config.model_type, "using_fallback": self._using_fallback,
                "n_residuals": len(self.residuals), "features": self.feature_cols}
        if hasattr(self.model, "rsquared"):
            info["r2"] = self.model.rsquared
        return info
