"""
bridge_model.py — Monthly Bridge Equation Models
==================================================
Bridge equations for unemployment rate and nonfarm payrolls.
OLS + HAC, same pattern as GDP nowcaster's bridge_model.py.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm
from labor.models.model_registry import TargetConfig


COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2020-06-01")


class BridgeModel:
    def __init__(self, config: TargetConfig, exclude_covid: bool = False, estimator: str = "ols"):
        self.config = config
        self.model = None
        self.fitted_values: pd.Series = pd.Series(dtype=float)
        self.residuals: pd.Series = pd.Series(dtype=float)
        self.feature_cols: list = []
        self._using_fallback = False
        self._exclude_covid = exclude_covid
        self._estimator = estimator
        self._ridge_result = None

    @property
    def key(self) -> str:
        return self.config.key

    @property
    def target_col(self) -> str:
        return self.config.key

    def prepare_features(self, monthly_df: pd.DataFrame) -> pd.DataFrame:
        target = self.target_col
        if target not in monthly_df.columns:
            return pd.DataFrame()
        feature_df = monthly_df[[target]].copy()
        predictor_cols = []
        for pred in self.config.predictors:
            name = pred.get("name", "")
            lag = pred.get("lag", 0)
            source = pred.get("source", "")
            if source == "self":
                ar_col = f"{self.config.key}_ar{lag}"
                feature_df[ar_col] = monthly_df[target].shift(lag)
                predictor_cols.append(ar_col)
            else:
                src_col = name
                if src_col not in monthly_df.columns:
                    continue
                lagged_col = f"{name}_lag{lag}"
                feature_df[lagged_col] = monthly_df[src_col].shift(lag)
                predictor_cols.append(lagged_col)
        self.feature_cols = predictor_cols
        return feature_df.dropna()

    def _apply_covid_mask(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._exclude_covid:
            return df
        mask = (df.index >= COVID_START) & (df.index <= COVID_END)
        return df[~mask]

    def fit(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        df = self.prepare_features(monthly_df)
        if df.empty or len(self.feature_cols) == 0:
            return self._fit_fallback(monthly_df, train_end)
        ar_cols = {f"{self.config.key}_ar1"}
        external_cols = [c for c in self.feature_cols if c not in ar_cols]
        if len(external_cols) == 0:
            return self._fit_fallback(monthly_df, train_end)
        target = self.target_col
        tr = df[df.index <= train_end]
        tr = self._apply_covid_mask(tr)
        if len(tr) < 24:
            return self._fit_fallback(monthly_df, train_end)
        y_train = tr[target]
        X_train = tr[self.feature_cols]
        try:
            if self._estimator == "ridge":
                from shared.ridge_fit import fit_ridge_with_cv
                ridge_result = fit_ridge_with_cv(
                    X_train, y_train,
                    alpha_grid=[0.01, 0.1, 1.0, 10.0, 100.0],
                )
                self._ridge_result = ridge_result
                self.model = ridge_result
                X_full = df[self.feature_cols]
                self.fitted_values = pd.Series(
                    ridge_result.predict(X_full), index=df.index,
                    name=f"{self.config.key}_fit",
                )
                self._using_fallback = False
            else:
                X_const = sm.add_constant(X_train)
                ols = sm.OLS(y_train, X_const).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
                self.model = ols
                X_full = sm.add_constant(df[self.feature_cols])
                self.fitted_values = pd.Series(
                    ols.predict(X_full), index=df.index,
                    name=f"{self.config.key}_fit",
                )
                self._using_fallback = False
        except Exception as e:
            print(f"  WARN: Failed to fit {self.config.key}: {e}")
            return self._fit_fallback(monthly_df, train_end)
        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        residuals = (train_actual - train_fitted).dropna()
        self.residuals = self._apply_covid_mask(residuals.to_frame("r"))["r"]
        return True

    def _fit_fallback(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        target = self.target_col
        if target not in monthly_df.columns:
            return False
        df = monthly_df[[target]].copy()
        ar_col = f"{self.config.key}_ar1"
        df[ar_col] = df[target].shift(1)
        df = df.dropna()
        tr = df[df.index <= train_end]
        tr = self._apply_covid_mask(tr)
        if len(tr) < 12:
            return False
        try:
            X = sm.add_constant(tr[[ar_col]])
            ols = sm.OLS(tr[target], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            self.model = ols
            self.feature_cols = [ar_col]
            X_full = sm.add_constant(df[[ar_col]])
            self.fitted_values = pd.Series(ols.predict(X_full), index=df.index, name=f"{self.config.key}_fit")
            self._using_fallback = True
        except Exception:
            return False
        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        residuals = (train_actual - train_fitted).dropna()
        self.residuals = self._apply_covid_mask(residuals.to_frame("r"))["r"]
        return True

    def predict_value(self, features: dict) -> float:
        if self.model is None:
            return np.nan
        if self._estimator == "ridge" and self._ridge_result is not None:
            row = {}
            for c in self.feature_cols:
                row[c] = features.get(c, np.nan)
            X = pd.DataFrame([row])
            if X.isna().any().any():
                return np.nan
            return float(self._ridge_result.predict(X)[0])
        # OLS path
        row = {"const": 1.0}
        for c in self.feature_cols:
            row[c] = features.get(c, np.nan)
        X = pd.DataFrame([row])
        if X.isna().any().any():
            return np.nan
        return float(self.model.predict(X)[0])

    def forecast_one(self, monthly_df: pd.DataFrame, forecast_date: pd.Timestamp, prev_values: list = None) -> float:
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
            if source == "self":
                ar_col = f"{self.config.key}_ar{lag}"
                idx = lag - 1
                if idx < len(prev_values):
                    features[ar_col] = prev_values[idx]
                elif target in monthly_df.columns:
                    vals = monthly_df[target].dropna()
                    if len(vals) >= lag:
                        features[ar_col] = float(vals.iloc[-lag])
                    elif len(vals) > 0:
                        features[ar_col] = float(vals.iloc[-1])
                    else:
                        features[ar_col] = np.nan
            else:
                src_col = name
                lagged_col = f"{name}_lag{lag}"
                if src_col in monthly_df.columns:
                    vals = monthly_df[src_col].dropna()
                    if len(vals) >= lag + 1:
                        features[lagged_col] = float(vals.iloc[-(lag + 1)])
                    elif len(vals) > 0:
                        features[lagged_col] = float(vals.iloc[-1])
                    else:
                        features[lagged_col] = np.nan
                else:
                    features[lagged_col] = np.nan
        if self._using_fallback:
            ar_col = f"{self.config.key}_ar1"
            if ar_col not in features:
                if prev_values:
                    features[ar_col] = prev_values[0]
                elif target in monthly_df.columns:
                    vals = monthly_df[target].dropna()
                    features[ar_col] = float(vals.iloc[-1]) if len(vals) > 0 else np.nan
        return self.predict_value(features)

    def bootstrap_samples(self, point_forecast: float, n_boot: int = 2000,
                          rng: np.random.Generator = None,
                          residual_scale: float = 1.0) -> np.ndarray:
        if self.residuals is None or len(self.residuals) < 5 or np.isnan(point_forecast):
            return np.full(n_boot, point_forecast)
        resid_vals = self.residuals.dropna().values * residual_scale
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
