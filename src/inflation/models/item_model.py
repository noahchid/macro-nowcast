"""
item_model.py — Generic CPI Item Forecasting Model
====================================================
Each CPI item gets one ItemModel instance, configured from YAML.
Supports univariate (sklearn), multivariate (statsmodels OLS+HAC), and AR(1) models.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression


@dataclass
class ItemConfig:
    """Configuration for a single CPI item model."""
    key: str
    label: str
    fred_id: str
    weight: float
    group: str
    target_col: str
    model_type: str                       # "univariate" | "multivariate" | "ar1_only"
    predictors: list = field(default_factory=list)   # [{name, lag, source}, ...]
    fallback: str = "ar1"
    estimator: str = "ols"
    alpha_grid: list = field(default_factory=list)

    @classmethod
    def from_yaml(cls, key: str, d: dict) -> "ItemConfig":
        model_spec = d.get("model", {})
        return cls(
            key=key,
            label=d.get("label", key),
            fred_id=d.get("fred_id", ""),
            weight=d.get("weight", 0.0),
            group=d.get("group", ""),
            target_col=d.get("target_col", ""),
            model_type=model_spec.get("type", "ar1_only"),
            predictors=model_spec.get("predictors", []),
            fallback=model_spec.get("fallback", "ar1"),
            estimator=model_spec.get("estimator", "ols"),
            alpha_grid=model_spec.get("alpha_grid", []),
        )


class ItemModel:
    """
    Generic model for a single CPI item.

    Fits one of three model types:
      - univariate:    y ~ X  (sklearn LinearRegression)
      - multivariate:  y ~ const + X1 + ... + Xn + AR(1)  (statsmodels OLS, HAC)
      - ar1_only:      y ~ const + y_{t-1}  (statsmodels OLS, HAC)
    """

    def __init__(self, config: ItemConfig):
        self.config = config
        self.model = None
        self.fitted_values: pd.Series = pd.Series(dtype=float)
        self.residuals: pd.Series = pd.Series(dtype=float)
        self.feature_cols: list[str] = []
        self._using_fallback = False

    @property
    def key(self) -> str:
        return self.config.key

    @property
    def target_col(self) -> str:
        return self.config.target_col

    def prepare_features(self, macro: pd.DataFrame, train_end: str = None) -> pd.DataFrame:
        """
        Build feature matrix from macro DataFrame.
        Returns DataFrame with target + all predictor columns, NaN rows dropped.
        """
        target = self.config.target_col
        if target not in macro.columns:
            return pd.DataFrame()

        feature_df = macro[[target]].copy()
        predictor_cols = []

        for pred in self.config.predictors:
            name = pred.get("name", "")
            lag = pred.get("lag", 0)

            if name.startswith("_ar"):
                # Autoregressive term: lagged target
                ar_col = f"{self.config.key}_{name[1:]}"  # e.g., "oer_ar1", "oer_ar3"
                feature_df[ar_col] = macro[target].shift(lag)
                predictor_cols.append(ar_col)
            else:
                # Exogenous predictor
                if name not in macro.columns:
                    continue
                lagged_col = f"{name}_lag{lag}"
                feature_df[lagged_col] = macro[name].shift(lag)
                predictor_cols.append(lagged_col)

        self.feature_cols = predictor_cols
        return feature_df.dropna()

    def fit(self, macro: pd.DataFrame, train_end: str) -> bool:
        """
        Fit the model on training data (up to train_end).
        Returns True if fitting succeeded.
        """
        df = self.prepare_features(macro, train_end)
        if df.empty or len(self.feature_cols) == 0:
            return self._fit_fallback(macro, train_end)

        target = self.config.target_col
        tr = df[df.index <= train_end]

        if len(tr) < 24:
            return self._fit_fallback(macro, train_end)

        y_train = tr[target]
        X_train = tr[self.feature_cols]

        try:
            if getattr(self.config, "estimator", "ols") == "ridge":
                from shared.ridge_fit import fit_ridge_with_cv
                result = fit_ridge_with_cv(
                    X_train, y_train,
                    alpha_grid=self.config.alpha_grid or [0.1, 1.0, 10.0],
                )
                self.model = result
                self._ridge_alpha = result.alpha
                X_full = df[self.feature_cols]
                fitted = (X_full.values @ result.coefs.values) + result.intercept
                self.fitted_values = pd.Series(
                    fitted, index=df.index, name=f"{self.config.key}_fit"
                )
                self._using_fallback = False
            elif self.config.model_type == "univariate" and len(self.feature_cols) == 1:
                # sklearn LinearRegression for simple univariate
                self.model = LinearRegression()
                self.model.fit(X_train.values, y_train.values)
                self.fitted_values = pd.Series(
                    self.model.predict(df[self.feature_cols].values),
                    index=df.index,
                    name=f"{self.config.key}_fit",
                )
                self._using_fallback = False
            else:
                # statsmodels OLS with HAC for multivariate / AR models
                X_const = sm.add_constant(X_train)
                ols = sm.OLS(y_train, X_const).fit(
                    cov_type="HAC", cov_kwds={"maxlags": 6}
                )
                self.model = ols
                X_full = sm.add_constant(df[self.feature_cols])
                self.fitted_values = pd.Series(
                    ols.predict(X_full),
                    index=df.index,
                    name=f"{self.config.key}_fit",
                )
                self._using_fallback = False
        except Exception as e:
            print(f"  WARN: Failed to fit {self.config.key}: {e}")
            return self._fit_fallback(macro, train_end)

        # Store training residuals for bootstrap prediction intervals
        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()

        return True

    def _fit_fallback(self, macro: pd.DataFrame, train_end: str) -> bool:
        """Fit a simple AR(1) as fallback."""
        target = self.config.target_col
        if target not in macro.columns:
            return False

        df = macro[[target]].copy()
        ar_col = f"{self.config.key}_ar1"
        df[ar_col] = df[target].shift(1)
        df = df.dropna()
        tr = df[df.index <= train_end]

        if len(tr) < 12:
            return False

        try:
            X = sm.add_constant(tr[[ar_col]])
            ols = sm.OLS(tr[target], X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
            self.model = ols
            self.feature_cols = [ar_col]
            X_full = sm.add_constant(df[[ar_col]])
            self.fitted_values = pd.Series(
                ols.predict(X_full), index=df.index, name=f"{self.config.key}_fit",
            )
            self._using_fallback = True
        except Exception:
            return False

        # Store training residuals for bootstrap prediction intervals
        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()

        return True

    def predict_value(self, features: dict,
                      monthly_fallback: dict | None = None) -> float:
        """
        Predict a single value given a dict of feature values.
        For sklearn models: features must contain all feature_cols.
        For statsmodels: features must contain all feature_cols (const added automatically).

        If monthly_fallback is provided, NaN feature values are substituted
        with the fallback value when the underlying predictor name (i.e.,
        the feature key with any "_lag{N}" suffix stripped) is a key in the
        fallback dict.
        """
        if self.model is None:
            return np.nan

        # Substitute NaN features from monthly_fallback when possible.
        # Feature names use the convention "{predictor_name}_lag{N}" (exogenous)
        # or "{item_key}_ar{N}" (autoregressive — never has _lag suffix).
        if monthly_fallback:
            for col in list(features.keys()):
                if pd.isna(features[col]):
                    base = col.rsplit("_lag", 1)[0] if "_lag" in col else col
                    if base in monthly_fallback and not pd.isna(monthly_fallback[base]):
                        features[col] = float(monthly_fallback[base])

        from shared.ridge_fit import RidgeFitResult
        if isinstance(self.model, RidgeFitResult):
            coefs = self.model.coefs
            vals = np.array([features.get(c, np.nan) for c in coefs.index])
            if np.any(np.isnan(vals)):
                return np.nan
            return float(vals @ coefs.values + self.model.intercept)

        if isinstance(self.model, LinearRegression):
            X = np.array([[features.get(c, np.nan) for c in self.feature_cols]])
            if np.any(np.isnan(X)):
                return np.nan
            return float(self.model.predict(X)[0])
        else:
            # statsmodels
            row = {"const": 1.0}
            for c in self.feature_cols:
                row[c] = features.get(c, np.nan)
            X = pd.DataFrame([row])
            if X.isna().any().any():
                return np.nan
            return float(self.model.predict(X)[0])

    def forecast_one(self, macro: pd.DataFrame, forecast_date: pd.Timestamp,
                     prev_value: float = None,
                     prev_values: list[float] = None) -> float:
        """
        Generate a single forecast for forecast_date.
        Uses lagged values from macro; for AR terms, uses prev_values history.

        Args:
            prev_value: Most recent prior forecast (backward compat, used for AR(1)).
            prev_values: List of prior forecasts ordered newest-first.
                         prev_values[0] = t-1, prev_values[1] = t-2, etc.
                         If provided, used for all AR(N) terms.
        """
        if self.model is None:
            return np.nan

        # Build AR history: merge prev_values with macro actuals
        target = self.config.target_col
        if prev_values is None and prev_value is not None:
            prev_values = [prev_value]

        features = {}
        for pred in self.config.predictors:
            name = pred.get("name", "")
            lag = pred.get("lag", 0)

            if name.startswith("_ar"):
                ar_col = f"{self.config.key}_{name[1:]}"  # e.g., "oer_ar1", "oer_ar3"
                # Try to get value from prev_values history
                idx = lag - 1  # lag 1 = index 0, lag 3 = index 2
                if prev_values is not None and idx < len(prev_values):
                    features[ar_col] = prev_values[idx]
                else:
                    # Fall back to macro actuals
                    src_date = forecast_date - pd.DateOffset(months=lag)
                    if target in macro.columns and src_date in macro.index:
                        val = macro.loc[src_date, target]
                        if not pd.isna(val):
                            features[ar_col] = float(val)
                            continue
                    # Last resort: last available actual
                    if target in macro.columns:
                        vals = macro[target].dropna()
                        features[ar_col] = float(vals.iloc[-1]) if len(vals) > 0 else np.nan
                    else:
                        features[ar_col] = np.nan
            else:
                # Exogenous: look up lagged value from macro
                lagged_col = f"{name}_lag{lag}"
                src_date = forecast_date - pd.DateOffset(months=lag)
                if name in macro.columns and src_date in macro.index:
                    val = macro.loc[src_date, name]
                    if not pd.isna(val):
                        features[lagged_col] = float(val)
                    else:
                        vals = macro[name].dropna()
                        features[lagged_col] = float(vals.iloc[-1]) if len(vals) > 0 else np.nan
                else:
                    if name in macro.columns:
                        vals = macro[name].dropna()
                        features[lagged_col] = float(vals.iloc[-1]) if len(vals) > 0 else np.nan
                    else:
                        features[lagged_col] = np.nan

        # Handle fallback AR(1) model
        if self._using_fallback:
            ar_col = f"{self.config.key}_ar1"
            if ar_col not in features:
                if prev_values and len(prev_values) > 0:
                    features[ar_col] = prev_values[0]
                elif prev_value is not None:
                    features[ar_col] = prev_value
                else:
                    if target in macro.columns:
                        vals = macro[target].dropna()
                        features[ar_col] = float(vals.iloc[-1]) if len(vals) > 0 else np.nan

        return self.predict_value(features)

    def prediction_interval(self, point_forecast: float,
                            confidence: float = 0.90,
                            n_boot: int = 2000) -> dict:
        """Bootstrap prediction interval from stored training residuals."""
        if self.residuals is None or len(self.residuals) < 10:
            return {"lower": np.nan, "upper": np.nan, "std": np.nan}
        if np.isnan(point_forecast):
            return {"lower": np.nan, "upper": np.nan, "std": np.nan}
        alpha = (1 - confidence) / 2
        resid_vals = self.residuals.dropna().values
        boot = point_forecast + np.random.choice(resid_vals, size=n_boot, replace=True)
        return {
            "lower": float(np.percentile(boot, alpha * 100)),
            "upper": float(np.percentile(boot, (1 - alpha) * 100)),
            "std": float(np.std(boot)),
        }

    def bootstrap_samples(self, point_forecast: float,
                          n_boot: int = 2000,
                          rng: np.random.Generator = None) -> np.ndarray:
        """Return array of bootstrap forecast draws for correlated aggregation."""
        if self.residuals is None or len(self.residuals) < 10 or np.isnan(point_forecast):
            return np.full(n_boot, point_forecast)
        resid_vals = self.residuals.dropna().values
        if rng is not None:
            indices = rng.integers(0, len(resid_vals), size=n_boot)
        else:
            indices = np.random.randint(0, len(resid_vals), size=n_boot)
        return point_forecast + resid_vals[indices]

    def summary(self) -> dict:
        """Return model summary stats."""
        info = {
            "key": self.config.key,
            "label": self.config.label,
            "weight": self.config.weight,
            "group": self.config.group,
            "model_type": self.config.model_type,
            "using_fallback": self._using_fallback,
            "n_fitted": len(self.fitted_values),
            "n_residuals": len(self.residuals),
            "features": self.feature_cols,
        }
        if hasattr(self.model, "rsquared"):
            info["r2"] = self.model.rsquared
        if hasattr(self.model, "params"):
            info["params"] = dict(self.model.params)
        return info
