"""
item_model.py — Generic CPI Item Forecasting Model
====================================================
Each CPI item gets one ItemModel instance, configured from YAML.
Supports univariate (sklearn), multivariate (statsmodels OLS+HAC), and AR(1) models.
"""

from dataclasses import dataclass, field
import hashlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from inflation.data.calendar import CALENDAR_POLICY, monthly_frame, month_start, lookup

# Exogenous predictors may be carried at most this many months (labor uses 3 too).
MAX_CARRY_MONTHS = 3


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
        self.omitted_predictors: list[str] = []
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

        macro = monthly_frame(macro)
        feature_df = macro[[target]].copy()
        predictor_cols = []
        omitted = []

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
                    # Recorded: the fitted specification then differs from config.
                    omitted.append(name)
                    continue
                lagged_col = f"{name}_lag{lag}"
                feature_df[lagged_col] = macro[name].shift(lag)
                predictor_cols.append(lagged_col)

        self.feature_cols = predictor_cols
        self.omitted_predictors = omitted
        return feature_df.dropna()

    def fit(self, macro: pd.DataFrame, train_end: str, train_start: str = None) -> bool:
        """
        Fit the model on training data (up to train_end).
        Returns True if fitting succeeded.
        """
        self.feature_calendar_policy = CALENDAR_POLICY
        self.training_bounds = {'requested_start':train_start, 'requested_end':str(train_end),
                                'actual_start':None, 'actual_end':None, 'n_observations':0}
        # A failed refit must not retain an older fitted model or residual window.
        self.model = None
        self.residuals = pd.Series(dtype=float)
        self.fitted_values = pd.Series(dtype=float)
        df = self.prepare_features(macro, train_end)
        if df.empty or len(self.feature_cols) == 0:
            return self._fit_fallback(macro, train_end, train_start)

        target = self.config.target_col
        tr = df[df.index <= train_end]
        if train_start is not None:
            tr = tr[tr.index >= train_start]

        if len(tr) < 24:
            return self._fit_fallback(macro, train_end, train_start)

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
            return self._fit_fallback(macro, train_end, train_start)

        # Store training residuals for bootstrap prediction intervals
        train_fitted = self.fitted_values.reindex(tr.index)
        self.training_bounds = {'requested_start':train_start, 'requested_end':str(train_end),
                                'actual_start':str(tr.index.min().date()),
                                'actual_end':str(tr.index.max().date()), 'n_observations':len(tr),
                                'training_data_sha256':hashlib.sha256(tr.to_csv().encode()).hexdigest()}
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()

        return True

    def _fit_fallback(self, macro: pd.DataFrame, train_end: str, train_start: str = None) -> bool:
        """Fit a simple AR(1) as fallback."""
        self.model = None
        self.residuals = pd.Series(dtype=float)
        self.fitted_values = pd.Series(dtype=float)
        target = self.config.target_col
        if target not in macro.columns:
            return False

        macro = monthly_frame(macro)
        df = macro[[target]].copy()
        ar_col = f"{self.config.key}_ar1"
        df[ar_col] = df[target].shift(1)
        df = df.dropna()
        tr = df[df.index <= train_end]
        if train_start is not None:
            tr = tr[tr.index >= train_start]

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
        train_fitted = self.fitted_values.reindex(tr.index)
        self.training_bounds = {'requested_start':train_start, 'requested_end':str(train_end),
                                'actual_start':str(tr.index.min().date()),
                                'actual_end':str(tr.index.max().date()), 'n_observations':len(tr),
                                'training_data_sha256':hashlib.sha256(tr.to_csv().encode()).hexdigest()}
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

    def forecast_features(self, macro, forecast_date, history=None):
        """Resolve feature source months explicitly and retain their provenance."""
        macro = monthly_frame(macro)
        forecast_date = month_start(forecast_date)
        specs = ([{'name':'_ar1', 'lag':1}] if self._using_fallback else self.config.predictors)
        features, provenance = {}, {}
        for pred in specs:
            name, lag = pred.get('name',''), int(pred.get('lag',0))
            if lag < 0 or (name.startswith('_ar') and lag < 1):
                raise ValueError('Invalid calendar feature lag')
            ar = name.startswith('_ar')
            col = f'{self.key}_{name[1:]}' if ar else f'{name}_lag{lag}'
            source = self.target_col if ar else name
            value, detail = lookup(macro, source, forecast_date-pd.DateOffset(months=lag),
                                   history=history if ar else None, carry=not ar,
                                   max_months=None if ar else int(pred.get('max_carry_months', MAX_CARRY_MONTHS)))
            features[col], provenance[col] = value, detail
        self.last_feature_provenance = provenance
        return features

    def forecast_one(self, macro: pd.DataFrame, forecast_date: pd.Timestamp,
                     prev_value: float = None, prev_values: list[float] = None,
                     history: dict = None) -> float:
        """Forecast with dated recursive values. Legacy lists mean consecutive months.

        Missing calendar months are never compressed into a shorter AR history.
        """
        if self.model is None:
            return np.nan
        forecast_date = month_start(forecast_date)
        if history is None:
            values = prev_values if prev_values is not None else ([] if prev_value is None else [prev_value])
            history = {forecast_date-pd.DateOffset(months=i+1):v for i,v in enumerate(values)}
        return self.predict_value(self.forecast_features(macro, forecast_date, history))

    def prediction_interval(self, point_forecast: float,
                            confidence: float = 0.90,
                            n_boot: int = 2000,
                            rng: np.random.Generator = None) -> dict:
        """Bootstrap prediction interval from stored training residuals."""
        if self.residuals is None or len(self.residuals) < 10:
            return {"lower": np.nan, "upper": np.nan, "std": np.nan}
        if np.isnan(point_forecast):
            return {"lower": np.nan, "upper": np.nan, "std": np.nan}
        alpha = (1 - confidence) / 2
        resid_vals = self.residuals.dropna().values
        rng = rng if rng is not None else np.random.default_rng()
        boot = point_forecast + rng.choice(resid_vals, size=n_boot, replace=True)
        return {
            "lower": float(np.percentile(boot, alpha * 100)),
            "upper": float(np.percentile(boot, (1 - alpha) * 100)),
            "std": float(np.std(boot)),
        }

    def bootstrap_samples(self, point_forecast: float,
                          n_boot: int = 2000,
                          rng: np.random.Generator = None) -> np.ndarray:
        """Independent bootstrap draws of this item for aggregation."""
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
            "omitted_predictors": list(getattr(self, "omitted_predictors", [])),
            "training_bounds": getattr(self, "training_bounds", {}),
            "model_version": getattr(self, "model_version", None),
            "training_policy_id": getattr(self, "training_policy_id", None),
            "feature_calendar_policy": getattr(self, "feature_calendar_policy", "legacy_positional"),
        }
        if hasattr(self.model, "rsquared"):
            info["r2"] = self.model.rsquared
        if hasattr(self.model, "params"):
            info["params"] = dict(self.model.params)
        return info
