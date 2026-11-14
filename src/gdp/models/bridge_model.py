"""
bridge_model.py — GDP Component Bridge Equations
==================================================
Each GDP component gets one BridgeModel instance, configured from YAML.
Supports multivariate (statsmodels OLS+HAC) and AR(1)-only models.

Adapted from fed-inflation-forecast's item_model.py for quarterly GDP targets.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class ComponentConfig:
    """Configuration for a single GDP component model."""
    key: str
    label: str
    bea_line: int
    weight: float
    group: str
    model_type: str  # "multivariate" | "ar1_only"
    predictors: list = field(default_factory=list)
    # True for components measured as pp contributions to GDP growth
    # (inventories, net exports) — these enter the headline additively
    # rather than as weight * growth.
    is_contribution: bool = False
    release_fallback_predictors: list = field(default_factory=list)

    @classmethod
    def from_yaml(cls, key: str, d: dict) -> "ComponentConfig":
        model_spec = d.get("model", {})
        return cls(
            key=key,
            label=d.get("label", key),
            bea_line=d.get("bea_line", 0),
            weight=d.get("weight", 0.0),
            group=d.get("group", ""),
            model_type=model_spec.get("type", "ar1_only"),
            predictors=model_spec.get("predictors", []),
            is_contribution=(d.get("units") == "contribution"),
            release_fallback_predictors=model_spec.get("release_fallback_predictors", []),
        )


class BridgeModel:
    """
    Bridge equation model for a single GDP component.

    Fits: y_q ~ const + X1_q + ... + Xn_q + AR(1)
    where y_q is the quarterly growth rate and X_q are quarterly-averaged
    monthly indicators.

    Uses OLS with HAC (Newey-West) standard errors.
    """

    def __init__(self, config: ComponentConfig, exclude_quarters: list[str] = None,
                 bootstrap_excludes_covid: bool = False):
        self.config = config
        self._bootstrap_excludes_covid = bootstrap_excludes_covid
        self.model = None
        self.fitted_values: pd.Series = pd.Series(dtype=float)
        self.residuals: pd.Series = pd.Series(dtype=float)
        self.residuals_clean: pd.Series = pd.Series(dtype=float)  # sans excluded quarters
        self.feature_cols: list = []
        self._using_fallback = False
        self.release_fallback_model = None
        self.last_release_fallback = False
        self._exclude_quarters = [pd.Timestamp(q) for q in (exclude_quarters or [])]

    @property
    def key(self) -> str:
        return self.config.key

    @property
    def target_col(self) -> str:
        return f"{self.config.key}_growth"

    def _filter_residuals(self) -> None:
        """Create a clean residuals series excluding COVID/outlier quarters.

        self.residuals keeps ALL residuals (including COVID) for bootstrap intervals.
        self.residuals_clean excludes COVID for MSE computation only.
        """
        if self._exclude_quarters and len(self.residuals) > 0:
            mask = ~self.residuals.index.isin(self._exclude_quarters)
            self.residuals_clean = self.residuals[mask]
        else:
            self.residuals_clean = self.residuals.copy()

    @staticmethod
    def _calendar_panel(quarterly_df):
        """Quarter labels are calendar periods, never positions among finite rows."""
        from gdp.data.source_contracts import canonicalize_columns
        panel = canonicalize_columns(quarterly_df)
        panel.index = pd.DatetimeIndex(panel.index).to_period("Q").to_timestamp()
        if panel.index.duplicated().any():
            raise ValueError("Duplicate GDP quarter labels")
        panel = panel.sort_index()
        if not panel.empty:
            panel = panel.reindex(pd.date_range(panel.index.min(), panel.index.max(), freq="QS"))
        return panel

    @staticmethod
    def _source_column(panel, pred):
        name, transform = pred.get("name", ""), pred.get("transform", "level")
        from gdp.data.source_contracts import ALIASES
        name = ALIASES.get(name, name)
        candidates = [f"{name}_{transform}" if transform != "level" else name,
                      name, f"{name}_mom"]
        return next((column for column in candidates if column in panel), None)

    def prepare_features(self, quarterly_df: pd.DataFrame) -> pd.DataFrame:
        """Build training features on a complete calendar-quarter index."""
        panel = self._calendar_panel(quarterly_df)
        target = self.target_col
        if target not in panel:
            return pd.DataFrame()
        feature_df = panel[[target]].copy()
        predictor_cols = []
        for pred in self.config.predictors:
            name, lag = pred.get("name", ""), pred.get("lag", 0)
            if lag < 0 or int(lag) != lag:
                raise ValueError("GDP predictor lags must be nonnegative whole quarters")
            source = target if name.startswith("_ar") else self._source_column(panel, pred)
            if source is None:
                continue
            column = f"{self.config.key}_{name[1:]}" if name.startswith("_ar") else f"{name}_lag{lag}"
            feature_df[column] = panel[source].shift(lag)
            predictor_cols.append(column)
        self.feature_cols = predictor_cols
        return feature_df.replace([np.inf, -np.inf], np.nan).dropna()

    def fit(self, quarterly_df: pd.DataFrame, train_end: str) -> bool:
        """
        Fit the model on training data (up to train_end).
        Returns True if fitting succeeded.
        """
        self.release_fallback_model = None
        self.last_release_fallback = False
        backup_predictors = getattr(self.config, "release_fallback_predictors", [])
        if backup_predictors:
            backup_config = replace(self.config, predictors=backup_predictors,
                                    release_fallback_predictors=[])
            backup = BridgeModel(backup_config, exclude_quarters=self._exclude_quarters,
                                 bootstrap_excludes_covid=getattr(self, "_bootstrap_excludes_covid", False))
            if backup.fit(quarterly_df, train_end):
                self.release_fallback_model = backup
        df = self.prepare_features(quarterly_df)
        if df.empty or len(self.feature_cols) == 0:
            return self._fit_fallback(quarterly_df, train_end)

        # For multivariate models, require at least one non-AR external predictor
        if self.config.model_type == "multivariate":
            ar_cols = {f"{self.config.key}_ar1"}
            external_cols = [c for c in self.feature_cols if c not in ar_cols]
            if len(external_cols) == 0:
                return self._fit_fallback(quarterly_df, train_end)

        target = self.target_col
        tr = df[df.index <= train_end]

        if len(tr) < 12:  # Need at least 12 quarterly observations
            return self._fit_fallback(quarterly_df, train_end)

        y_train = tr[target]
        X_train = tr[self.feature_cols]

        try:
            X_const = sm.add_constant(X_train)
            ols = sm.OLS(y_train, X_const).fit(
                cov_type="HAC", cov_kwds={"maxlags": 4}
            )
            self.model = ols
            X_full = sm.add_constant(df[self.feature_cols])
            self.fitted_values = pd.Series(
                ols.predict(X_full), index=df.index,
                name=f"{self.config.key}_fit",
            )
            self._using_fallback = False
        except Exception as e:
            print(f"  WARN: Failed to fit {self.config.key}: {e}")
            return self._fit_fallback(quarterly_df, train_end)

        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()
        self._filter_residuals()
        return True

    def _fit_fallback(self, quarterly_df: pd.DataFrame, train_end: str) -> bool:
        """Fit a simple AR(1) as fallback."""
        target = self.target_col
        if target not in quarterly_df.columns:
            return False

        df = self._calendar_panel(quarterly_df)[[target]].copy()
        ar_col = f"{self.config.key}_ar1"
        df[ar_col] = df[target].shift(1)
        df = df.dropna()
        tr = df[df.index <= train_end]

        if len(tr) < 8:
            return False

        try:
            X = sm.add_constant(tr[[ar_col]])
            ols = sm.OLS(tr[target], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            self.model = ols
            self.feature_cols = [ar_col]
            X_full = sm.add_constant(df[[ar_col]])
            self.fitted_values = pd.Series(
                ols.predict(X_full), index=df.index,
                name=f"{self.config.key}_fit",
            )
            self._using_fallback = True
        except Exception:
            return False

        train_fitted = self.fitted_values[self.fitted_values.index <= train_end]
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()
        self._filter_residuals()
        return True

    def predict_value(self, features: dict) -> float:
        """Predict a single value given a dict of feature values."""
        if self.model is None:
            return np.nan

        row = {"const": 1.0}
        for c in self.feature_cols:
            row[c] = features.get(c, np.nan)
        X = pd.DataFrame([row])
        if X.isna().any().any():
            return np.nan
        return float(self.model.predict(X)[0])

    def forecast_one(
        self,
        quarterly_df: pd.DataFrame,
        forecast_date: pd.Timestamp,
        prev_values: list = None,
    ) -> float:
        """Resolve expected quarters, with at most one explicit carry for ragged data.

        Direct quarterly-release predictors never carry. Other features may carry
        one quarter by default; per-predictor max_carry_quarters overrides this.
        Calendar alignment does not establish historical publication availability.
        """
        self.last_release_fallback = False
        self.last_feature_audit = []
        self.last_features = {}
        self.last_feature_predictors = {}
        self.last_model_kind = "ar_fallback" if self._using_fallback else "main"
        if self.model is None:
            return np.nan
        panel = self._calendar_panel(quarterly_df)
        quarter = pd.Timestamp(forecast_date).to_period("Q")
        previous = prev_values or []
        predictors = ([{"name": "_ar1", "lag": 1}] if self._using_fallback
                      else self.config.predictors)
        features = {}
        feature_predictors = {}
        for pred in predictors:
            name, lag = pred.get("name", ""), pred.get("lag", 0)
            if lag < 0 or int(lag) != lag:
                raise ValueError("GDP predictor lags must be nonnegative whole quarters")
            is_ar = name.startswith("_ar")
            expected = (quarter - lag).start_time
            source = self.target_col if is_ar else self._source_column(panel, pred)
            column = f"{self.config.key}_{name[1:]}" if is_ar else f"{name}_lag{lag}"
            max_carry = 0 if pred.get("source") == "quarterly_release" else pred.get("max_carry_quarters", 1)
            if max_carry < 0 or int(max_carry) != max_carry:
                raise ValueError("GDP carry limits must be nonnegative whole quarters")
            value, used, status = np.nan, None, "missing"
            if is_ar and lag >= 1 and lag <= len(previous):
                value, used, status = previous[lag-1], expected, "provided_previous_forecast"
            elif source in panel:
                for age in range(max_carry+1):
                    candidate = (quarter-lag-age).start_time
                    if candidate in panel.index and np.isfinite(panel.loc[candidate, source]):
                        value, used = float(panel.loc[candidate, source]), candidate
                        status = "exact" if age == 0 else "carried"
                        break
            features[column] = value
            feature_predictors[column] = name
            self.last_feature_audit.append({"feature": column, "source": source,
                "expected_quarter": str(expected.date()),
                "used_quarter": str(used.date()) if used is not None else None,
                "status": status, "max_carry_quarters": max_carry})
            backup = getattr(self, "release_fallback_model", None)
            if (pred.get("source") == "quarterly_release" or pred.get("freq") == "quarterly") and not np.isfinite(value) and backup is not None:
                self.last_release_fallback = True
                result = backup.forecast_one(panel, forecast_date, prev_values=prev_values)
                self.last_feature_audit.extend(getattr(backup, "last_feature_audit", []))
                self.last_features = dict(getattr(backup, "last_features", {}))
                self.last_feature_predictors = dict(getattr(backup, "last_feature_predictors", {}))
                self.last_model_kind = "release_fallback"
                self._state_coefficients = backup.coefficients()
                return result
        self._state_coefficients = None
        self.last_features = dict(features)
        self.last_feature_predictors = dict(feature_predictors)
        return self.predict_value(features)

    def coefficients(self) -> dict:
        """Regression coefficients ({"const": b0, feature col: bj}) behind the last forecast."""
        if getattr(self, "last_model_kind", "main") == "release_fallback":
            stored = getattr(self, "_state_coefficients", None)
            if stored is not None:
                return dict(stored)
        if self.model is None:
            return {}
        return {str(k): float(v) for k, v in self.model.params.items()}

    def bootstrap_samples(
        self, point_forecast: float, n_boot: int = 2000,
        rng: np.random.Generator = None,
    ) -> np.ndarray:
        """Return array of bootstrap forecast draws."""
        if getattr(self, "last_release_fallback", False):
            backup = getattr(self, "release_fallback_model", None)
            if backup is not None:
                return backup.bootstrap_samples(point_forecast, n_boot=n_boot, rng=rng)
        if self.residuals is None or len(self.residuals) < 5 or np.isnan(point_forecast):
            return np.full(n_boot, point_forecast)
        # COVID treatment (F3): default keeps COVID residuals (wider, better-covered
        # intervals). Flag swaps to the COVID-excluded set if explicitly enabled.
        # getattr default keeps models pickled before this flag existed loadable.
        source = (self.residuals_clean
                  if getattr(self, "_bootstrap_excludes_covid", False)
                  and len(self.residuals_clean) >= 5
                  else self.residuals)
        resid_vals = source.dropna().values
        if rng is not None:
            indices = rng.integers(0, len(resid_vals), size=n_boot)
        else:
            indices = np.random.randint(0, len(resid_vals), size=n_boot)
        return point_forecast + resid_vals[indices]

    def summary(self) -> dict:
        info = {
            "key": self.config.key,
            "label": self.config.label,
            "weight": self.config.weight,
            "group": self.config.group,
            "model_type": self.config.model_type,
            "using_fallback": self._using_fallback,
            "n_residuals": len(self.residuals),
            "features": self.feature_cols,
        }
        if hasattr(self.model, "rsquared"):
            info["r2"] = self.model.rsquared
        return info
