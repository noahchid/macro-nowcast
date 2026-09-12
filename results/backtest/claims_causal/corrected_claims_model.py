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
FEATURE_VERSION = "claims_calendar_causal_v1"


class ClaimsModel:
    def __init__(self, config: TargetConfig):
        self.config = config
        self.model = None
        self.fitted_values: pd.Series = pd.Series(dtype=float)
        self.residuals: pd.Series = pd.Series(dtype=float)
        self.feature_cols: list = []
        self._using_fallback = False
        self.feature_version = None
        self.last_feature_audit = []
        self.omitted_predictors = []

    @property
    def key(self) -> str:
        return self.config.key

    @property
    def target_col(self) -> str:
        return self.config.key

    @staticmethod
    def calendar_panel(frame):
        panel = frame.copy()
        panel.index = pd.DatetimeIndex(panel.index).normalize()
        if panel.index.tz is not None:
            panel.index = panel.index.tz_localize(None)
        if panel.index.duplicated().any() or (panel.index.dayofweek != 5).any():
            raise ValueError("Claims data must have unique Saturday reference weeks")
        panel = panel.sort_index()
        if not panel.empty:
            panel = panel.reindex(pd.date_range(panel.index.min(), panel.index.max(), freq="W-SAT"))
        return panel.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def next_target_week(frame, as_of=None):
        """Next unreleased reference week from actually supplied claims observations."""
        if frame.empty or "icsa" not in frame:
            return None
        known = pd.to_numeric(frame.icsa, errors="coerce")
        known = known[np.isfinite(known)]
        if as_of is not None:
            cutoff = pd.Timestamp(as_of)
            if cutoff.tzinfo is not None:
                cutoff = cutoff.tz_convert("America/New_York").tz_localize(None)
            known = known.loc[known.index <= cutoff]
        if known.empty:
            return None
        week = pd.Timestamp(known.index.max()).normalize()
        if week.dayofweek != 5:
            raise ValueError("Claims reference week must end Saturday")
        return week + pd.Timedelta(days=7)

    def _specs(self, fallback=False):
        preds = ([{"source": "self", "lag": lag} for lag in (1, 2, 4)]
                 if fallback else self.config.predictors)
        for pred in preds:
            source, name = pred.get("source", ""), pred.get("name", "")
            lag = pred.get("lag", 0)
            if int(lag) != lag or lag < 0:
                raise ValueError("Claims lags must be nonnegative whole weeks")
            lag = int(lag)
            if source == "self":
                # Even old configs cannot put the target in its own moving mean.
                lag = max(1, lag)
                ma = pred.get("transform") == "ma4"
                column = f"{self.key}_4wma" if ma else f"{self.key}_ar{lag}"
                yield column, self.target_col, lag, ma, True
            elif source in ("fred", "daily"):
                # Continued claims T-1 arrives with initial claims T. Daily
                # proxies use a completed prior week on every production day.
                lag = max(lag, 2 if name == "ccsa" else 1)
                yield f"{name}_lag{lag}", name, lag, False, False

    def prepare_features(self, weekly_df: pd.DataFrame) -> pd.DataFrame:
        panel = self.calendar_panel(weekly_df)
        if self.target_col not in panel:
            return pd.DataFrame()
        features = panel[[self.target_col]].copy()
        self.feature_cols, self.omitted_predictors = [], []
        for column, source, lag, ma, _ in self._specs():
            if source not in panel:
                self.omitted_predictors.append(source)
                continue
            values = panel[source].shift(lag)
            features[column] = values.rolling(4, min_periods=4).mean() if ma else values
            self.feature_cols.append(column)
        return features.dropna()

    def fit(self, weekly_df: pd.DataFrame, train_end: str) -> bool:
        self.model = None
        self.feature_version = None
        self.fitted_values = pd.Series(dtype=float)
        self.residuals = pd.Series(dtype=float)
        self.feature_cols = []
        self._using_fallback = False
        df = self.prepare_features(weekly_df)
        if df.empty or len(self.feature_cols) == 0:
            return self._fit_fallback(weekly_df, train_end)
        ar_prefix = f"{self.config.key}_ar"
        external_cols = [c for c in self.feature_cols
                         if not c.startswith(ar_prefix) and c != f"{self.config.key}_4wma"]
        if self.config.model_type == "multivariate" and len(external_cols) == 0:
            return self._fit_fallback(weekly_df, train_end)
        target = self.target_col
        tr = df.loc[pd.Timestamp(self.config.train_start):pd.Timestamp(train_end)]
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
        train_fitted = self.fitted_values.reindex(tr.index)
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()
        self.feature_version = FEATURE_VERSION
        return True

    def _fit_fallback(self, weekly_df: pd.DataFrame, train_end: str) -> bool:
        target = self.target_col
        if target not in weekly_df.columns:
            return False
        df = self.calendar_panel(weekly_df)[[target]].copy()
        ar_cols = []
        for lag in [1, 2, 4]:
            col = f"{self.config.key}_ar{lag}"
            df[col] = df[target].shift(lag)
            ar_cols.append(col)
        df = df.dropna()
        tr = df.loc[pd.Timestamp(self.config.train_start):pd.Timestamp(train_end)]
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
        train_fitted = self.fitted_values.reindex(tr.index)
        train_actual = df.loc[train_fitted.index, target]
        self.residuals = (train_actual - train_fitted).dropna()
        self.feature_version = FEATURE_VERSION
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

    def _forecast_step(self, panel, week, predicted_weeks):
        features = {}
        for column, source, lag, ma, is_self in self._specs(self._using_fallback):
            if column not in self.feature_cols:
                continue
            expected = week - pd.Timedelta(weeks=lag)
            periods = pd.date_range(end=expected, periods=4 if ma else 1, freq="W-SAT")
            values = panel[source].reindex(periods) if source in panel else pd.Series(np.nan, index=periods)
            used, status = list(periods), "exact"
            if not is_self and values.isna().any() and source in panel:
                available = panel.loc[:expected, source].dropna()
                if len(available) and (expected-available.index[-1]).days <= 42:
                    values = available.tail(1)
                    used, status = list(values.index), "projected_carry"
            finite = np.isfinite(values).all()
            value = float(values.mean()) if finite else np.nan
            if not finite:
                status = "missing"
            elif is_self and any(period in predicted_weeks for period in used):
                status = "recursive_forecast"
            features[column] = value
            self.last_feature_audit.append({"target_week": str(week.date()), "feature": column,
                "expected_week": str(expected.date()), "used_weeks": [str(p.date()) for p in used],
                "status": status, "value": value if np.isfinite(value) else None})
        return self.predict_value(features)

    def forecast_one(self, weekly_df: pd.DataFrame, forecast_date: pd.Timestamp,
                     prev_values: list = None) -> float:
        """Forecast an explicit Saturday, recursively bridging unreleased weeks.

        Caller supplies release-available inputs. Targets at/after the requested
        week are never read. Self lags never compress gaps; external predictors
        may be held for at most six weeks for a multi-step projection.
        """
        self.last_feature_audit = []
        if self.model is None:
            return np.nan
        week = pd.Timestamp(forecast_date).normalize()
        if week.dayofweek != 5:
            raise ValueError("Claims forecast target must be a Saturday reference week")
        panel = self.calendar_panel(weekly_df)
        if self.target_col not in panel:
            return np.nan
        panel.loc[panel.index >= week, self.target_col] = np.nan
        actuals = panel.loc[panel.index < week, self.target_col].dropna()
        if actuals.empty:
            return np.nan
        actual_last = actuals.index.max()
        steps = (week-actual_last).days//7
        if not 1 <= steps <= 6:
            self.last_feature_audit.append({"status": "unsupported_horizon", "steps": steps})
            return np.nan
        previous = prev_values or []
        if len(previous) > 6:
            raise ValueError("At most six prior forecasts may be supplied")
        predicted_weeks = set()
        for i, value in enumerate(previous):
            date = week-pd.Timedelta(weeks=i+1)
            if not np.isfinite(value):
                raise ValueError("Prior claims forecasts must be finite")
            if date <= actual_last:
                if date not in actuals.index or value != actuals.loc[date]:
                    raise ValueError("Prior forecasts cannot overwrite observed claims history")
                continue
            panel.loc[date, self.target_col] = value
            predicted_weeks.add(date)
        panel = panel.sort_index()
        known = panel.loc[panel.index < week, self.target_col].dropna()
        if known.empty:
            return np.nan
        steps = (week-known.index.max()).days//7
        if not 1 <= steps <= 6:
            self.last_feature_audit.append({"status": "unsupported_horizon", "steps": steps})
            return np.nan
        for target in pd.date_range(known.index.max()+pd.Timedelta(days=7), week, freq="W-SAT"):
            forecast = self._forecast_step(panel, target, predicted_weeks)
            if not np.isfinite(forecast):
                return np.nan
            panel.loc[target, self.target_col] = forecast
            panel = panel.sort_index()
            predicted_weeks.add(target)
        return float(forecast)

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
                "n_residuals": len(self.residuals), "features": self.feature_cols,
                "feature_version": getattr(self, "feature_version", None),
                "omitted_predictors": getattr(self, "omitted_predictors", [])}
        if hasattr(self.model, "rsquared"):
            info["r2"] = self.model.rsquared
        return info
