"""
kalman_dfm.py — Kalman Filter Dynamic Factor Model for GDP Nowcasting
======================================================================
Uses statsmodels DynamicFactorMQ to estimate latent factors from a mixed-
frequency panel of monthly indicators + quarterly GDP growth. Handles
ragged-edge data natively and produces analytical prediction intervals.
"""

import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ


# Default indicator columns used by the Kalman DFM
DEFAULT_INDICATORS = [
    "retail_sales_mom",
    "personal_income_mom",
    "consumer_confidence",
    "consumer_credit_mom",
    "nonfarm_payrolls_mom",
    "unemployment_rate",
    "jolts_openings_mom",
    "industrial_production_mom",
    "capacity_utilization",
    "durable_goods_orders_mom",
    "housing_starts_mom",
    "building_permits_mom",
    "trade_balance_mom",
    "mfg_inventories_mom",
    "construction_spending_mom",
    "cpi_mom",
]


class KalmanDFM:
    """
    Kalman filter dynamic factor model for GDP nowcasting.

    Wraps statsmodels DynamicFactorMQ:
      - Monthly indicators enter at monthly frequency
      - GDP growth enters at quarterly frequency (NaN for non-quarter months)
      - EM algorithm estimates factor loadings and dynamics
      - Kalman filter/smoother produces nowcast + analytical CI
    """

    def __init__(
        self,
        n_factors: int = 2,
        factor_orders: int = 2,
        indicator_cols: list[str] = None,
        exclude_quarters: list[str] = None,
    ):
        self.n_factors = n_factors
        self.factor_orders = factor_orders
        self.indicator_cols = indicator_cols or DEFAULT_INDICATORS
        self._exclude_quarters = [pd.Timestamp(q) for q in (exclude_quarters or [])]

        self.model = None
        self.results = None
        self._converged = False
        self._gdp_col = "gdp_growth"
        self.fit_diagnostics = {}
        self.prediction_diagnostics = {}
        self._last_distribution = None
        self._prediction_attempted = False

    def fit(
        self,
        monthly_panel: pd.DataFrame,
        quarterly_gdp: pd.Series,
        em_maxiter: int = 500,
    ) -> bool:
        """
        Fit the DFM on monthly indicators + quarterly GDP.

        Args:
            monthly_panel: Monthly indicators (DatetimeIndex, monthly freq).
            quarterly_gdp: Quarterly GDP growth (DatetimeIndex, quarterly freq).
            em_maxiter: Max EM iterations for parameter estimation.

        Returns:
            True for a finite fitted result, False if all specifications fail.
            Convergence and numerical warnings are reported in fit_diagnostics.
        """
        self.model = self.results = None
        self._converged = False
        self._last_distribution = None
        self._prediction_attempted = False
        self.fit_diagnostics = {"status": "unfitted", "attempts": []}
        self.prediction_diagnostics = {}
        # Select available indicator columns
        available = [c for c in self.indicator_cols if c in monthly_panel.columns]
        if len(available) < 5:
            self.fit_diagnostics["status"] = "insufficient_indicators"
            print(f"  WARN: KalmanDFM — only {len(available)} indicators available, need ≥5")
            return False

        # Build monthly-frequency endog with selected indicators
        endog_monthly = monthly_panel[available].copy()

        # Normalize before filling so the limit counts calendar months. Keep
        # interior missing months: the state transition still advances there.
        endog_monthly.index = pd.DatetimeIndex(endog_monthly.index).to_period("M").to_timestamp()
        if endog_monthly.index.duplicated().any():
            self.fit_diagnostics["status"] = "duplicate_monthly_periods"
            return False
        endog_monthly = endog_monthly.sort_index().asfreq("MS").ffill(limit=2)

        # Build quarterly GDP as separate quarterly-frequency Series
        # DynamicFactorMQ.construct_endog merges them at monthly freq internally
        gdp_q = quarterly_gdp.copy()
        gdp_q.name = self._gdp_col
        if not hasattr(gdp_q.index, "freq") or gdp_q.index.freq is None:
            gdp_q = gdp_q.asfreq("QS")
        # Convert to DataFrame for DynamicFactorMQ
        endog_quarterly = gdp_q.to_frame()

        # Trim only empty edges; dropping interior rows destroys monthly freq.
        observed = endog_monthly.notna().any(axis=1)
        if observed.any():
            observed_dates = endog_monthly.index[observed]
            endog_monthly = endog_monthly.loc[observed_dates[0]:observed_dates[-1]]
        else:
            endog_monthly = endog_monthly.iloc[:0]

        if len(endog_monthly) < 60:  # Need ~5 years minimum
            self.fit_diagnostics["status"] = "insufficient_monthly_history"
            print(f"  WARN: KalmanDFM — only {len(endog_monthly)} observations, need ≥60")
            return False

        # Fit DynamicFactorMQ with a stability retry ladder. The MLE step in
        # DynamicFactorMQ occasionally throws "array must not contain infs or NaNs"
        # on otherwise-healthy windows (numerical degeneracy). Rather than drop the
        # quarter to the weaker fallback model, retry with progressively simpler,
        # more stable specs — each is a valid (slightly less flexible) DFM.
        n_components = min(self.n_factors, len(available))
        ladder = [
            dict(factor_orders=self.factor_orders, idiosyncratic_ar1=True),   # baseline
            dict(factor_orders=self.factor_orders, idiosyncratic_ar1=False),  # simpler idiosyncratic
            dict(factor_orders=1, idiosyncratic_ar1=True),                    # shorter factor AR
            dict(factor_orders=1, idiosyncratic_ar1=False),                   # both
        ]
        last_err = None
        for i, spec in enumerate(ladder):
            probe_values = None
            try:
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always")
                    self.model = DynamicFactorMQ(
                        endog=endog_monthly,
                        endog_quarterly=endog_quarterly,
                        factors=n_components,
                        factor_orders=spec["factor_orders"],
                        idiosyncratic_ar1=spec["idiosyncratic_ar1"],
                        standardize=True,
                    )
                    self.results = self.model.fit(
                        disp=False, maxiter=em_maxiter, em_initialization=True,
                    )
                if not np.isfinite(np.asarray(self.results.params)).all() or not np.isfinite(self.results.llf):
                    raise ValueError("Nonfinite fitted parameters or likelihood")
                # A finite EM likelihood can still accompany an explosive
                # estimated initial state. Validate the fitted distribution
                # before accepting this specification, using the same GDP
                # sanity bound as prediction (no held-out outcomes involved).
                probe = self.results.get_forecast(steps=3)
                probe_point = np.asarray(probe.predicted_mean[self._gdp_col], dtype=float)
                probe_se = np.asarray(probe.se_mean[self._gdp_col], dtype=float)
                probe_values = [float(v) if np.isfinite(v) else None for v in probe_point]
                if (not np.isfinite(probe_point).all() or
                        (np.abs(probe_point) > self._SANE_BOUND).any() or
                        not np.isfinite(probe_se).all() or (probe_se < 0).any()):
                    raise ValueError("Invalid fitted GDP forecast distribution")
                messages = [str(w.message) for w in recorded]
                self._converged = not any("maximum number of iterations" in message or "Log-likelihood decreased" in message for message in messages)
                self._fit_spec = spec
                self._fitted_indicators = available
                self._training_gdp = gdp_q.copy()
                self._training_start = endog_monthly.index.min()
                self.fit_diagnostics.update(status="fitted", converged=bool(self._converged),
                    selected_spec=dict(spec), monthly_start=str(endog_monthly.index.min().date()),
                    monthly_end=str(endog_monthly.index.max().date()),
                    quarterly_end=str(gdp_q.dropna().index.max().date()) if len(gdp_q.dropna()) else None,
                    warnings=messages)
                self.fit_diagnostics["attempts"].append({"spec": dict(spec), "status": "fitted"})
                if i > 0:
                    print(f"  KalmanDFM: baseline failed, fit via fallback spec {i} {spec}")
                return True
            except Exception as e:
                last_err = e
                self.fit_diagnostics["attempts"].append({"spec": dict(spec), "status": "failed", "reason": type(e).__name__+": "+str(e), "forecast_probe": probe_values})
                self.model = self.results = None
                continue

        print(f"  WARN: KalmanDFM fit failed after {len(ladder)} specs: {last_err}")
        self._converged = False
        self.fit_diagnostics["status"] = "fit_failed"
        return False

    def _distribution(self, monthly_panel=None, target_quarter=None):
        """Filter with the fitted mixed-frequency contract and EM initial state."""
        self._last_distribution = None
        self._prediction_attempted = True
        self.prediction_diagnostics = {"status": "unavailable"}
        if self.results is None:
            self.prediction_diagnostics["reason"] = "unfitted_model"
            return None
        try:
            results = self.results
            if target_quarter is not None:
                quarter = pd.Timestamp(target_quarter).to_period("Q")
            elif monthly_panel is not None and not monthly_panel.empty:
                quarter = pd.Timestamp(monthly_panel.index.max()).to_period("Q")
            else:
                quarter = self.results.model._index[-1].asfreq("Q")
            month = quarter.asfreq("M", "end")
            self.prediction_diagnostics["target_quarter"] = str(quarter)
            self.prediction_diagnostics["prediction_period"] = str(month)
            if monthly_panel is not None:
                if monthly_panel.empty:
                    raise ValueError("Empty monthly prediction panel")
                if not hasattr(self, "_training_gdp") or not hasattr(self, "_fitted_indicators"):
                    raise ValueError("Legacy Kalman bundle lacks fitted input history; refit required")
                panel = monthly_panel.copy()
                panel.index = pd.DatetimeIndex(panel.index).to_period("M").to_timestamp()
                if panel.index.duplicated().any():
                    raise ValueError("Duplicate monthly prediction periods")
                panel = panel.sort_index().loc[self._training_start:month.to_timestamp()]
                if panel.empty or panel.index.min() != self._training_start:
                    raise ValueError("Prediction panel must retain the fitted history start")
                panel = panel.reindex(columns=self._fitted_indicators).asfreq("MS").ffill(limit=2)
                known = self._training_gdp[self._training_gdp.index.to_period("Q") < quarter].copy()
                known.index = known.index.to_period("Q").asfreq("M", "end").to_timestamp()
                panel[self._gdp_col] = known.reindex(panel.index)
                self.prediction_diagnostics["latest_monthly_period"] = str(panel.index[-1].to_period("M"))
                self.prediction_diagnostics["known_gdp_observations"] = int(panel[self._gdp_col].notna().sum())
                # Without k_endog_monthly, statsmodels clones GDP as monthly.
                # Without copy_initialization, EM-estimated initial state is lost;
                # early samples can then produce enormous spurious GDP states.
                try:
                    results = self.results.apply(endog=panel,
                        k_endog_monthly=len(self._fitted_indicators),
                        copy_initialization=True, retain_standardization=True)
                except Exception as exc:
                    self.prediction_diagnostics["reason"] = "apply_failed: "+type(exc).__name__+": "+str(exc)
                    return None
            information_set = "filtered" if monthly_panel is not None else "predicted"
            pred = results.get_prediction(start=str(month), end=str(month), information_set=information_set)
            point = float(pred.predicted_mean[self._gdp_col].iloc[-1])
            se = float(pred.se_mean[self._gdp_col].iloc[-1])
            if not np.isfinite(point) or abs(point) > self._SANE_BOUND:
                self.prediction_diagnostics["reason"] = "nonfinite_or_out_of_range_prediction"
                self.prediction_diagnostics["raw_point"] = point if np.isfinite(point) else None
                return None
            if not np.isfinite(se) or se < 0:
                self.prediction_diagnostics["reason"] = "invalid_prediction_variance"
                return None
            self._last_distribution = {"point": point, "se": se, "target_quarter": str(quarter)}
            self.prediction_diagnostics.update(status="ok", point=point, standard_error=se)
            return self._last_distribution
        except Exception as exc:
            self.prediction_diagnostics["reason"] = type(exc).__name__+": "+str(exc)
            return None

    def predict(self, monthly_panel: pd.DataFrame = None, target_quarter=None) -> float:
        """Forecast GDP for the requested quarter end; never substitute stale results.

        With no panel, an explicit request evaluates the fitted training results.
        Failed application of a supplied panel returns NaN with diagnostics.
        """
        distribution = self._distribution(monthly_panel, target_quarter)
        return distribution["point"] if distribution is not None else np.nan

    _SANE_BOUND = 50.0

    @classmethod
    def _sane(cls, value):
        return float(value) if value is not None and np.isfinite(value) and abs(value) <= cls._SANE_BOUND else np.nan

    def nowcast_with_ci(self, alpha: float = 0.10, monthly_panel: pd.DataFrame = None,
                        target_quarter=None) -> tuple:
        """Point and analytical interval from the same dated filtered distribution."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between zero and one")
        if monthly_panel is None and target_quarter is None and getattr(self, "_prediction_attempted", False):
            distribution = self._last_distribution
        else:
            distribution = self._distribution(monthly_panel, target_quarter)
        if distribution is None:
            return np.nan, np.nan, np.nan
        from scipy.stats import norm
        band = norm.ppf(1-alpha/2)*distribution["se"]
        point = distribution["point"]
        return point, point-band, point+band

    def get_samples(self, n_samples: int = 2000, rng: np.random.Generator = None,
                    monthly_panel: pd.DataFrame = None, target_quarter=None) -> np.ndarray:
        """Draw from the current forecast distribution, preserving missing forecasts."""
        if monthly_panel is not None or target_quarter is not None or not getattr(self, "_prediction_attempted", False):
            self._distribution(monthly_panel, target_quarter)
        distribution = getattr(self, "_last_distribution", None)
        if distribution is None:
            return np.full(n_samples, np.nan)
        rng = rng if rng is not None else np.random.default_rng()
        return rng.normal(distribution["point"], distribution["se"], size=n_samples)

    def summary(self) -> dict:
        """Return model summary metadata."""
        info = {
            "n_factors": self.n_factors,
            "factor_orders": self.factor_orders,
            "n_indicators": len(self.indicator_cols),
            "converged": self._converged,
            "fit_diagnostics": getattr(self, "fit_diagnostics", {}),
            "prediction_diagnostics": getattr(self, "prediction_diagnostics", {}),
        }
        if self.results is not None:
            info["llf"] = float(self.results.llf)
            info["aic"] = float(self.results.aic)
        return info
