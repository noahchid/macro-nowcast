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
            True if fitting converged, False otherwise.
        """
        # Select available indicator columns
        available = [c for c in self.indicator_cols if c in monthly_panel.columns]
        if len(available) < 5:
            print(f"  WARN: KalmanDFM — only {len(available)} indicators available, need ≥5")
            return False

        # Build monthly-frequency endog with selected indicators
        endog_monthly = monthly_panel[available].copy()

        # Forward-fill interior NaN (max 2 months) — DFM handles ragged edge
        # but not arbitrary interior gaps
        endog_monthly = endog_monthly.ffill(limit=2)

        # Ensure monthly frequency index
        if not hasattr(endog_monthly.index, "freq") or endog_monthly.index.freq is None:
            endog_monthly = endog_monthly.asfreq("MS")

        # Build quarterly GDP as separate quarterly-frequency Series
        # DynamicFactorMQ.construct_endog merges them at monthly freq internally
        gdp_q = quarterly_gdp.copy()
        gdp_q.name = self._gdp_col
        if not hasattr(gdp_q.index, "freq") or gdp_q.index.freq is None:
            gdp_q = gdp_q.asfreq("QS")
        # Convert to DataFrame for DynamicFactorMQ
        endog_quarterly = gdp_q.to_frame()

        # Drop rows where all monthly indicators are NaN
        endog_monthly = endog_monthly.dropna(how="all")

        if len(endog_monthly) < 60:  # Need ~5 years minimum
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
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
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
                self._converged = True
                self._fit_spec = spec
                if i > 0:
                    print(f"  KalmanDFM: baseline failed, fit via fallback spec {i} {spec}")
                return True
            except Exception as e:
                last_err = e
                continue

        print(f"  WARN: KalmanDFM fit failed after {len(ladder)} specs: {last_err}")
        self._converged = False
        return False

    def predict(self, monthly_panel: pd.DataFrame = None) -> float:
        """
        Get the latest GDP nowcast from the Kalman filter.

        If monthly_panel extends beyond training data, applies the filter
        to new observations (with GDP as NaN since it's unobserved).
        Otherwise returns the last filtered GDP state from training.
        """
        if self.results is None:
            return np.nan

        results_to_use = self.results

        # If new monthly data is provided, extend the filter
        if monthly_panel is not None:
            try:
                available = [c for c in self.indicator_cols if c in monthly_panel.columns]
                new_endog = monthly_panel[available].copy()
                new_endog = new_endog.ffill(limit=2)
                if not hasattr(new_endog.index, "freq") or new_endog.index.freq is None:
                    new_endog = new_endog.asfreq("MS")
                # Add GDP column as NaN (unobserved in the forecast quarter)
                new_endog[self._gdp_col] = np.nan
                results_to_use = self.results.apply(endog=new_endog)
            except Exception:
                pass  # Fall back to training-period results

        try:
            # Get the smoothed prediction for GDP
            prediction = results_to_use.get_prediction()
            gdp_pred = prediction.predicted_mean[self._gdp_col]
            valid = gdp_pred.dropna()
            if len(valid) > 0:
                return self._sane(float(valid.iloc[-1]))
            return np.nan
        except Exception:
            return np.nan

    # GDP QoQ SAAR is never realistically outside this band, even in COVID
    # (-31, +33). The DFM can diverge to absurd values on small/early training
    # windows; reject those so they fall back to a working model instead of
    # poisoning forecasts and the skill-weight error pool.
    _SANE_BOUND = 50.0

    @classmethod
    def _sane(cls, v: float) -> float:
        if v is None or not np.isfinite(v) or abs(v) > cls._SANE_BOUND:
            return np.nan
        return float(v)

    def nowcast_with_ci(self, alpha: float = 0.10, monthly_panel: pd.DataFrame = None) -> tuple:
        """
        Get GDP nowcast with analytical confidence interval.

        Returns:
            (point_estimate, ci_lower, ci_upper)
        """
        if self.results is None:
            return np.nan, np.nan, np.nan

        results_to_use = self.results
        if monthly_panel is not None:
            try:
                available = [c for c in self.indicator_cols if c in monthly_panel.columns]
                new_endog = monthly_panel[available].copy().ffill(limit=2)
                if not hasattr(new_endog.index, "freq") or new_endog.index.freq is None:
                    new_endog = new_endog.asfreq("MS")
                new_endog[self._gdp_col] = np.nan
                results_to_use = self.results.apply(endog=new_endog)
            except Exception:
                pass

        try:
            pred = results_to_use.get_prediction()
            gdp_pred = pred.predicted_mean[self._gdp_col].dropna()
            gdp_se = pred.se_mean[self._gdp_col].dropna()
            if len(gdp_pred) == 0 or len(gdp_se) == 0:
                return np.nan, np.nan, np.nan

            point = self._sane(float(gdp_pred.iloc[-1]))
            if np.isnan(point):
                return np.nan, np.nan, np.nan
            se = float(gdp_se.iloc[-1])
            from scipy.stats import norm
            z = norm.ppf(1 - alpha / 2)
            return point, point - z * se, point + z * se
        except Exception:
            point = self.predict(monthly_panel)
            return point, np.nan, np.nan

    def get_samples(self, n_samples: int = 2000, rng: np.random.Generator = None) -> np.ndarray:
        """
        Generate parametric draws from the filtered GDP distribution.

        Uses the analytical mean and variance from the Kalman filter
        to draw from a normal distribution. Compatible with existing
        compute_threshold_probs() function.
        """
        point, ci_lower, ci_upper = self.nowcast_with_ci(alpha=0.10)
        if np.isnan(point) or np.isnan(ci_lower):
            return np.full(n_samples, point if not np.isnan(point) else 0.0)

        # Recover SE from the 90% CI
        from scipy.stats import norm
        z = norm.ppf(0.95)
        se = (ci_upper - ci_lower) / (2 * z)

        if rng is not None:
            return rng.normal(point, se, size=n_samples)
        return np.random.normal(point, se, size=n_samples)

    def summary(self) -> dict:
        """Return model summary metadata."""
        info = {
            "n_factors": self.n_factors,
            "factor_orders": self.factor_orders,
            "n_indicators": len(self.indicator_cols),
            "converged": self._converged,
        }
        if self.results is not None:
            info["llf"] = float(self.results.llf)
            info["aic"] = float(self.results.aic)
        return info
