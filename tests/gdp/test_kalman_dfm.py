"""Tests for Kalman Filter Dynamic Factor Model."""

import warnings

import numpy as np
import pandas as pd
import pytest

from gdp.models.kalman_dfm import KalmanDFM, DEFAULT_INDICATORS


def _make_synthetic_data(n_months=120, n_indicators=8, seed=42):
    """Create synthetic monthly indicators + quarterly GDP for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=n_months, freq="MS")

    # Latent factor drives everything
    factor = np.cumsum(rng.normal(0, 0.5, n_months))

    # Monthly indicators = factor + noise
    indicators = {}
    cols = [f"ind_{i}_mom" for i in range(n_indicators)]
    for col in cols:
        indicators[col] = factor + rng.normal(0, 1.0, n_months)
    monthly = pd.DataFrame(indicators, index=dates)

    # Quarterly GDP = quarterly average of factor + noise
    gdp_dates = pd.date_range("2010-01-01", periods=n_months // 3, freq="QS")
    gdp_vals = []
    for i in range(0, n_months - 2, 3):
        gdp_vals.append(factor[i:i+3].mean() + rng.normal(0, 0.3))
    quarterly_gdp = pd.Series(gdp_vals[:len(gdp_dates)], index=gdp_dates, name="gdp_growth")

    return monthly, quarterly_gdp, cols


class TestKalmanDFM:
    def test_fit_returns_true_with_sufficient_data(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert dfm.fit(monthly, gdp) is True
            assert dfm._converged is True

    def test_predict_returns_float(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dfm.fit(monthly, gdp)
        result = dfm.predict(monthly)
        assert isinstance(result, float)
        assert not np.isnan(result)

    def test_ci_contains_point_estimate(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dfm.fit(monthly, gdp)
        point, lo, hi = dfm.nowcast_with_ci(alpha=0.10)
        assert not np.isnan(point)
        # CI should contain the point estimate
        if not np.isnan(lo) and not np.isnan(hi):
            assert lo <= point <= hi

    def test_get_samples_shape(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dfm.fit(monthly, gdp)
        samples = dfm.get_samples(n_samples=500)
        assert samples.shape == (500,)
        assert not np.all(np.isnan(samples))

    def test_fit_returns_false_on_insufficient_data(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=30)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert dfm.fit(monthly, gdp) is False

    def test_handles_missing_indicators(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120, n_indicators=8)
        # Only pass 5 of the 8 indicator columns (minimum viable)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols[:5])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = dfm.fit(monthly, gdp)
            # Should still work with a subset of 5+
            assert result is True

    def test_rejects_too_few_indicators(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120, n_indicators=8)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols[:3])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert dfm.fit(monthly, gdp) is False

    def test_predict_without_panel_returns_training_estimate(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dfm.fit(monthly, gdp)
        # predict with None should return training-period estimate
        result = dfm.predict(None)
        assert isinstance(result, float)

    def test_summary_after_fit(self):
        monthly, gdp, cols = _make_synthetic_data(n_months=120)
        dfm = KalmanDFM(n_factors=1, factor_orders=1, indicator_cols=cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dfm.fit(monthly, gdp)
        s = dfm.summary()
        assert s["converged"] is True
        assert "llf" in s
        assert "aic" in s


class TestEnsembleThreeModel:
    """Test the three-model ensemble methods."""

    def test_set_weights_three_caps_bridge(self):
        from gdp.models.ensemble import EnsembleCombiner
        ec = EnsembleCombiner()
        # Bridge MSE much lower (better) but should still be capped
        ec.set_weights_three(bridge_mse=1.0, factor_mse=2.0, kalman_mse=1.5)
        assert ec.bridge_weight <= 0.15
        assert abs(ec.bridge_weight + ec.factor_weight + ec.kalman_weight - 1.0) < 1e-10

    def test_combine_three_weighted(self):
        from gdp.models.ensemble import EnsembleCombiner
        ec = EnsembleCombiner()
        ec.bridge_weight = 0.1
        ec.factor_weight = 0.4
        ec.kalman_weight = 0.5
        result = ec.combine_three(2.0, 3.0, 4.0)
        expected = 0.1 * 2.0 + 0.4 * 3.0 + 0.5 * 4.0
        assert result == pytest.approx(expected)

    def test_combine_three_fallback_on_nan(self):
        from gdp.models.ensemble import EnsembleCombiner
        ec = EnsembleCombiner()
        ec.bridge_weight = 0.1
        ec.factor_weight = 0.4
        ec.kalman_weight = 0.5
        # If kalman is NaN, should use bridge + factor renormalized
        result = ec.combine_three(2.0, 3.0, np.nan)
        assert not np.isnan(result)
