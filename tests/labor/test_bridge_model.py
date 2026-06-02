"""Tests for the monthly bridge equation models."""
import numpy as np
import pandas as pd
import pytest
from labor.models.bridge_model import BridgeModel
from labor.models.model_registry import TargetConfig


@pytest.fixture
def unemployment_config():
    return TargetConfig(
        key="unemployment", label="Unemployment Rate", fred_id="UNRATE",
        frequency="monthly", transform="level", model_type="bridge",
        refit_cadence="monthly", forecast_horizon=3,
        train_start="2010-01-01", train_end="2020-01-01",
        bridge_predictor="icsa_monthly_avg",
        predictors=[
            {"name": "icsa_monthly_avg", "source": "weekly", "transform": "monthly_avg"},
            {"name": "jolts_layoffs", "source": "fred", "fred_id": "JTSLDL", "lag": 1},
            {"name": "unemployment_ar1", "source": "self", "lag": 1},
        ],
        thresholds=[{"key": "gt_4_0", "direction": "gt", "value": 4.0}],
    )


@pytest.fixture
def monthly_data():
    dates = pd.date_range("2005-01-01", "2025-12-01", freq="MS")
    rng = np.random.default_rng(42)
    n = len(dates)
    unemployment = 5.0 + np.cumsum(rng.normal(0, 0.1, n))
    unemployment = np.clip(unemployment, 3.0, 15.0)
    icsa_monthly_avg = 220 + rng.normal(0, 20, n) + (unemployment - 5.0) * 30
    jolts_layoffs = 1800 + rng.normal(0, 100, n)
    return pd.DataFrame({
        "unemployment": unemployment, "icsa_monthly_avg": icsa_monthly_avg,
        "jolts_layoffs": jolts_layoffs,
    }, index=dates)


class TestBridgeModel:
    def test_fit_returns_true(self, unemployment_config, monthly_data):
        model = BridgeModel(unemployment_config)
        success = model.fit(monthly_data, train_end="2020-01-01")
        assert success is True

    def test_has_residuals_after_fit(self, unemployment_config, monthly_data):
        model = BridgeModel(unemployment_config)
        model.fit(monthly_data, train_end="2020-01-01")
        assert len(model.residuals) > 10

    def test_forecast_one_returns_float(self, unemployment_config, monthly_data):
        model = BridgeModel(unemployment_config)
        model.fit(monthly_data, train_end="2020-01-01")
        fc = model.forecast_one(monthly_data, pd.Timestamp("2020-02-01"))
        assert isinstance(fc, float)
        assert not np.isnan(fc)

    def test_bootstrap_returns_correct_shape(self, unemployment_config, monthly_data):
        model = BridgeModel(unemployment_config)
        model.fit(monthly_data, train_end="2020-01-01")
        fc = model.forecast_one(monthly_data, pd.Timestamp("2020-02-01"))
        samples = model.bootstrap_samples(fc, n_boot=500)
        assert len(samples) == 500

    def test_fallback_to_ar1(self, monthly_data):
        config = TargetConfig(
            key="unemployment", label="U3", fred_id="UNRATE",
            frequency="monthly", transform="level", model_type="bridge",
            refit_cadence="monthly", forecast_horizon=3,
            train_start="2010-01-01", train_end="2020-01-01",
            predictors=[{"name": "unemployment_ar1", "source": "self", "lag": 1}],
            thresholds=[],
        )
        model = BridgeModel(config)
        success = model.fit(monthly_data[["unemployment"]], train_end="2020-01-01")
        assert success is True
        assert model._using_fallback is True


class TestNFPBridge:
    def test_diff_transform(self):
        dates = pd.date_range("2005-01-01", "2025-12-01", freq="MS")
        rng = np.random.default_rng(42)
        n = len(dates)
        payems = 140000 + np.cumsum(rng.normal(150, 50, n))
        nfp = pd.Series(payems).diff(1).values
        icsa_monthly_avg = 220 + rng.normal(0, 20, n)
        df = pd.DataFrame({"nfp": nfp, "icsa_monthly_avg": icsa_monthly_avg}, index=dates)
        config = TargetConfig(
            key="nfp", label="NFP", fred_id="PAYEMS",
            frequency="monthly", transform="diff", model_type="bridge",
            refit_cadence="monthly", forecast_horizon=3,
            train_start="2010-01-01", train_end="2020-01-01",
            bridge_predictor="icsa_monthly_avg",
            predictors=[
                {"name": "icsa_monthly_avg", "source": "weekly", "transform": "monthly_avg"},
                {"name": "nfp_ar1", "source": "self", "lag": 1},
            ],
            thresholds=[],
        )
        model = BridgeModel(config)
        success = model.fit(df, train_end="2020-01-01")
        assert success is True


class TestBridgeModelRidge:
    """Tests for BridgeModel with estimator='ridge'."""

    @pytest.fixture
    def nfp_config(self):
        return TargetConfig(
            key="nfp", label="NFP", fred_id="PAYEMS",
            frequency="monthly", transform="diff", model_type="bridge",
            refit_cadence="monthly", forecast_horizon=3,
            train_start="2010-01-01", train_end="2020-01-01",
            bridge_predictor="icsa_monthly_avg",
            predictors=[
                {"name": "icsa_monthly_avg", "source": "weekly", "transform": "monthly_avg"},
                {"name": "nfp_ar1", "source": "self", "lag": 1},
            ],
            thresholds=[],
        )

    @pytest.fixture
    def nfp_data(self):
        dates = pd.date_range("2005-01-01", "2025-12-01", freq="MS")
        rng = np.random.default_rng(42)
        n = len(dates)
        nfp = rng.normal(150, 100, n)
        icsa_monthly_avg = 220 + rng.normal(0, 20, n)
        return pd.DataFrame({"nfp": nfp, "icsa_monthly_avg": icsa_monthly_avg}, index=dates)

    def test_ridge_fit_returns_true(self, nfp_config, nfp_data):
        model = BridgeModel(nfp_config, estimator="ridge")
        success = model.fit(nfp_data, train_end="2020-01-01")
        assert success is True

    def test_ridge_not_using_fallback(self, nfp_config, nfp_data):
        model = BridgeModel(nfp_config, estimator="ridge")
        model.fit(nfp_data, train_end="2020-01-01")
        assert model._using_fallback is False

    def test_ridge_has_residuals(self, nfp_config, nfp_data):
        model = BridgeModel(nfp_config, estimator="ridge")
        model.fit(nfp_data, train_end="2020-01-01")
        assert len(model.residuals) > 10

    def test_ridge_forecast_one(self, nfp_config, nfp_data):
        model = BridgeModel(nfp_config, estimator="ridge")
        model.fit(nfp_data, train_end="2020-01-01")
        fc = model.forecast_one(nfp_data, pd.Timestamp("2020-02-01"))
        assert isinstance(fc, float)
        assert not np.isnan(fc)

    def test_ridge_bootstrap(self, nfp_config, nfp_data):
        model = BridgeModel(nfp_config, estimator="ridge")
        model.fit(nfp_data, train_end="2020-01-01")
        fc = model.forecast_one(nfp_data, pd.Timestamp("2020-02-01"))
        samples = model.bootstrap_samples(fc, n_boot=500)
        assert len(samples) == 500

    def test_default_estimator_is_ols(self, nfp_config, nfp_data):
        model = BridgeModel(nfp_config)
        assert model._estimator == "ols"
