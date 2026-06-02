"""Tests for the EnsembleNFPModel."""
import numpy as np
import pandas as pd
import pytest
from labor.models.ensemble_model import EnsembleNFPModel
from labor.models.model_registry import TargetConfig


@pytest.fixture
def nfp_config():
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
        ensemble={
            "ridge_extra_predictors": [
                {"name": "nfp_ar2", "source": "self", "lag": 2},
            ]
        },
    )


@pytest.fixture
def monthly_data():
    dates = pd.date_range("2005-01-01", "2025-12-01", freq="MS")
    rng = np.random.default_rng(42)
    n = len(dates)
    nfp = rng.normal(150, 100, n)
    icsa_monthly_avg = 220 + rng.normal(0, 20, n) - nfp * 0.1
    return pd.DataFrame({"nfp": nfp, "icsa_monthly_avg": icsa_monthly_avg}, index=dates)


class TestEnsembleNFPModel:
    def test_fit_returns_true(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        success = model.fit(monthly_data, train_end="2020-01-01")
        assert success is True

    def test_has_two_child_models(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        assert model.ols_model is not None
        assert model.ridge_model is not None

    def test_ols_model_is_ols(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        assert model.ols_model._estimator == "ols"

    def test_ridge_model_is_ridge(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        assert model.ridge_model._estimator == "ridge"

    def test_ridge_has_extra_predictors(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        assert len(model.ridge_model.feature_cols) >= len(model.ols_model.feature_cols)

    def test_forecast_one_returns_float(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        fc = model.forecast_one(monthly_data, pd.Timestamp("2020-02-01"))
        assert isinstance(fc, float)
        assert not np.isnan(fc)

    def test_forecast_between_child_forecasts(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        date = pd.Timestamp("2020-02-01")
        ensemble_fc = model.forecast_one(monthly_data, date)
        ols_fc = model.ols_model.forecast_one(monthly_data, date)
        ridge_fc = model.ridge_model.forecast_one(monthly_data, date)
        lo = min(ols_fc, ridge_fc)
        hi = max(ols_fc, ridge_fc)
        assert lo - 1e-6 <= ensemble_fc <= hi + 1e-6

    def test_bootstrap_returns_correct_shape(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        fc = model.forecast_one(monthly_data, pd.Timestamp("2020-02-01"))
        samples = model.bootstrap_samples(fc, n_boot=500)
        assert len(samples) == 500

    def test_default_weights_are_equal(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        w_ols, w_ridge = model.get_weights()
        assert abs(w_ols - 0.5) < 1e-6
        assert abs(w_ridge - 0.5) < 1e-6

    def test_update_weights_after_errors(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        for _ in range(12):
            model.record_oos_error(ols_error=100.0, ridge_error=10.0)
        w_ols, w_ridge = model.get_weights()
        assert w_ridge > w_ols

    def test_covid_excluded_by_default(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        assert model.ols_model._exclude_covid is True
        assert model.ridge_model._exclude_covid is True

    def test_summary(self, nfp_config, monthly_data):
        model = EnsembleNFPModel(nfp_config)
        model.fit(monthly_data, train_end="2020-01-01")
        s = model.summary()
        assert "ols" in s
        assert "ridge" in s
        assert "weights" in s
