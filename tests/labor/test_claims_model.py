"""Tests for the weekly claims forecasting model."""
import numpy as np
import pandas as pd
import pytest
from labor.models.claims_model import ClaimsModel
from labor.models.model_registry import TargetConfig


@pytest.fixture
def claims_config():
    return TargetConfig(
        key="icsa", label="Initial Claims", fred_id="ICSA",
        frequency="weekly", transform="level", model_type="multivariate",
        refit_cadence="weekly", forecast_horizon=4,
        train_start="2010-01-01", train_end="2020-01-01",
        predictors=[
            {"name": "icsa_ar1", "source": "self", "lag": 1},
            {"name": "icsa_ar2", "source": "self", "lag": 2},
            {"name": "icsa_ar4", "source": "self", "lag": 4},
            {"name": "icsa_4wma", "source": "self", "lag": 0, "transform": "ma4"},
            {"name": "ccsa", "source": "fred", "fred_id": "CCSA", "lag": 1},
        ],
        thresholds=[{"key": "gt_250k", "direction": "gt", "value": 250000},
                    {"key": "gt_300k", "direction": "gt", "value": 300000}],
    )


@pytest.fixture
def weekly_data():
    dates = pd.date_range("2008-01-03", "2025-01-02", freq="W-THU")
    rng = np.random.default_rng(42)
    n = len(dates)
    icsa = 220000 + np.cumsum(rng.normal(0, 5000, n))
    covid_idx = (dates >= "2020-03-15") & (dates <= "2020-06-01")
    icsa[covid_idx] = 3000000 + rng.normal(0, 500000, sum(covid_idx))
    ccsa = icsa * 5 + rng.normal(0, 50000, n)
    return pd.DataFrame({"icsa": icsa, "ccsa": ccsa}, index=dates)


class TestClaimsModel:
    def test_fit_returns_true(self, claims_config, weekly_data):
        model = ClaimsModel(claims_config)
        success = model.fit(weekly_data, train_end="2020-01-01")
        assert success is True

    def test_has_residuals_after_fit(self, claims_config, weekly_data):
        model = ClaimsModel(claims_config)
        model.fit(weekly_data, train_end="2020-01-01")
        assert len(model.residuals) > 10

    def test_forecast_one_returns_float(self, claims_config, weekly_data):
        model = ClaimsModel(claims_config)
        model.fit(weekly_data, train_end="2020-01-01")
        fc = model.forecast_one(weekly_data, pd.Timestamp("2020-01-09"))
        assert isinstance(fc, float)
        assert not np.isnan(fc)

    def test_bootstrap_returns_correct_shape(self, claims_config, weekly_data):
        model = ClaimsModel(claims_config)
        model.fit(weekly_data, train_end="2020-01-01")
        fc = model.forecast_one(weekly_data, pd.Timestamp("2020-01-09"))
        samples = model.bootstrap_samples(fc, n_boot=500)
        assert len(samples) == 500

    def test_fallback_to_ar4(self, claims_config, weekly_data):
        config = TargetConfig(
            key="icsa", label="Claims", fred_id="ICSA",
            frequency="weekly", transform="level", model_type="multivariate",
            refit_cadence="weekly", forecast_horizon=4,
            train_start="2010-01-01", train_end="2020-01-01",
            predictors=[{"name": "icsa_ar1", "source": "self", "lag": 1}],
            thresholds=[],
        )
        model = ClaimsModel(config)
        success = model.fit(weekly_data[["icsa"]], train_end="2020-01-01")
        assert success is True
        assert model._using_fallback is True
