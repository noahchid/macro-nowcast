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


def test_refit_preserves_dated_pairs_and_serialization(nfp_config, monthly_data):
    import pickle
    model = EnsembleNFPModel(nfp_config)
    rows = [{'target_period': str(p), 'release_date': str((p + 1).start_time.date()),
             'ols_error': 100., 'ridge_error': 10.}
            for p in pd.period_range('2018-01', periods=12, freq='M')]
    model.set_learning_history(rows)
    before = model.get_weights()
    assert model.fit(monthly_data, '2020-01-01')
    assert model.get_weights() == before
    assert pickle.loads(pickle.dumps(model)).learning_history == rows
    model.set_learning_history(rows)
    assert len(model._ols_errors) == 12  # repeated restoration is not new evidence


def test_equal_policy_can_collect_history_without_changing_weights(nfp_config):
    nfp_config.ensemble['weighting_policy'] = 'equal'
    model = EnsembleNFPModel(nfp_config)
    for _ in range(12):
        model.record_oos_error(100., 1.)
    assert model.get_weights() == (.5, .5)
    assert model.get_adaptive_weights()[1] > .99


def test_invalid_pair_does_not_shift_one_error_queue(nfp_config):
    model = EnsembleNFPModel(nfp_config)
    model.record_oos_error(5., np.nan)
    model.record_oos_error(np.inf, 2.)
    assert not model._ols_errors and not model._ridge_errors


@pytest.mark.parametrize('missing', ['ols', 'ridge'])
def test_missing_child_cannot_contaminate_point_or_bootstrap(nfp_config, missing):
    from unittest.mock import Mock
    model = EnsembleNFPModel(nfp_config)
    good = 'ridge' if missing == 'ols' else 'ols'
    unavailable = getattr(model, missing + '_model')
    available = getattr(model, good + '_model')
    unavailable.forecast_one = Mock(return_value=np.nan)
    unavailable.bootstrap_samples = Mock(side_effect=AssertionError('Unavailable child sampled'))
    available.forecast_one = Mock(return_value=125.)
    available.bootstrap_samples = Mock(return_value=np.array([100., 125., 150.]))
    assert model.forecast_one(pd.DataFrame(), pd.Timestamp('2026-09-01')) == 125.
    np.testing.assert_array_equal(model.bootstrap_samples(125., n_boot=3), [100., 125., 150.])
    assert model.forecast_diagnostics()['weights'][good] == 1.
    assert model.forecast_diagnostics()[missing] is None
