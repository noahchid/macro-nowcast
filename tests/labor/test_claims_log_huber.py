"""Production log/Huber claims estimation promoted from item 32."""
import copy
import numpy as np
import pandas as pd
import pytest
from labor.backtest.claims_stability import core_config, fit_candidate, forecast_candidate
from labor.models.claims_model import ClaimsModel, FEATURE_VERSION, LEGACY_FEATURE_VERSION
from labor.models.model_registry import build_target_configs


def weekly(n=700, seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2010-01-02', periods=n, freq='W-SAT')
    level = 300000 * np.exp(np.cumsum(rng.normal(-.001, .03, n)))
    frame = pd.DataFrame({'icsa': level, 'ccsa': 7 * level * np.exp(rng.normal(0, .02, n))}, index=dates)
    shock = (dates >= '2020-03-21') & (dates <= '2020-06-27')
    frame.loc[shock, 'icsa'] *= 12
    frame.loc[shock, 'ccsa'] *= 8
    return frame


def production_config():
    config = copy.deepcopy(build_target_configs()['icsa'])
    config.predictors = [p for p in config.predictors if p.get('source') != 'daily']
    return config


def test_production_config_is_log_huber_and_versioned():
    config = build_target_configs()['icsa']
    assert (config.model_scale, config.estimator) == ('log', 'huber')
    model = ClaimsModel(config)
    assert model.fit(weekly(), '2023-06-24')
    assert model.feature_version == FEATURE_VERSION != LEGACY_FEATURE_VERSION


def test_level_ols_config_keeps_legacy_version_and_behavior():
    config = core_config()
    assert (config.model_scale, config.estimator) == ('level', 'ols')
    model = ClaimsModel(config)
    assert model.fit(weekly(), '2023-06-24')
    assert model.feature_version == LEGACY_FEATURE_VERSION
    assert type(model.model).__name__ == 'HACResults' or hasattr(model.model, 'cov_kwds')


@pytest.mark.parametrize('cutoff,weeks', [('2019-06-01', 1), ('2020-04-11', 2), ('2023-06-24', 5)])
def test_production_forecast_matches_screened_log_huber(cutoff, weeks):
    data = weekly().loc[:cutoff]
    last = data.index.max()
    target = last + pd.Timedelta(weeks=weeks)
    production = ClaimsModel(production_config())
    assert production.fit(data, str(last.date()))
    screened = fit_candidate(data, last, core_config(), 'log_huber')
    expected = forecast_candidate(screened, data, target, 'log_huber')
    assert production.forecast_one(data, target) == pytest.approx(expected, rel=1e-10)


def test_prior_forecasts_and_audit_are_in_claims_units():
    data = weekly().loc[:'2023-06-24']
    last = data.index.max()
    model = ClaimsModel(production_config())
    model.fit(data, str(last.date()))
    target = last + pd.Timedelta(weeks=2)
    step = model.forecast_one(data, last + pd.Timedelta(weeks=1))
    assert model.forecast_one(data, target, prev_values=[step]) == pytest.approx(model.forecast_one(data, target))
    ar1 = [a for a in model.last_feature_audit if a['feature'] == 'icsa_ar1' and a['status'] == 'exact']
    assert ar1 and ar1[0]['value'] == pytest.approx(data.icsa.iloc[-1])


def test_bootstrap_is_multiplicative_and_positive():
    data = weekly().loc[:'2023-06-24']
    model = ClaimsModel(production_config())
    model.fit(data, str(data.index.max().date()))
    point = 200000.
    samples = model.bootstrap_samples(point, n_boot=4000, rng=np.random.default_rng(0))
    assert (samples > 0).all()
    ratios = np.log(samples / point)
    assert set(np.round(ratios, 10)) <= set(np.round(model.residuals.to_numpy(), 10))


def test_nonpositive_claims_do_not_enter_log_fit():
    data = weekly().loc[:'2023-06-24'].copy()
    data.iloc[100, 0] = 0.
    model = ClaimsModel(production_config())
    assert model.fit(data, str(data.index.max().date()))
    assert np.isfinite(model.residuals).all()
