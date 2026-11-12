"""Ported ΔUNRATE delta-model tests (retired labor repo 6443f26), calendar API."""
import numpy as np
import pandas as pd
import pytest

from labor.models.model_registry import TargetConfig
from labor.models.unemployment_change_features import DELTA_PREDICTORS
from labor.models.unemployment_delta_model import UnemploymentDeltaModel, delta_config


def _config(predictors=None):
    return TargetConfig(key='unemployment', label='Unemployment Rate', fred_id='UNRATE',
                        frequency='monthly', transform='level', model_type='delta_ridge',
                        refit_cadence='monthly', forecast_horizon=3, train_start='2010-01-01',
                        train_end='2020-01-01',
                        predictors=list(DELTA_PREDICTORS if predictors is None else predictors),
                        thresholds=[{'key': 'gt_4_0', 'direction': 'gt', 'value': 4.0}])


@pytest.fixture
def monthly_delta_data():
    dates = pd.date_range('2008-01-01', '2025-12-01', freq='MS')
    rng = np.random.default_rng(123)
    n = len(dates)
    icsa = 220_000 + np.cumsum(rng.normal(0, 2_000, n))
    ccsa = 1_800_000 + np.cumsum(rng.normal(0, 12_000, n))
    u = np.empty(n)
    u[0] = 4.5
    for i in range(1, n):
        du = (0.01 * (icsa[i] - icsa[i - 1]) / 100_000 + 0.08 * (ccsa[i] - ccsa[i - 1]) / 1_000_000
              - 0.05 * (u[i - 1] - 4.5))
        u[i] = u[i - 1] + du + rng.normal(0, 0.01)
    return pd.DataFrame({'unemployment': u, 'icsa_monthly_avg': icsa, 'ccsa_monthly_avg': ccsa}, index=dates)


def _context(data, month):
    ctx = data.loc[:month].copy()
    ctx.loc[pd.Timestamp(month), 'unemployment'] = np.nan
    return ctx


def test_fit_returns_true(monthly_delta_data):
    model = UnemploymentDeltaModel(_config())
    assert model.fit(monthly_delta_data, train_end='2020-01-01') is True
    assert model._using_fallback is False
    assert len(model.delta_residuals) > 60


def test_forecast_is_prior_level_plus_delta(monthly_delta_data):
    model = UnemploymentDeltaModel(_config())
    model.fit(monthly_delta_data, train_end='2020-01-01')
    ctx = _context(monthly_delta_data, '2020-02-01')
    delta, anchor = model.predict_delta(ctx, '2020-02-01')
    assert anchor == pytest.approx(monthly_delta_data.unemployment['2020-01-01'])
    fc = model.forecast_one(ctx, pd.Timestamp('2020-02-01'))
    assert fc == pytest.approx(anchor + delta) and 2.0 < fc < 10.0


def test_beats_no_change_on_learnable_process(monthly_delta_data):
    data = monthly_delta_data.copy()
    rng = np.random.default_rng(5)
    change = 0.5 * data.ccsa_monthly_avg.diff().fillna(0) / 12_000 + rng.normal(0, 0.02, len(data))
    data['unemployment'] = 4.5 + 0.1 * change.cumsum()
    model = UnemploymentDeltaModel(_config())
    model.fit(data, train_end='2019-12-01')
    months = pd.date_range('2020-01-01', '2021-12-01', freq='MS')
    actual = data.unemployment[months]
    fc = [model.forecast_one(_context(data, m), m) for m in months]
    naive = data.unemployment.shift(1)[months]
    assert np.mean(np.abs(actual - fc)) < np.mean(np.abs(actual - naive))


def test_current_month_claims_change_the_forecast(monthly_delta_data):
    """Live: current-month claims proxy known; target-month U-3 not."""
    model = UnemploymentDeltaModel(_config())
    model.fit(monthly_delta_data.loc[:'2020-01-01'], train_end='2020-01-01')
    ctx = _context(monthly_delta_data, '2020-02-01')
    shifted = ctx.copy()
    shifted.loc[pd.Timestamp('2020-02-01'), 'ccsa_monthly_avg'] += 200_000
    assert model.forecast_one(ctx, '2020-02-01') != pytest.approx(model.forecast_one(shifted, '2020-02-01'))


def test_missing_current_claims_is_unavailable_not_stale(monthly_delta_data):
    """Retired code silently used the previous month's claims positionally."""
    model = UnemploymentDeltaModel(_config())
    model.fit(monthly_delta_data.loc[:'2020-01-01'], train_end='2020-01-01')
    assert np.isnan(model.forecast_one(monthly_delta_data.loc[:'2020-01-01'], '2020-02-01'))


def test_bootstrap_returns_correct_shape(monthly_delta_data):
    model = UnemploymentDeltaModel(_config())
    model.fit(monthly_delta_data, train_end='2020-01-01')
    fc = model.forecast_one(_context(monthly_delta_data, '2020-02-01'), '2020-02-01')
    samples = model.bootstrap_samples(fc, n_boot=250, rng=np.random.default_rng(1))
    assert len(samples) == 250 and np.isfinite(samples).all()


def test_fallback_no_change_when_no_predictors(monthly_delta_data):
    model = UnemploymentDeltaModel(_config(predictors=[]))
    assert model.fit(monthly_delta_data[['unemployment']], train_end='2020-01-01') is True
    assert model._using_fallback is True
    fc = model.forecast_one(monthly_delta_data.loc[:'2020-01-01'], pd.Timestamp('2020-02-01'))
    assert fc == pytest.approx(monthly_delta_data.loc['2020-01-01', 'unemployment'])


def test_delta_config_copies():
    base = _config(predictors=[])
    assert delta_config(base).predictors == DELTA_PREDICTORS and base.predictors == []
