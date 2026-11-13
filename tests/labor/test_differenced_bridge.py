"""Differenced unemployment bridge (root-cause fix for the levels-bridge bias)."""
import numpy as np
import pandas as pd
import pytest

from labor.models.bridge_model import BridgeModel
from labor.models.differenced_bridge import FEATURE_VERSION, DifferencedBridgeModel
from labor.models.model_registry import build_target_configs


@pytest.fixture
def config():
    return build_target_configs()['unemployment']


@pytest.fixture
def drift_data():
    """Unemployment follows claims changes, but sentiment drifts down after 2022
    without any unemployment response: the post-2022 levels break."""
    dates = pd.date_range('2002-01-01', '2026-08-01', freq='MS')
    rng = np.random.default_rng(11)
    n = len(dates)
    icsa = 300_000 + np.cumsum(rng.normal(0, 4_000, n))
    du = 0.25 * np.diff(icsa, prepend=icsa[0]) / 10_000 + rng.normal(0, 0.05, n)
    u = 5.7 + np.cumsum(du)
    u = u - u[-60] + 4.0   # end the sample well below its long-run mean
    sentiment = 85 - 2.0 * (u - u.mean()) + rng.normal(0, 2, n)
    sentiment[dates >= '2022-06-01'] -= 25
    frame = pd.DataFrame({'unemployment': np.round(u, 1), 'icsa_monthly_avg': icsa, 'ccsa_monthly_avg': icsa * 6,
                          'jolts_layoffs': 1800 + rng.normal(0, 50, n), 'jolts_quits': 2.2 + rng.normal(0, 0.05, n),
                          'mfg_employment': 12800 + rng.normal(0, 20, n), 'consumer_sentiment': sentiment,
                          'temp_help': 2700 + rng.normal(0, 20, n)}, index=dates)
    return frame


def _context(frame, month):
    ctx = frame.loc[:month].copy()
    ctx.loc[pd.Timestamp(month), 'unemployment'] = np.nan
    return ctx


def test_fit_and_forecast_is_anchor_plus_change(config, drift_data):
    model = DifferencedBridgeModel(config)
    assert model.fit(drift_data.loc[:'2024-12-01'], train_end='2024-12-01')
    assert model.feature_version == FEATURE_VERSION and not model._using_fallback
    assert all(c.endswith(('_d_lag0', '_d_lag1')) for c in model.feature_cols)
    ctx = _context(drift_data, '2025-01-01')
    delta = model.predict_delta(ctx, '2025-01-01')
    fc = model.forecast_one(ctx, '2025-01-01')
    assert fc == pytest.approx(drift_data.unemployment['2024-12-01'] + delta)
    assert model.last_feature_audit['_anchor']['status'] == 'observed'


def test_less_biased_than_levels_bridge_after_drift(config, drift_data):
    months = pd.date_range('2024-01-01', '2026-06-01', freq='MS')
    errs = {'levels': [], 'diff': []}
    for month in months[::3]:
        train = drift_data.loc[:month - pd.DateOffset(months=1)]
        for name, model in (('levels', BridgeModel(config)), ('diff', DifferencedBridgeModel(config))):
            model.fit(train, train_end=str(train.index[-1].date()))
            errs[name].append(model.forecast_one(_context(drift_data, month), month) - drift_data.unemployment[month])
    assert abs(np.mean(errs['diff'])) < abs(np.mean(errs['levels']))


def test_unreleased_prior_month_carries_one_month(config, drift_data):
    model = DifferencedBridgeModel(config)
    model.fit(drift_data.loc[:'2024-12-01'], train_end='2024-12-01')
    ctx = _context(drift_data, '2025-02-01')
    ctx.loc[pd.Timestamp('2025-01-01'), 'unemployment'] = np.nan
    fc = model.forecast_one(ctx, '2025-02-01')
    assert np.isfinite(fc)
    assert model.last_feature_audit['_anchor'] == {
        'requested_period': '2025-01', 'source_period': '2024-12',
        'value': drift_data.unemployment['2024-12-01'], 'status': 'carried_forward'}
    # Own change for January is unknown -> carried level gives a zero change.
    assert model.last_feature_audit['unemployment_d_lag1']['value'] == 0.0
    ctx.loc[pd.Timestamp('2024-12-01'), 'unemployment'] = np.nan
    assert np.isnan(model.forecast_one(ctx, '2025-02-01'))


def test_carried_predictor_contributes_zero_change(config, drift_data):
    model = DifferencedBridgeModel(config)
    model.fit(drift_data.loc[:'2024-12-01'], train_end='2024-12-01')
    ctx = _context(drift_data, '2025-01-01')
    ctx.loc[pd.Timestamp('2025-01-01'), 'consumer_sentiment'] = np.nan
    model.forecast_one(ctx, '2025-01-01')
    item = model.last_feature_audit['consumer_sentiment_d_lag0']
    assert item['status'] == 'carried_forward' and item['value'] == 0.0


def test_covid_months_excluded(config, drift_data):
    model = DifferencedBridgeModel(config)
    model.fit(drift_data, train_end='2022-01-01')
    assert not model.residuals.index.isin(pd.date_range('2020-03-01', '2020-06-01', freq='MS')).any()
    assert model.residuals.index.max() == pd.Timestamp('2022-01-01')


def test_fallback_is_no_change(config, drift_data):
    model = DifferencedBridgeModel(config, min_train=10_000)
    assert model.fit(drift_data, train_end='2024-12-01') and model._using_fallback
    assert model.forecast_one(_context(drift_data, '2025-01-01'), '2025-01-01') == pytest.approx(
        drift_data.unemployment['2024-12-01'])


def test_rejects_stale_schema(config, drift_data):
    model = DifferencedBridgeModel(config)
    model.fit(drift_data.loc[:'2024-12-01'], train_end='2024-12-01')
    model.feature_version = 'labor-monthly-calendar-v1'
    with pytest.raises(ValueError, match='schema'):
        model.forecast_one(_context(drift_data, '2025-01-01'), '2025-01-01')


def test_bootstrap_shape(config, drift_data):
    model = DifferencedBridgeModel(config)
    model.fit(drift_data.loc[:'2024-12-01'], train_end='2024-12-01')
    samples = model.bootstrap_samples(4.2, n_boot=300, rng=np.random.default_rng(0))
    assert samples.shape == (300,) and np.isfinite(samples).all()
