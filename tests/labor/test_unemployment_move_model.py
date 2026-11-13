"""Ported move-model tests (retired labor repo 6443f26), calendar-aligned API."""
import numpy as np
import pandas as pd
import pytest

from labor.models.model_registry import TargetConfig
from labor.models.unemployment_change_features import forecast_inputs, training_panel, MOVE_PREDICTORS
from labor.models.unemployment_move_model import (
    DOWN, FLAT, UP, UnemploymentMoveModel, label_move, label_moves, move_config)


def _config(predictors=None):
    return TargetConfig(key='unemployment', label='U3', fred_id='UNRATE', frequency='monthly',
                        transform='level', model_type='move_logit', refit_cadence='monthly',
                        forecast_horizon=3, train_start='2010-01-01', train_end='2020-01-01',
                        predictors=list(MOVE_PREDICTORS if predictors is None else predictors))


@pytest.fixture
def move_data():
    dates = pd.date_range('2008-01-01', '2025-12-01', freq='MS')
    rng = np.random.default_rng(321)
    n = len(dates)
    icsa = 220_000 + np.cumsum(rng.normal(0, 3_000, n))
    ccsa = 1_800_000 + np.cumsum(rng.normal(0, 16_000, n))
    u = np.empty(n)
    u[0] = 4.5
    for i in range(1, n):
        score = 0.00001 * (icsa[i] - icsa[i - 1]) + 0.000002 * (ccsa[i] - ccsa[i - 1])
        du = 0.1 if score > 0.03 else -0.1 if score < -0.03 else 0.0
        u[i] = round(float(np.clip(u[i - 1] + du, 3.0, 8.0)), 1)
    return pd.DataFrame({'unemployment': u, 'icsa_monthly_avg': icsa, 'ccsa_monthly_avg': ccsa}, index=dates)


def _context(data, month):
    """Live information set: target-month claims known, target-month U-3 not."""
    ctx = data.loc[:month].copy()
    ctx.loc[pd.Timestamp(month), 'unemployment'] = np.nan
    return ctx


def test_label_move():
    assert label_move(0.14) == UP
    assert label_move(-0.14) == DOWN
    assert label_move(0.04) == FLAT
    assert label_move(4.4 - 4.3) == UP  # float noise around one tick
    assert np.isnan(label_move(np.nan))  # retired code mapped NaN to flat
    assert label_moves(pd.Series([0.1, np.nan])).isna().tolist() == [False, True]


def test_fit_and_probabilities(move_data):
    model = UnemploymentMoveModel(_config())
    assert model.fit(move_data, train_end='2020-01-01') is True
    assert model._using_fallback is False
    probs = model.move_probabilities(_context(move_data, '2020-02-01'), '2020-02-01')
    assert set(probs) == {'down', 'flat', 'up'}
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(0 <= p <= 1 for p in probs.values())


def test_learns_claims_signal(move_data):
    model = UnemploymentMoveModel(_config())
    model.fit(move_data, train_end='2019-12-01')
    hits = []
    for month in pd.date_range('2020-01-01', '2021-12-01', freq='MS'):
        probs = model.move_probabilities(_context(move_data, month), month)
        actual = label_move(move_data.unemployment[month] - move_data.unemployment[month - pd.DateOffset(months=1)])
        hits.append(max(probs, key=probs.get) == {DOWN: 'down', FLAT: 'flat', UP: 'up'}[actual])
    assert np.mean(hits) > 0.6


def test_forecast_one_returns_level(move_data):
    model = UnemploymentMoveModel(_config())
    model.fit(move_data, train_end='2020-01-01')
    fc = model.forecast_one(_context(move_data, '2020-02-01'), '2020-02-01')
    assert isinstance(fc, float) and 2.0 < fc < 10.0


def test_own_change_feature_is_calendar_aligned(move_data):
    """Retired code used Δ(M-2) live but Δ(M-1) in training; both must be Δ(M-1)."""
    model = UnemploymentMoveModel(_config())
    model.fit(move_data, train_end='2020-01-01')
    ctx = _context(move_data, '2020-02-01')
    model.move_probabilities(ctx, '2020-02-01')
    expected = move_data.unemployment['2020-01-01'] - move_data.unemployment['2019-12-01']
    assert model.last_feature_audit['unemployment__diff_lag1']['value'] == pytest.approx(expected)
    frame, _ = training_panel(move_data, 'unemployment', MOVE_PREDICTORS, '2020-01-01')
    assert frame.loc['2019-11-01', 'unemployment__diff_lag1'] == pytest.approx(
        move_data.unemployment['2019-10-01'] - move_data.unemployment['2019-09-01'])


def test_unreleased_prior_month_is_unavailable(move_data):
    """No silent two-step forecast when month M-1 has not been released yet."""
    model = UnemploymentMoveModel(_config())
    model.fit(move_data, train_end='2019-12-01')
    ctx = _context(move_data, '2020-02-01')
    ctx.loc[pd.Timestamp('2020-01-01'), 'unemployment'] = np.nan
    probs = model.move_probabilities(ctx, '2020-02-01')
    assert all(np.isnan(v) for v in probs.values())


def test_missing_current_month_claims_is_not_carried(move_data):
    model = UnemploymentMoveModel(_config())
    model.fit(move_data, train_end='2019-12-01')
    ctx = move_data.loc[:'2020-01-01'].copy()  # no February claims proxy at all
    probs = model.move_probabilities(ctx, '2020-02-01')
    assert all(np.isnan(v) for v in probs.values())
    assert model.last_feature_audit['icsa_monthly_avg_lag0']['status'] == 'missing'


def test_diff_does_not_span_missing_month(move_data):
    data = move_data.drop(pd.Timestamp('2015-06-01'))
    features, _, _ = forecast_inputs(data, 'unemployment', MOVE_PREDICTORS, '2015-07-01',
                                     ['icsa_monthly_avg__diff_lag0'])
    assert np.isnan(features['icsa_monthly_avg__diff_lag0'])


def test_fallback_climatology(move_data):
    model = UnemploymentMoveModel(_config(predictors=[]))
    assert model.fit(move_data[['unemployment']], train_end='2020-01-01') is True
    assert model._using_fallback is True
    probs = model.move_probabilities(move_data.loc[:'2020-02-01'], '2020-02-01')
    assert sum(probs.values()) == pytest.approx(1.0)
    labels = label_moves(move_data.unemployment.loc[:'2020-01-01'].diff().dropna())
    assert probs['up'] == pytest.approx((labels == UP).mean())


def test_covid_months_excluded_from_training(move_data):
    model = UnemploymentMoveModel(_config())
    model.fit(move_data, train_end='2021-01-01')
    frame, _ = training_panel(move_data, 'unemployment', MOVE_PREDICTORS, '2021-01-01')
    assert not frame.index.isin(pd.date_range('2020-03-01', '2020-06-01', freq='MS')).any()
    assert model.n_train == len(frame)


def test_move_config_keeps_production_config_unchanged():
    base = _config(predictors=[{'name': 'x', 'source': 'fred', 'lag': 1}])
    derived = move_config(base)
    assert base.predictors == [{'name': 'x', 'source': 'fred', 'lag': 1}]
    assert derived.predictors == MOVE_PREDICTORS and derived.predictors is not MOVE_PREDICTORS


def test_refuses_unfitted_schema(move_data):
    model = UnemploymentMoveModel(_config())
    with pytest.raises(ValueError, match='schema'):
        model.move_probabilities(move_data, '2020-02-01')
