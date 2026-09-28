"""Joint item residual sampling and recursive horizon propagation (item 40)."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from inflation.backtest.joint_bootstrap import ar_coefficients, joint_draws


def months(n, start='2015-01-01'):
    return pd.date_range(start, periods=n, freq='MS')


def item(key, residuals, coefs=None, lags=None, fallback=False):
    coefs = coefs or {}
    predictors = [{'name': f'_ar{n}', 'lag': lag, 'source': 'self'} for n, lag in (lags or {}).items()]
    params = pd.Series({'const': 0.1, **{f'{key}_ar{n}': c for n, c in coefs.items()}, 'oil_lag1': 0.5})
    return SimpleNamespace(key=key, residuals=residuals, model=SimpleNamespace(params=params),
                           config=SimpleNamespace(predictors=predictors), _using_fallback=fallback)


def test_ar_coefficients_map_feature_names_to_configured_lags():
    model = item('oer', pd.Series(dtype=float), coefs={1: .6, 3: .2}, lags={1: 1, 3: 3})
    assert ar_coefficients(model) == {1: .6, 3: .2}
    fallback = item('oer', pd.Series(dtype=float), coefs={1: .9}, lags={1: 1, 3: 3}, fallback=True)
    assert ar_coefficients(fallback) == {1: .9}
    ridge = SimpleNamespace(key='x', model=SimpleNamespace(coefs=pd.Series({'x_ar2': .4, 'y_lag1': 1.})),
                            config=SimpleNamespace(predictors=[{'name': '_ar2', 'lag': 2}]), _using_fallback=False)
    assert ar_coefficients(ridge) == {2: .4}


def test_joint_draws_share_one_month_per_draw():
    idx = months(60)
    base = pd.Series(np.arange(60, dtype=float), index=idx)
    models = {'a': item('a', base), 'b': item('b', base * 10)}
    draws, info = joint_draws(models, {'a': 1., 'b': 2.}, {'a': 1, 'b': 1}, n_boot=500,
                              rng=np.random.default_rng(0), joint=True, propagate=False)
    np.testing.assert_allclose((draws['b'] - 2.) / 10, draws['a'] - 1.)
    assert info['joint_items'] == ['a', 'b'] and info['common_months'] == 60


def test_independent_draws_do_not_share_months():
    idx = months(60)
    base = pd.Series(np.arange(60, dtype=float), index=idx)
    models = {'a': item('a', base), 'b': item('b', base * 10)}
    draws, _ = joint_draws(models, {'a': 1., 'b': 2.}, {'a': 1, 'b': 1}, n_boot=500,
                           rng=np.random.default_rng(0), joint=False, propagate=False)
    assert not np.allclose((draws['b'] - 2.) / 10, draws['a'] - 1.)


def test_short_item_is_dropped_from_joint_set_until_common_months_suffice():
    long = pd.Series(np.ones(60), index=months(60))
    short = pd.Series(np.ones(20), index=months(20, '2019-06-01'))
    tiny = pd.Series(np.ones(5), index=months(5))
    models = {'a': item('a', long), 'b': item('b', long * 2), 'c': item('c', short), 'd': item('d', tiny)}
    draws, info = joint_draws(models, dict.fromkeys(models, 0.), dict.fromkeys(models, 1), n_boot=50,
                              rng=np.random.default_rng(1), joint=True, propagate=False, min_common=36)
    assert info['joint_items'] == ['a', 'b']
    assert info['independent_items'] == ['c']
    assert info['constant_items'] == ['d']
    assert (draws['d'] == 0).all()


def test_propagation_follows_ar_recursion_over_bridged_months():
    # Constant residual 1 at every step; AR(1)=0.5 over three steps: e = 1, 1.5, 1.75.
    resid = pd.Series(np.ones(40), index=months(40))
    models = {'a': item('a', resid, coefs={1: .5}, lags={1: 1})}
    for steps, expected in [(1, 1.), (2, 1.5), (3, 1.75)]:
        draws, _ = joint_draws(models, {'a': 0.}, {'a': steps}, n_boot=20,
                               rng=np.random.default_rng(2), joint=True, propagate=True)
        np.testing.assert_allclose(draws['a'], expected)
    unpropagated, _ = joint_draws(models, {'a': 0.}, {'a': 3}, n_boot=20,
                                  rng=np.random.default_rng(2), joint=True, propagate=False)
    np.testing.assert_allclose(unpropagated['a'], 1.)


def test_longer_lags_only_reach_back_within_bridged_months():
    resid = pd.Series(np.ones(40), index=months(40))
    models = {'a': item('a', resid, coefs={3: .5}, lags={3: 3})}
    for steps, expected in [(3, 1.), (4, 1.5)]:
        draws, _ = joint_draws(models, {'a': 0.}, {'a': steps}, n_boot=10,
                               rng=np.random.default_rng(3), joint=True, propagate=True)
        np.testing.assert_allclose(draws['a'], expected)


def test_observed_or_missing_points_carry_no_invented_uncertainty():
    resid = pd.Series(np.linspace(-1, 1, 40), index=months(40))
    models = {'a': item('a', resid), 'b': item('b', resid)}
    draws, _ = joint_draws(models, {'a': 3., 'b': np.nan}, {'a': 0, 'b': 1}, n_boot=10,
                           rng=np.random.default_rng(4), joint=True, propagate=True)
    assert (draws['a'] == 3.).all()
    assert np.isnan(draws['b']).all()


def test_item_prediction_interval_is_reproducible_with_a_generator():
    from inflation.models.item_model import ItemModel
    model = ItemModel.__new__(ItemModel)
    model.residuals = pd.Series(np.linspace(-1, 1, 50))
    first = model.prediction_interval(2.0, rng=np.random.default_rng([42, 7]))
    second = model.prediction_interval(2.0, rng=np.random.default_rng([42, 7]))
    assert first == second
    assert first['lower'] < 2.0 < first['upper']
