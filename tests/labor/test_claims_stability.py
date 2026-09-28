import copy
import numpy as np
import pandas as pd
import pytest
from labor.backtest.claims_stability import (
    POLICIES, admissible, core_config, direct_forecast, fit_candidate, forecast_candidate,
    gate, guarded, max_root, score,
)


def weekly(n=260, seed=3, start='2015-01-03'):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n, freq='W-SAT')
    level = 220000 * np.exp(np.cumsum(rng.normal(0, .02, n)))
    return pd.DataFrame({'icsa': level, 'ccsa': 8 * level}, index=dates)


def test_max_root_uses_effective_ar_polynomial_including_moving_mean():
    stable = {'const': 1., 'icsa_ar1': .5, 'icsa_ar2': .1, 'icsa_ar4': .05, 'icsa_4wma': .2, 'ccsa_lag2': 3.}
    assert max_root(stable) < 1
    # 4-week mean adds 0.25*m to lags 1-4: 0.9 + 0.1 + 0.25*0.4 sums past one.
    explosive = dict(stable, icsa_ar1=.9, icsa_ar2=.1, icsa_ar4=0., icsa_4wma=.4)
    assert max_root(explosive) > 1
    assert np.isnan(max_root({'const': 1.}))


def test_admissibility_bounds():
    assert admissible(250000., 400000.)
    assert not admissible(-1., 400000.)
    assert not admissible(0., 400000.)
    assert not admissible(800001., 400000.)
    assert not admissible(np.nan, 400000.)


def test_guard_falls_back_outside_ratio_band():
    assert guarded(210000., 200000.) == 210000.
    assert guarded(410000., 200000.) == 200000.
    assert guarded(90000., 200000.) == 200000.
    assert guarded(np.nan, 200000.) == 200000.


def test_direct_forecast_ignores_values_at_or_after_target_and_is_positive():
    panel = weekly()
    last = panel.index[-3]
    target = last + pd.Timedelta(weeks=2)
    base = direct_forecast(panel.loc[:last], target, '2015-01-01')
    changed = panel.copy()
    changed.loc[changed.index > last, ['icsa', 'ccsa']] = 1e9
    assert direct_forecast(changed.loc[:last], target, '2015-01-01') == pytest.approx(base)
    assert base > 0


def test_direct_forecast_training_pairs_end_at_last_known(monkeypatch):
    from labor.backtest import claims_stability as module
    panel = weekly()
    last = panel.index[-1]
    seen = []
    original = module.sm.OLS
    def capture(y, x):
        seen.append(y.index.max())
        return original(y, x)
    monkeypatch.setattr(module.sm, 'OLS', capture)
    direct_forecast(panel, last + pd.Timedelta(weeks=3), '2015-01-01')
    assert seen == [last - pd.Timedelta(weeks=3)]


def test_log_candidates_stay_positive_after_a_shock():
    panel = weekly()
    shock = panel.index[200:215]
    panel.loc[shock, 'icsa'] *= np.linspace(2, 25, len(shock))
    panel.loc[shock, 'ccsa'] *= np.linspace(2, 15, len(shock))
    config = core_config()
    last = panel.index[216]
    target = last + pd.Timedelta(weeks=5)
    for policy in ('log_core', 'log_huber'):
        model = fit_candidate(panel.loc[:last], last, config, policy)
        forecast = forecast_candidate(model, panel.loc[:last], target, policy)
        assert np.isfinite(forecast) and forecast > 0


def frame_for(scores):
    rows = []
    for window, per_policy in scores.items():
        for policy, mae in per_policy.items():
            for horizon in (28, 14, 7, 1):
                rows.append(dict(window=window, horizon=horizon, policy=policy, mae=mae, inadmissible=0))
    return pd.DataFrame(rows)


def test_gate_requires_every_dev_window_then_holdout_versus_baseline():
    dev = {'corrected_core': 50., 'last_known': 30., 'last_four_week_mean': 31., 'log_core': 40.}
    summary = frame_for({'dev_all': dev, 'dev_ex2020': dev, 'stress2020': dev,
                         'holdout': {'corrected_core': 20., 'last_known': 10., 'last_four_week_mean': 11., 'log_core': 10.4}})
    result = gate(summary, ['log_core', 'last_known'])
    assert result['log_core']['stage1'] and result['log_core']['stage2']
    assert result['last_known']['stage2']
    # 10.6 > 1.05 * 10 fails the baseline tolerance.
    summary.loc[(summary.window == 'holdout') & (summary.policy == 'log_core'), 'mae'] = 10.6
    assert not gate(summary, ['log_core'])['log_core']['stage2']
    # A single inadmissible development forecast fails stage 1.
    summary.loc[(summary.window == 'dev_all') & (summary.policy == 'last_known') & (summary.horizon == 1), 'inadmissible'] = 1
    assert not gate(summary, ['last_known'])['last_known']['stage1']


def test_score_uses_common_finite_cohort_and_counts_inadmissible():
    targets = pd.to_datetime(['2019-01-05', '2020-04-04', '2023-01-07'])
    panel = pd.DataFrame({'target_period': targets, 'horizon_days': 1, 'actual_first': [200., 300., 210.],
                          'known_max': [400.] * 3})
    for policy in POLICIES:
        panel[policy] = [210., 310., 200.]
    panel.loc[1, 'log_direct'] = np.nan
    panel.loc[0, 'corrected_core'] = -5.
    summary = score(panel)
    dev = summary[(summary.window == 'dev_all') & (summary.horizon == 1)].set_index('policy')
    assert (dev.n == 1).all()  # the 2020 row drops for every policy
    assert dev.loc['corrected_core', 'inadmissible'] == 1
    assert dev.loc['last_known', 'mae'] == 10.


def test_threshold_probabilities_use_only_prior_released_same_horizon_errors():
    from labor.backtest.claims_stability import threshold_probabilities
    targets = pd.date_range('2023-01-07', periods=6, freq='W-SAT')
    frame = pd.DataFrame({'target_period': targets, 'forecast_date': targets + pd.Timedelta(days=4),
                          'release_date': targets + pd.Timedelta(days=5), 'horizon_days': 1,
                          'actual_first': [110., 110., 110., 90., 90., 500.], 'log_huber': 100.})
    result = threshold_probabilities(frame, ['log_huber'], [105.], window=3, minimum=3)
    last = result[result.target_period == targets[-1]].iloc[0]
    # Prior errors ×1.1, ×0.9, ×0.9 (window 3): one of three exceeds 105; the 500 outcome is unseen.
    assert last.probability == pytest.approx(1 / 3)
    assert last.climatology == pytest.approx(1 / 3)
    assert last.event
    assert np.isnan(result.iloc[0].probability)
