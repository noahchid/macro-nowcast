"""Release-causal scoring pieces of labor.backtest.unemployment_move."""
import numpy as np
import pandas as pd
import pytest

from labor.backtest import unemployment_move as um


def _vintages(rows):
    return pd.DataFrame(rows, columns=['date', 'realtime_start', 'value']).assign(
        date=lambda f: pd.to_datetime(f.date), realtime_start=lambda f: pd.to_datetime(f.realtime_start))


def test_move_label_uses_same_vintage_prior_month():
    # December first printed 4.0, revised to 4.1 in January's release (annual
    # seasonal revision). The published January change is 4.2 - 4.1 = +0.1.
    frame = _vintages([('2024-11-01', '2024-12-06', 4.0), ('2024-12-01', '2025-01-10', 4.0),
                       ('2024-12-01', '2025-02-07', 4.1), ('2025-01-01', '2025-02-07', 4.2)])
    out = um.move_outcomes(frame, '2025-03-01', '2024-12-01').set_index('target_period')
    assert out.loc['2025-01-01', 'prior_same_vintage'] == pytest.approx(4.1)
    assert out.loc['2025-01-01', 'actual_move'] == 1
    assert out.loc['2024-12-01', 'actual_move'] == 0


def test_missing_prior_month_leaves_label_missing():
    frame = _vintages([('2025-09-01', '2025-11-20', 4.4), ('2025-11-01', '2025-12-16', 4.6)])
    out = um.move_outcomes(frame, '2026-01-01', '2025-09-01').set_index('target_period')
    assert np.isnan(out.loc['2025-11-01', 'actual_move'])


def test_weekday_grid_stops_before_release():
    outcomes = pd.DataFrame({'target_period': [pd.Timestamp('2024-03-01')],
                             'release_date': [pd.Timestamp('2024-03-29')]})
    tasks = um.build_tasks(outcomes, 'weekday_emissions')
    assert tasks.forecast_date.max() < pd.Timestamp('2024-03-29')
    assert (tasks.forecast_date.dt.dayofweek < 5).all() and tasks.production_comparable.all()
    grid = um.build_tasks(outcomes.assign(release_date=pd.Timestamp('2024-04-05')), 'release_horizons')
    assert sorted(grid.days_to_release) == [1, 7, 14, 28]
    assert not grid.set_index('days_to_release').loc[1, 'production_comparable']


def test_level_move_probs_round_to_tick():
    probs = um.level_move_probs(samples=np.array([3.94, 3.96, 4.0, 4.04, 4.06]), anchor=4.0)
    assert probs == pytest.approx({'down': 0.2, 'flat': 0.6, 'up': 0.2})
    assert um.level_move_probs(samples=np.array([4.0]), anchor=np.nan) == {}


def test_markov_and_climatology():
    labels = pd.Series([1, 1, 0, -1, -1, -1, 1], dtype=float)
    clim = um.climatology(labels)
    assert clim['down'] == pytest.approx(3 / 7)
    after_down = um.markov_lag1(labels, -1, alpha=0)
    assert after_down == pytest.approx({'down': 2 / 3, 'flat': 0.0, 'up': 1 / 3})
    assert um.markov_lag1(labels, np.nan) == {}


def test_scores_and_log_floor():
    frame = pd.DataFrame({'actual_move': [1.0, 0.0]})
    for method in um.PROB_METHODS:
        for name, value in {'down': 0.0, 'flat': 0.5, 'up': 0.5}.items():
            frame[f'{method}_{name}'] = value
    frame.loc[1, 'no_change_flat'] = 1.0
    frame.loc[1, 'no_change_up'] = 0.0
    scores = um.score(frame).set_index(['method', 'row'])
    assert scores.loc[('climatology', 0), 'brier'] == pytest.approx(0.5)
    assert scores.loc[('climatology', 0), 'log'] == pytest.approx(np.log(2))
    assert scores.loc[('climatology', 0), 'rps'] == pytest.approx(0.25)
    assert scores.loc[('no_change', 1), 'brier'] == pytest.approx(0.0)
    frame.loc[0, 'move_logit_up'] = 0.0
    frame.loc[0, 'move_logit_flat'] = 1.0
    floored = um.score(frame).set_index(['method', 'row']).loc[('move_logit', 0)]
    assert floored.log_floored and floored.log == pytest.approx(-np.log(um.LOG_FLOOR))


def test_block_bootstrap_brackets_mean():
    rng = np.random.default_rng(0)
    diffs = pd.Series(rng.normal(-0.05, 0.1, 80))
    lo, hi, share = um.block_bootstrap(diffs)
    assert lo < diffs.mean() < hi and 0 <= share <= 1


def test_calibrated_production_uses_only_released_receipts():
    months = pd.date_range('2018-01-01', periods=40, freq='MS')
    rows = []
    for m in months:
        release = m + pd.DateOffset(months=1) + pd.Timedelta(days=4)
        rows.append(dict(target_period=m, release_date=release, forecast_date=m + pd.Timedelta(days=20),
                         production_comparable=True, production_forecast=4.0, actual_first=4.1, anchor=4.0,
                         production_bootstrap_down=0.1, production_bootstrap_flat=0.2, production_bootstrap_up=0.7))
    frame = um.calibrated_production(pd.DataFrame(rows))
    # Bank: earlier months released strictly before the forecast date, ex-COVID.
    covid = frame.target_period.between('2020-03-01', '2020-06-01')
    expected = [int(((frame.release_date < d) & (frame.target_period < p) & ~covid).sum())
                for d, p in zip(frame.forecast_date, frame.target_period)]
    assert expected[1] == 1 and expected[-1] == len(months) - 1 - 4
    assert frame.production_calibration_errors.tolist() == expected
    early, late = frame.iloc[5], frame.iloc[-1]
    assert early.production_probability_source == 'raw_bootstrap' and early.production_up == pytest.approx(0.7)
    assert late.production_probability_source == 'reconstructed_pooled_oos'
    assert late.production_down + late.production_flat + late.production_up == pytest.approx(1.0)
