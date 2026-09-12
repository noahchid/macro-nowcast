"""Scoring contracts for matched vintage development forecasts."""
import numpy as np
import pandas as pd
import pytest

from gdp.backtest.vintage_replay import score_comparison


def comparison_frames():
    baseline = pd.DataFrame({
        'quarter': ['2022-Q4', '2023-Q1', '2023-Q1'],
        'ref_date': ['2023-01-20', '2023-04-20', '2023-04-27'],
        'days_to_release': [7, 7, 0], 'actual_advance': [2., 3., 3.],
        'nowcast': [1., 4., 1000.], 'bridge': [1., 4., 1000.],
        'factor': [1., 4., 1000.], 'kalman': [1., 4., 1000.],
        'ci_lower': [0., 2., 999.], 'ci_upper': [3., 5., 1001.],
    })
    return baseline, baseline.copy(deep=True)


def test_vintage_scores_preserve_missing_dates_but_pair_only_finite_prerelease_points():
    baseline, candidate = comparison_frames()
    candidate.loc[0, ['nowcast', 'bridge', 'factor', 'kalman']] = np.nan
    candidate.loc[1, 'nowcast'] = 3.
    candidate.loc[2, 'nowcast'] = -1000.
    scores = score_comparison(baseline, candidate.iloc[::-1])
    all_rows = scores['all_prerelease']
    assert all_rows['attempted'] == 2 and all_rows['paired_dates'] == 1
    assert all_rows['revised_lag_baseline']['point']['mae'] == 1.
    assert all_rows['input_vintage']['point']['mae'] == 0.
    assert all_rows['input_vintage']['missing_headline'] == 1
    assert all_rows['input_vintage']['missing_by_model']['bridge'] == 1
    assert scores['before_2023']['paired_dates'] == 0
    assert scores['since_2023']['paired_dates'] == 1
    assert scores['1_7d']['paired_dates'] == 1


@pytest.mark.parametrize('change', ['target', 'grid'])
def test_vintage_comparison_rejects_changed_targets_or_reference_grid(change):
    baseline, candidate = comparison_frames()
    if change == 'target': candidate.loc[0, 'actual_advance'] += 1.
    else: candidate.loc[0, 'ref_date'] = '2023-01-19'
    with pytest.raises(AssertionError):
        score_comparison(baseline, candidate)


def test_interval_scores_share_valid_band_cohort_and_infinite_points_count_missing():
    baseline, candidate = comparison_frames()
    candidate.loc[0, 'ci_lower'] = np.nan
    scores = score_comparison(baseline, candidate)['all_prerelease']
    assert scores['paired_dates'] == 2 and scores['paired_interval_dates'] == 1
    for policy in ['revised_lag_baseline', 'input_vintage']:
        assert scores[policy]['bootstrap90']['n'] == 1
        assert scores[policy]['bootstrap90']['mean_width'] == 3.
    candidate.loc[0, 'nowcast'] = np.inf
    scores = score_comparison(baseline, candidate)['all_prerelease']
    assert scores['input_vintage']['missing_headline'] == 1
    assert scores['paired_dates'] == 1
