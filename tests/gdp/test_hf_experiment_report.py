import json
import numpy as np
import pandas as pd
import pytest
from gdp.backtest.hf_experiment_report import NAMES, run, paired_bootstrap, intervals, hf_diagnostics


def fixture(folder):
    frame = pd.DataFrame({'quarter': ['2022-Q4', '2022-Q4', '2023-Q1', '2023-Q1'],
        'ref_date': ['2023-01-10', '2023-01-11', '2023-04-10', '2023-04-11'],
        'days_to_release': [1, 0, 1, 0], 'actual_advance': [2., 2., 3., 3.],
        'nowcast': [1., 100., 1., 100.], 'bridge': [1., 100., 1., 100.],
        'ci_lower': [0., 0., 0., 0.], 'ci_upper': [4., 4., 4., 4.]})
    for name in NAMES:
        frame.to_csv(folder/f'{name}.csv', index=False)
    return frame


def test_report_excludes_release_day_and_handles_empty_horizons(tmp_path):
    fixture(tmp_path)
    summary = run(tmp_path, draws=20)
    assert summary['common_pre_release_dates'] == 2
    assert summary['release_day_or_later_excluded'] == 2
    baseline = summary['experiments']['baseline']
    assert baseline['all']['headline']['mae'] == 1.5
    assert baseline['development_ex_covid_before_2023']['headline']['mae'] == 1
    assert baseline['since_2023']['headline']['mae'] == 2
    assert baseline['all']['horizons']['46+d']['headline']['mae'] is None
    assert baseline['all']['conditional']['coverage'] is None
    assert summary['paired_quarter_bootstrap']['off']['all']['headline']['descriptive_90pct_interval'] == [0., 0.]
    json.loads((tmp_path/'experiment_summary.json').read_text())


def test_report_rejects_grid_mismatch_instead_of_silent_intersection(tmp_path):
    frame = fixture(tmp_path)
    frame.iloc[:-1].to_csv(tmp_path/'off.csv', index=False)
    with pytest.raises(ValueError, match='grid differs'):
        run(tmp_path, draws=20)


def test_report_rejects_changed_target_vintage(tmp_path):
    frame = fixture(tmp_path)
    frame.loc[0, 'actual_advance'] = 9
    frame.to_csv(tmp_path/'half.csv', index=False)
    with pytest.raises(ValueError, match='actual_advance differs'):
        run(tmp_path, draws=20)


def test_paired_bootstrap_only_uses_finite_paired_forecasts(tmp_path):
    baseline = fixture(tmp_path).iloc[[0, 2]].copy()
    candidate = baseline.copy()
    candidate['nowcast'] = [2., np.nan]
    result = paired_bootstrap(baseline, candidate, 'nowcast', draws=100)
    assert result['n_expected'] == 2
    assert result['n_paired'] == 1
    assert result['quarters'] == 1
    assert result['mae_change_candidate_minus_baseline'] == -1
    assert result['descriptive_90pct_interval'] == [-1., -1.]


def test_intervals_exclude_reversed_bounds_and_keep_expected_count():
    frame = pd.DataFrame({'lo': [0., 3., np.nan], 'hi': [2., 1., 3.], 'actual_advance': [1., 2., 2.]})
    result = intervals(frame, 'lo', 'hi')
    assert result['n_expected'] == 3
    assert result['n'] == 1
    assert result['invalid_bounds'] == 1
    assert result['coverage'] == 1


def test_hf_diagnostics_preserves_raw_and_per_feature_names():
    frame = pd.DataFrame({'hf_diagnostics': [json.dumps({'pce': {'raw': 3., 'capped': True,
        'features': {'oil': -.5}}}), 'not-json']})
    result = hf_diagnostics(frame)['hf_diagnostics']
    assert result['malformed_rows'] == 1
    assert result['fields']['pce.raw']['mean'] == 3
    assert result['fields']['pce.capped']['mean'] == 1
    assert result['fields']['pce.features.oil']['mean'] == -.5
