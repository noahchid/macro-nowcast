import json
import numpy as np
import pandas as pd
import pytest

from labor.backtest.payroll_blend_report import apply_gate, build_comparison, summarize, BASELINES, MODELS
from labor.payroll_shadow import capture_payroll_shadow


def gate_panel():
    targets = pd.date_range('2020-01-01', periods=27, freq='MS')
    return pd.DataFrame({'target_period': targets, 'forecast_date': targets + pd.Timedelta(days=20),
                         'release_date': targets + pd.offsets.MonthBegin() + pd.Timedelta(days=4),
                         'days_to_release': 14, 'cadence': 100., 'cadence_mean3_25': 75., 'actual_first': 0.})


def test_gate_requires_released_distinct_months_and_same_horizon():
    data = gate_panel()
    out = apply_gate(data)
    assert out.loc[23, 'gate_weight'] == 0
    assert out.loc[24, 'gate_weight'] == .25
    data.loc[0, 'release_date'] = data.loc[24, 'forecast_date']
    assert apply_gate(data).loc[24, 'gate_weight'] == 0
    data = gate_panel()
    data.loc[0, 'days_to_release'] = 7
    assert apply_gate(data).loc[24, 'gate_weight'] == 0
    data = pd.concat([data, data.iloc[[1]]], ignore_index=True)
    assert apply_gate(data).loc[24, 'gate_weight'] == 0


def test_future_labels_do_not_change_prior_gate_and_missing_candidate_withheld():
    data = gate_panel()
    before = apply_gate(data)
    data.loc[24:, 'actual_first'] = 1e9
    after = apply_gate(data)
    pd.testing.assert_series_equal(before.loc[:24, 'cadence_gated25'], after.loc[:24, 'cadence_gated25'])
    data.loc[24, 'cadence_mean3_25'] = np.nan
    assert apply_gate(data).loc[24, 'cadence_gated25'] == 100


def test_pairing_rejects_duplicates_and_inconsistent_labels():
    data = pd.DataFrame({'target': ['nfp']*2, 'target_period': ['2023-08-01']*2,
                         'forecast_date': ['2023-08-20']*2, 'release_date': ['2023-09-01']*2,
                         'actual_first': [100, 101], 'days_to_release': [12]*2,
                         'production_eligible': [True]*2, 'model': MODELS,
                         'forecast': [80, 90], 'status': ['ok']*2})
    with pytest.raises(ValueError, match='metadata'):
        build_comparison(data, pd.DataFrame())
    with pytest.raises(ValueError, match='Duplicate'):
        build_comparison(pd.concat([data, data]), pd.DataFrame())
    data['actual_first'] = 100
    levels = pd.date_range('2023-01-01', periods=7, freq='MS')
    vintages = pd.DataFrame({'date': levels, 'realtime_start': levels + pd.offsets.MonthBegin(), 'value': np.arange(7)*10.})
    row = build_comparison(data, vintages).iloc[0]
    assert row.cadence_mean3_25 == 62.5
    data['forecast_date'] = data.release_date
    with pytest.raises(ValueError, match='prerelease'):
        build_comparison(data, vintages)


def test_all_policies_scored_on_same_finite_panel():
    data = gate_panel().iloc[:3].copy()
    for name in MODELS + BASELINES + [f'{m}_mean3_{w}' for m in MODELS for w in [25, 50]] + ['cadence_gated25']:
        data[name] = 100.
    data['production_eligible'] = True
    data.loc[0, 'mean6'] = np.nan
    common, summary = summarize(data)
    assert len(common) == 2
    assert set(summary.query("window == 'all' and horizon == 'all'").dates) == {2}


def test_shadow_captures_levels_and_excludes_target_without_changing_point():
    data = pd.DataFrame({'payems_level': np.arange(9)*10.}, index=pd.date_range('2023-01-01', periods=9, freq='MS'))
    shadow = capture_payroll_shadow(data, '2023-08', 100., '2023-08-20')
    assert shadow['reported_forecast'] == 100
    assert shadow['baselines']['mean3'] == 10
    assert shadow['fixed_blends']['mean3_25'] == 77.5
    data.loc['2023-08-01':, 'payems_level'] = 1e9
    assert capture_payroll_shadow(data, '2023-08', 100., '2023-08-20') == shadow
    data.loc['2023-07-01', 'payems_level'] = np.nan
    missing = capture_payroll_shadow(data, '2023-08', 100., '2023-08-20')
    assert missing['baselines']['mean3'] is None
    assert missing['fixed_blends']['mean3_25'] is None
    json.dumps(missing, allow_nan=False)
    empty = capture_payroll_shadow(pd.DataFrame(), '2023-08', 100., '2023-08-20')
    assert empty['baselines']['mean3'] is None


def test_invalid_optional_shadow_does_not_block_primary_forecasts():
    invalid = pd.DataFrame({'payems_level': [100, 110]}, index=pd.to_datetime(['2023-07-01']*2))
    result = capture_payroll_shadow(invalid, '2023-08', 100., '2023-08-20')
    assert result['status'] == 'unavailable'
    assert result['error_type'] == 'ValueError'
