"""Gate verdict must not waive a failed threshold just because coverage passes."""
import numpy as np
import pandas as pd
import pytest

from inflation.backtest.calibration_validation import passes_gate, PROB_THRESHOLDS


def passing_table():
    rows = [{'series': series, 'metric': f'coverage_{level}', 'before': .5, 'after': value}
            for series in ('headline', 'core') for level, value in ((90,.9),(80,.8))]
    rows += [{'series':'headline','metric':f'brier_gt_{threshold:.2f}', 'before':.2, 'after':.1}
             for threshold in PROB_THRESHOLDS]
    return pd.DataFrame(rows)


def test_passing_coverage_cannot_hide_one_regressing_threshold():
    frame=passing_table()
    assert passes_gate(frame)
    frame.loc[frame.index[-1],'after']=.21
    assert not passes_gate(frame)


@pytest.mark.parametrize('value', [np.nan,np.inf,-np.inf])
def test_nonfinite_probability_metric_fails(value):
    frame=passing_table();frame.loc[frame.index[-1],'before']=value
    assert not passes_gate(frame)


@pytest.mark.parametrize('value', [.79,.99,np.nan])
def test_coverage_requirement_still_enforced(value):
    frame=passing_table();frame.loc[0,'after']=value
    assert not passes_gate(frame)


def test_missing_or_duplicate_threshold_cannot_pass():
    frame=passing_table()
    assert not passes_gate(frame.iloc[:-1])
    assert not passes_gate(pd.concat([frame,frame.iloc[-1:]]))
    assert not passes_gate(pd.DataFrame())


def paired_fixture():
    dates = pd.date_range('2025-01-01', periods=3, freq='MS')
    base = pd.DataFrame({'forecast_date': dates, 'train_end': dates-pd.offsets.MonthBegin(), 'horizon': 1})
    detail = pd.DataFrame({'date': dates, 'known_time': base.train_end, 'horizon': 1, 'actual': 2., 'forecast': 2.})
    for s in ['headline', 'core']:
        for field, value in [('actual', 2.), ('predicted', 2.)]:
            base[f'{field}_{s}'] = value
        base[f'{s}_lower'] = 1.
        base[f'{s}_upper'] = 3.
    for conf in [.9, .8]:
        detail[f'lower_{conf}'] = 1.
        detail[f'upper_{conf}'] = 3.
    for c in PROB_THRESHOLDS:
        base[f'prob_gt_{c:.2f}'] = .2
        detail[f'cal_prob_{c}'] = .2
    return base, {'headline': detail.copy(), 'core': detail.copy()}


def test_pairing_uses_all_fields_and_rejects_bad_keys_and_labels():
    from inflation.backtest.calibration_validation import paired_evaluation
    base, details = paired_fixture()
    details['headline'].loc[0, 'cal_prob_4.0'] = np.nan
    details['core'].loc[1, 'lower_0.8'] = np.nan
    paired, output, audit = paired_evaluation(base, details, '2025-01-01')
    assert len(paired) == len(output['headline']) == len(output['core']) == 1
    assert audit == {'requested_rows': 3, 'paired_rows': 1, 'excluded_rows': 2}
    assert output['headline']['covered_0.9'].iloc[0] == 1
    with pytest.raises(ValueError, match='Duplicate'):
        paired_evaluation(pd.concat([base, base]), details, '2025-01-01')
    details['core'].loc[2, 'actual'] = 999
    with pytest.raises(ValueError, match='actuals'):
        paired_evaluation(base, details, '2025-01-01')


def test_climatology_cannot_see_intermediate_target_outcomes():
    from inflation.backtest.calibration_validation import _climatology_brier
    data = pd.DataFrame({'forecast_date': pd.to_datetime(['2024-01-01', '2024-02-01', '2024-04-01']),
                         'train_end': pd.to_datetime(['2023-10-01', '2023-11-01', '2024-01-01']),
                         'horizon': [3]*3, 'actual_headline': [1., 99., 1.]})
    assert _climatology_brier(data, [False, False, True], 2.) == 0
    data.loc[1, 'actual_headline'] = -999
    assert _climatology_brier(data, [False, False, True], 2.) == 0


def test_incomplete_cohort_cannot_earn_gate_pass():
    table = passing_table().assign(n=69, excluded_n=0)
    assert passes_gate(table)
    table['excluded_n'] = 1
    assert not passes_gate(table)
    table['excluded_n'] = 0
    table['n'] = 0
    assert not passes_gate(table)
