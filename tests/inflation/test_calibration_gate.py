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
