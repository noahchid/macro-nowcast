import numpy as np
import pandas as pd
import pytest
from inflation.backtest.probability_validation import evaluate, summarize, POLICIES, PROB_THRESHOLDS


def fixture():
    dates=pd.date_range('2015-01-01',periods=48,freq='MS')
    frame=pd.DataFrame({'train_end':dates-pd.offsets.MonthBegin(), 'forecast_date':dates,
                        'horizon':1, 'predicted_headline':2.+np.sin(np.arange(48))*.2,
                        'actual_headline':2.+np.cos(np.arange(48))*.3})
    for threshold in PROB_THRESHOLDS: frame[f'prob_gt_{threshold:.2f}']=.25
    return frame


def test_later_labels_do_not_change_earlier_probabilities():
    frame=fixture();cutoff=frame.forecast_date.iloc[-3]
    original=evaluate(frame,eval_start=cutoff)
    changed=frame.copy();changed.loc[changed.forecast_date>=cutoff,'actual_headline']=100.
    perturbed=evaluate(changed,eval_start=cutoff)
    pd.testing.assert_frame_equal(original.loc[original.date==cutoff,POLICIES+['n_training_targets']],
                                  perturbed.loc[perturbed.date==cutoff,POLICIES+['n_training_targets']])


def test_all_policies_use_identical_finite_cohort_and_keep_zero_event_threshold():
    rows=[]
    for i in range(3):
        rows.append(dict(date=pd.Timestamp('2026-01-01')+pd.DateOffset(months=i),horizon=1,
                         threshold=4.,outcome=0.,**{policy:.1 for policy in POLICIES}))
    panel=pd.DataFrame(rows);panel.loc[0,'current_isotonic']=np.nan
    summary=summarize(panel)
    assert set(summary.n)=={2}
    assert set(summary.events)=={0}
    assert np.allclose(summary.brier,.01)


def test_reject_duplicate_targets_and_future_training_clock():
    frame=fixture()
    with pytest.raises(ValueError,match='Duplicate'): evaluate(pd.concat([frame,frame.iloc[:1]]))
    frame.loc[0,'train_end']=frame.loc[0,'forecast_date']
    with pytest.raises(ValueError,match='precede'): evaluate(frame)
