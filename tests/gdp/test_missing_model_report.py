import numpy as np
import pandas as pd
import pytest
from gdp.backtest.missing_model_report import correct_saved_panel,interval_metrics


def panel():
    return pd.DataFrame({'quarter':['2023-Q1'],'nowcast':[1.5],'bridge':[2.],'factor':[4.],'kalman':[np.nan],
                         'bridge_weight':[.25],'factor_weight':[.25],'kalman_weight':[.5],
                         'actual_advance':[3.],'ci_lower':[1.],'ci_upper':[5.]})


def test_corrects_available_weight_without_recentered_intervals():
    frame=panel();out=correct_saved_panel(frame)
    assert out.corrected_nowcast.iloc[0]==3.
    assert frame.nowcast.iloc[0]==1.5
    pd.testing.assert_frame_equal(out[['ci_lower','ci_upper']],frame[['ci_lower','ci_upper']])
    assert interval_metrics(out).iloc[0].coverage==1.


def test_zero_missing_model_weight_does_not_change_point():
    frame=panel();frame['kalman_weight']=0;frame['bridge_weight']=.5;frame['factor_weight']=.5;frame['nowcast']=3.
    out=correct_saved_panel(frame)
    assert not out.affected.any()
    assert out.point_change.iloc[0]==0.


def test_rejects_already_renormalized_or_incompatible_saved_point():
    frame=panel();frame['nowcast']=3.
    with pytest.raises(ValueError,match='Stored point'):correct_saved_panel(frame)


def test_mechanical_conditional_center_change_preserves_width_and_bootstrap():
    frame=panel();frame['ci_lower_cond']=.5;frame['ci_upper_cond']=2.5
    out=correct_saved_panel(frame)
    assert out.conditional_original_midpoint_offset.iloc[0]==0.
    assert out.ci_lower_cond_recentered.iloc[0]==2.
    assert out.ci_upper_cond_recentered.iloc[0]==4.
    assert out.ci_lower.iloc[0]==1. and out.ci_upper.iloc[0]==5.
    scores=interval_metrics(out);original=scores[(scores['sample']=='affected')&(scores.interval=='conditional')].iloc[0]
    moved=scores[(scores['sample']=='affected')&(scores.interval=='conditional_mechanical_recenter')].iloc[0]
    assert original.mean_width==moved.mean_width==2.
    assert original.coverage==0. and moved.coverage==1.
