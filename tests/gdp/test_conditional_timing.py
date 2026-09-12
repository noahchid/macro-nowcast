import numpy as np
import pandas as pd
import pytest
from gdp.nowcast.calibration import conditional_interval, fit_conditional_scale, conditional_band


def example():
    return pd.DataFrame(dict(quarter=['2024-Q3','2024-Q4','2025-Q1','2025-Q1','2025-Q1'],
        ref_date=['2024-09-20','2024-12-20','2025-03-20','2025-04-15','2025-04-16'],
        release_date=['2024-10-30','2025-04-15','2025-04-30','2025-04-30','2025-04-30'],
        nowcast=[4.,0.,3.,3.,3.], actual_advance=[2.,100.,4.,4.,4.],
        bridge=[1.,1.,1.,1.,1.],factor=[3.,3.,3.,3.,3.],kalman=[np.nan]*5,
        ci_lower=[-20.]*5,ci_upper=[20.]*5),index=[8,5,4,2,1])


def test_delayed_release_never_enters_early_or_release_day_history():
    frame=example(); result=conditional_interval(frame,min_obs=1,smooth_span=1)
    assert result.conditional_history_rows.tolist()==[0,1,1,1,2]
    altered=frame.copy();altered.loc[5,'actual_advance']=1000.
    changed=conditional_interval(altered,min_obs=1,smooth_span=1)
    np.testing.assert_array_equal(result.loc[[4,2],'band_cond'],changed.loc[[4,2],'band_cond'])
    assert result.loc[1,'band_cond'] != changed.loc[1,'band_cond']
    assert result.index.equals(frame.index)


def test_current_target_outcomes_never_used_and_order_stable():
    frame=example(); baseline=conditional_interval(frame,min_obs=1)
    changed=frame.copy();changed.loc[changed.quarter=='2025-Q1','actual_advance']=999.
    result=conditional_interval(changed,min_obs=1)
    np.testing.assert_array_equal(baseline.band_cond,result.band_cond)
    shuffled=conditional_interval(frame.sample(frac=1,random_state=7),min_obs=1)
    pd.testing.assert_series_equal(baseline.band_cond.sort_index(),shuffled.band_cond.sort_index())


def test_historical_postrelease_or_missing_timing_excluded():
    frame=example();frame.loc[8,'ref_date']='2024-10-30'  # Same-day outcome not forecast.
    result=conditional_interval(frame,min_obs=1)
    assert result.loc[4,'conditional_history_rows']==0
    assert result.loc[4,'ci_lower_cond']==frame.loc[4,'ci_lower']
    missing=conditional_interval(example().drop(columns=['release_date']),min_obs=1)
    assert (missing.conditional_history_rows==0).all()
    assert (missing.ci_lower_cond==missing.ci_lower).all()


def test_derived_dates_and_conflicts_fail_closed():
    frame=example();frame['days_to_release']=(pd.to_datetime(frame.release_date)-pd.to_datetime(frame.ref_date)).dt.days
    explicit=conditional_interval(frame,min_obs=1)
    derived=conditional_interval(frame.drop(columns='release_date'),min_obs=1)
    pd.testing.assert_series_equal(explicit.band_cond,derived.band_cond)
    frame.loc[8,'days_to_release']=0  # Contradicts actual release date.
    result=conditional_interval(frame,min_obs=1)
    assert result.loc[4,'conditional_history_rows']==0
    frame.loc[8,'days_to_release']=-1
    frame=frame.drop(columns='release_date')
    assert conditional_interval(frame,min_obs=1).loc[4,'conditional_history_rows']==0


def test_unique_quarter_gate_and_duplicate_keys():
    frame=example();gated=conditional_interval(frame,min_obs=1,min_quarters=2)
    assert gated.loc[4,'conditional_status']=='bootstrap_insufficient_history'
    assert gated.loc[1,'conditional_status']=='conditional_released_history'
    with pytest.raises(ValueError,match='Duplicate'):
        conditional_interval(pd.concat([frame,frame.iloc[[0]]]))


def test_zero_error_scale_is_finite_and_timing_falls_back_safely():
    params=fit_conditional_scale(np.zeros(12),np.arange(12.))
    assert all(np.isfinite(value) for value in params.values())
    assert conditional_band(2.,params)==0.
    mixed=fit_conditional_scale(np.r_[np.zeros(11),1.],np.arange(12.),floor_frac=0)
    assert all(np.isfinite(value) for value in mixed.values())
    frame=example();frame.loc[[8,5],'actual_advance']=frame.loc[[8,5],'nowcast']
    result=conditional_interval(frame,min_obs=1)
    assert result.loc[1,'conditional_status']=='bootstrap_degenerate_scale'
    assert result.loc[1,'ci_lower_cond']==frame.loc[1,'ci_lower']


def test_current_missing_release_and_conflicting_target_dates_fail_closed():
    frame=example(); frame.loc[1,'release_date']=None
    result=conditional_interval(frame,min_obs=1)
    assert result.loc[1,'conditional_status']=='bootstrap_missing_timing'
    assert result.loc[1,'ci_lower_cond']==frame.loc[1,'ci_lower']
    frame=example()
    other=frame.iloc[[0]].copy()
    other.index=[99]
    other.loc[99,'ref_date']='2024-09-21'
    other.loc[99,'release_date']='2024-10-29'
    result=conditional_interval(pd.concat([frame,other]),min_obs=1)
    assert result.loc[8,'conditional_status']=='bootstrap_missing_timing'
    assert result.loc[99,'conditional_status']=='bootstrap_missing_timing'
    assert result.loc[4,'conditional_history_rows']==0
