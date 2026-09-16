import numpy as np
import pandas as pd
import pytest
from labor.backtest.payroll_baselines import payroll_baselines,MODELS


def panel():
    months=pd.date_range('2023-01-01',periods=7,freq='MS')
    return pd.DataFrame({'date':months,'realtime_start':months+pd.offsets.MonthBegin()+pd.Timedelta(days=4),
                         'value':[1000.,1010.,1030.,1060.,1100.,1150.,1210.]})


def test_exact_formulas_and_two_month_horizon():
    forecasts,audit=payroll_baselines(panel(),'2023-08','2023-08-06')
    assert forecasts['last_change']==60
    assert forecasts['mean3']==forecasts['median3']==50
    assert forecasts['mean6']==35
    assert forecasts['dampedtrend']==65
    assert forecasts['lineartrend6']==pytest.approx(np.polyfit(range(6),[1010,1030,1060,1100,1150,1210],1)[0])
    assert audit['steps']==1 and audit['nvalid']==6 and audit['last_reference']=='2023-07-01'
    second,secondaudit=payroll_baselines(panel(),'2023-09','2023-08-06')
    assert second==forecasts and secondaudit['steps']==2
    far,audit=payroll_baselines(panel(),'2023-10','2023-08-06')
    assert all(np.isnan(v) for v in far.values()) and audit['status']=='unsupported_horizon'


def test_future_and_same_day_vintages_and_target_month_excluded():
    frame=panel();extras=pd.DataFrame({'date':pd.to_datetime(['2023-07-01','2023-08-01','2023-07-01']),
          'realtime_start':pd.to_datetime(['2023-08-06','2023-08-01','2023-09-01']),'value':[9999,8888,7777]})
    forecasts,audit=payroll_baselines(pd.concat([extras,frame]),'2023-08','2023-08-06')
    assert forecasts['last_change']==60 and audit['latest_release_used']=='2023-08-05'


def test_tombstone_not_replaced_with_old_value_or_newer_revision():
    frame=panel();extra=pd.DataFrame({'date':pd.to_datetime(['2023-07-01','2023-07-01']),
          'realtime_start':pd.to_datetime(['2023-08-06','2023-08-20']),'value':[np.nan,9999]})
    forecasts,audit=payroll_baselines(pd.concat([frame,extra]),'2023-08','2023-08-07')
    assert all(np.isnan(v) for v in forecasts.values())
    assert audit['last_reference']=='2023-07-01' and audit['latest_level_missing']
    assert audit['latest_release_used']=='2023-08-06'


def test_calendar_gap_never_compresses_changes_or_trend():
    frame=panel().drop(index=4)
    forecasts,audit=payroll_baselines(frame,'2023-08','2023-08-06')
    assert forecasts['last_change']==60
    assert all(np.isnan(forecasts[k]) for k in MODELS if k!='last_change')
    assert audit['status']=='partial'


def test_target_month_tombstone_does_not_contaminate_prior_months():
    frame=panel();extra=pd.DataFrame({'date':[pd.Timestamp('2023-08-01')],'realtime_start':[pd.Timestamp('2023-08-02')],'value':[np.nan]})
    forecasts,audit=payroll_baselines(pd.concat([frame,extra]),'2023-08','2023-08-06')
    assert forecasts['mean3']==50 and audit['last_reference']=='2023-07-01'


def test_duplicates_identical_allowed_conflicting_including_missing_rejected():
    frame=panel();forecasts,_=payroll_baselines(pd.concat([frame,frame]),'2023-08','2023-08-06')
    assert forecasts['mean3']==50
    duplicate=frame.tail(1).copy();duplicate['value']=np.nan
    with pytest.raises(ValueError,match='Conflicting duplicate'):
        payroll_baselines(pd.concat([frame,duplicate]),'2023-08','2023-08-06')


def test_revision_changes_both_adjacent_levels_in_same_asof_calendar():
    frame=panel();revision=frame.iloc[[5]].copy();revision['realtime_start']=pd.Timestamp('2023-08-04');revision['value']=1160.
    forecasts,_=payroll_baselines(pd.concat([frame,revision]),'2023-08','2023-08-06')
    assert forecasts['last_change']==50 and forecasts['mean3']==50


def test_live_kernel_matches_vintage_math_without_fabricating_release_dates():
    from labor.backtest.payroll_baselines import baselines_from_levels
    frame=panel();series=frame.set_index('date').value
    kernel,audit=baselines_from_levels(series,'2023-08')
    vintage,_=payroll_baselines(frame,'2023-08','2023-08-06')
    assert kernel==vintage and audit['latest_release_used'] is None
    with pytest.raises(ValueError,match='Duplicate'):
        baselines_from_levels(pd.concat([series,series.tail(1)]),'2023-08')
