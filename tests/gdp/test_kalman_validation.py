import numpy as np
import pandas as pd
import pytest
from gdp.backtest.kalman_validation import select_grid, gdp_baselines, calibrate, POLICIES


def test_grid_selection_ignores_outcomes_and_excludes_release_day():
    frame=pd.DataFrame({'quarter':['2024-Q1']*4,'ref_date':['2024-03-01','2024-03-15','2024-04-10','2024-04-24'],
                        'days_to_release':[54,40,14,0],'actual_advance':[100]*4})
    grid=select_grid(frame)
    assert grid.ref_date.tolist()==['2024-03-15','2024-04-10']
    frame.actual_advance=-100
    assert select_grid(frame).ref_date.tolist()==grid.ref_date.tolist()
    with pytest.raises(ValueError,match='Duplicate'):
        select_grid(pd.concat([frame,frame]))


def test_baseline_does_not_use_target_and_requires_calendar_history():
    target=pd.Timestamp('2024-01-01')
    frame=pd.DataFrame({'gdp_growth':[1.,2.,3.,4.,999.]}, index=pd.date_range('2023-01-01',periods=5,freq='QS'))
    assert gdp_baselines(frame,target)==(4.,2.5)
    last,mean=gdp_baselines(frame.drop(pd.Timestamp('2023-07-01')),target)
    assert last==4 and np.isnan(mean)


def panel():
    dates=pd.date_range('2019-01-01',periods=12,freq='QS')
    out=pd.DataFrame({'quarter':[str(d.to_period('Q')).replace('Q','-Q') for d in dates],
                      'ref_date':dates+pd.Timedelta(days=80),'release_date':dates+pd.Timedelta(days=110),
                      'screen_horizon':14,'actual_advance':3.})
    for p in POLICIES:out[p]=1.
    return out


def test_calibration_uses_released_same_horizon_errors_and_correct_sign():
    frame=panel();result=calibrate(frame)
    current=result[result.quarter==frame.quarter.iloc[-1]]
    assert (current.lower==3.).all() and (current.upper==3.).all()
    assert (current.latest_outcome<current.ref_date).all()
    changed=frame.copy();changed.loc[11,'actual_advance']=999.
    pd.testing.assert_series_equal(calibrate(changed).lower,result.lower)
    changed=frame.copy();changed.loc[10,'release_date']=frame.ref_date.iloc[-1]
    changed.loc[10,'actual_advance']=999.
    assert (calibrate(changed).tail(5).upper==3.).all()
    changed.loc[:3,'screen_horizon']=45
    assert calibrate(changed).tail(5).lower.isna().all()
