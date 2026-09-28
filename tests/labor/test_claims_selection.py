import copy
import numpy as np
import pandas as pd
from labor.backtest.claims_selection import paired_fit, bands, POLICIES, FINANCE
from labor.models.model_registry import build_target_configs


def test_financial_control_uses_identical_training_weeks(monkeypatch):
    from labor.backtest import claims_selection as module
    rng=np.random.default_rng(7)
    dates=pd.date_range('2022-01-01',periods=160,freq='W-SAT')
    data=pd.DataFrame({'icsa':200000+rng.normal(0,10000,160),'ccsa':1800000+rng.normal(0,100000,160)},index=dates)
    for name in FINANCE:
        data[name]=rng.normal(2,1,160)
        data.loc[dates[:80],name]=np.nan
    core=copy.deepcopy(build_target_configs()['icsa'])
    core.predictors=[p for p in core.predictors if p.get('source')!='daily']
    core.model_scale,core.estimator='level','ols'
    full=copy.deepcopy(core)
    full.predictors += [{'name':name,'source':'daily','lag':1,'transform':'weekly_avg'} for name in FINANCE]
    original=module.sm.OLS;seen=[]
    def capture(y,x):
        seen.append(y.index.copy())
        return original(y,x)
    monkeypatch.setattr(module.sm,'OLS',capture)
    result=paired_fit(core,full,data,dates[-1]+pd.Timedelta(days=7),data)
    assert len(seen)==2 and seen[0].equals(seen[1])
    assert result['matched_n']==len(seen[0])==79
    assert seen[0].min()==dates[81]
    assert np.isfinite([result['matched_core'],result['matched_financial']]).all()
    result=paired_fit(core,full,data.iloc[:100],dates[100],data.iloc[:100])
    assert np.isnan(result['matched_core']) and np.isnan(result['matched_financial'])


def test_error_bands_exclude_future_same_day_and_other_horizons():
    targets=pd.date_range('2023-01-07',periods=8,freq='W-SAT')
    frame=pd.DataFrame({'target_period':targets,'forecast_date':targets+pd.Timedelta(days=4),
                        'release_date':targets+pd.Timedelta(days=5),'horizon_days':1,'actual_first':120.})
    for policy in POLICIES:frame[policy]=100.
    result=bands(frame,POLICIES,window=4,minimum=3)
    assert (result.tail(len(POLICIES)).lower==120).all()
    assert (result.tail(len(POLICIES)).latest_outcome<frame.forecast_date.iloc[-1]).all()
    frame.loc[7,'actual_first']=999999
    pd.testing.assert_series_equal(bands(frame,POLICIES,window=4,minimum=3).lower,result.lower)
    frame.loc[6,'release_date']=frame.forecast_date.iloc[-1]
    frame.loc[6,'actual_first']=999999
    assert (bands(frame,POLICIES,window=4,minimum=3).tail(len(POLICIES)).upper==120).all()
    frame.loc[:4,'horizon_days']=28
    assert bands(frame,POLICIES,window=4,minimum=3).tail(len(POLICIES)).lower.isna().all()
