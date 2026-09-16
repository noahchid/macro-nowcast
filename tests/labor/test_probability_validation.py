import numpy as np
import pandas as pd
from labor.backtest.probability_validation import evaluate_cadence,common_summary


def panel():
    rows=[]
    for month in pd.date_range('2021-01-01',periods=16,freq='MS'):
        release=month+pd.offsets.MonthBegin()+pd.Timedelta(days=6)
        for days in [7,14]:
            rows.append({'target':'nfp','target_period':str(month.date()),'release_date':str(release.date()),'forecast_date':str((release-pd.Timedelta(days=days)).date()),
                         'days_to_release':days,'forecast':100.,'actual_first':110.,'model':'cadence',
                         'ci80_lower':90.,'ci80_upper':120.,'ci90_lower':80.,'ci90_upper':130.})
    return pd.DataFrame(rows)


def test_exact_horizon_history_and_strict_release_cutoff():
    frame=panel();frame.loc[frame.days_to_release==14,'forecast']=0.
    intervals,probs,_,_=evaluate_cadence(frame,{'nfp':[{'key':'gt100','direction':'gt','value':100}]},windows=(12,),min_history=2)
    exact=intervals[(intervals.method=='exact_horizon')&(intervals.target_period=='2022-04-01')&(intervals.horizon=='7')].iloc[0]
    assert exact.n_history==12 and exact.lower==exact.upper==110.
    assert exact.history_last_release<exact.forecast_date
    changed=frame.copy();changed.loc[changed.target_period=='2022-04-01','actual_first']=99999
    later=evaluate_cadence(changed,{'nfp':[{'key':'gt100','direction':'gt','value':100}]},windows=(12,),min_history=2)[1]
    keys=['target_period','forecast_date','method','window','threshold']
    before=probs[probs.target_period=='2022-04-01'].set_index(keys).probability
    after=later[later.target_period=='2022-04-01'].set_index(keys).probability
    pd.testing.assert_series_equal(before,after)


def test_common_denominators_exclude_missing_alternative():
    rows=[]
    for method in ['exact_horizon','prior_outcomes']:
        for day in ['2023-01-01','2023-02-01']:
            rows.append(dict(target='nfp',horizon='7',threshold='gt100',target_period=day,forecast_date=day,
                             method=method,window='24',production_comparable=True,brier=np.nan if method=='exact_horizon' and day=='2023-01-01' else .25,outcome=1.,probability=.5))
    summary=common_summary(pd.DataFrame(rows),'probability')
    assert (summary[summary['sample']=='since2023'].n_common==1).all()


def test_saved_bootstrap_endpoints_are_unchanged():
    frame=panel();intervals,_,_,_=evaluate_cadence(frame,{},windows=(12,),min_history=2)
    raw=intervals[intervals.method=='saved_raw_bootstrap']
    assert (raw[raw.level==.9].lower==80.).all()
    assert (raw[raw.level==.9].upper==130.).all()


def test_absent_method_row_is_not_a_common_forecast():
    rows=[]
    for method in ['exact_horizon','prior_outcomes']:
        for day in ['2023-01-01','2023-02-01']:
            if method=='exact_horizon' and day=='2023-01-01':continue
            rows.append(dict(target='nfp',horizon='7',threshold='gt100',target_period=day,forecast_date=day,
                             method=method,window='24',production_comparable=True,brier=.25,outcome=1.,probability=.5))
    summary=common_summary(pd.DataFrame(rows),'probability')
    assert (summary[summary['sample']=='since2023'].n_common==1).all()


def test_failed_model_status_disqualifies_saved_interval():
    frame=panel();frame['status']='missing_features'
    intervals,_,_,_=evaluate_cadence(frame,{},windows=(12,),min_history=2)
    raw=intervals[intervals.method=='saved_raw_bootstrap']
    assert raw.covered.isna().all() and raw.width.isna().all()


def test_absolute_rank_uses_absolute_errors_and_requested_rank():
    from labor.backtest.probability_validation import absolute_rank_intervals
    frame=panel();frame=frame[frame.days_to_release==7].copy()
    frame['forecast']=frame.actual_first-np.arange(1,len(frame)+1)*np.where(np.arange(len(frame))%2,1,-1)
    result=absolute_rank_intervals(frame,window=12,min_history=12)
    last=result[(result.target_period=='2022-04-01')&(result.level==.9)].iloc[0]
    assert last.n_history==12 and last['rank']==12
    assert last.history_last_release<last.forecast_date
    assert last.upper-last.lower==30.
    assert (last.upper+last.lower)/2==frame.iloc[-1].forecast


def test_absolute_rank_does_not_clip_unavailable_rank():
    from labor.backtest.probability_validation import absolute_rank_intervals
    frame=panel().iloc[:4]
    result=absolute_rank_intervals(frame,window=24,min_history=1)
    assert not result[result.n_history==1].empty
    assert (result[result.n_history==1].status=='rank_unavailable').all()
    assert result[result.n_history==1].lower.isna().all()


def test_absolute_rank_excludes_same_day_released_error():
    from labor.backtest.probability_validation import absolute_rank_intervals
    frame=panel();frame=frame[frame.days_to_release==7].copy()
    cutoff=frame.iloc[-1].forecast_date
    previous=frame.index[-2]
    frame.loc[previous,'release_date']=cutoff
    frame.loc[previous,'forecast_date']=str((pd.Timestamp(cutoff)-pd.Timedelta(days=7)).date())
    frame.loc[previous,'actual_first']=999999.
    full=absolute_rank_intervals(frame,window=12,min_history=12)
    without=absolute_rank_intervals(frame.drop(previous),window=12,min_history=12)
    assert full.iloc[-1].upper==without.iloc[-1].upper
    assert full.iloc[-1].history_last_release<cutoff
