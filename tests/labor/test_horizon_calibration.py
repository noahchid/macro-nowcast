import numpy as np
import pandas as pd
import pytest
from labor.backtest.horizon_calibration import evaluate_panel, interval_score, select_history, _prepare


def panel():
    periods=pd.date_range('2022-01-01',periods=14,freq='MS')
    releases=periods+pd.offsets.MonthBegin(1)+pd.Timedelta(days=4)
    return pd.DataFrame(dict(target='nfp',target_period=periods,forecast_date=periods+pd.Timedelta(days=20),
        release_date=releases,days_to_release=(releases-periods-pd.Timedelta(days=20)).days,
        horizon='same',forecast=100.,actual_first=np.arange(14)+100.))


def test_interval_score_penalizes_misses_at_requested_level():
    assert interval_score(1,0,2,.8)==2
    assert interval_score(3,0,2,.8)==pytest.approx(12)


def test_release_day_and_own_target_cannot_enter_history():
    frame=_prepare(panel())
    current=frame.iloc[-1]
    cutoff=frame.iloc[-2].release_date
    known=select_history(frame,'nfp',current.target_period,cutoff,'exact_horizon','same',None)
    assert (known.release_date<cutoff).all()
    assert len(known)==12
    frame.loc[13,'release_date']=frame.loc[0,'release_date']
    known=select_history(frame,'nfp',current.target_period,current.forecast_date,'exact_horizon','same',None)
    assert current.target_period not in known.target_period.values


def test_minimum_unique_errors_and_probabilities_use_same_shifted_distribution():
    intervals, probs, summary=evaluate_panel(panel(),{'nfp':[{'key':'gt105','direction':'gt','value':105}]},windows=(12,),min_history=12)
    first=intervals[(intervals.method=='exact_horizon')&(intervals.target_period=='2022-12-01')]
    assert (first.status=='insufficient_history').all()
    ready=intervals[(intervals.method=='exact_horizon')&(intervals.target_period=='2023-01-01')&(intervals.level==.8)].iloc[0]
    assert ready.n_history==12
    assert ready.lower==pytest.approx(101.1)
    assert ready.upper==pytest.approx(109.9)
    probability=probs[(probs.method=='exact_horizon')&(probs.target_period=='2023-01-01')].iloc[0]
    assert probability.probability==.5


def test_pool_deduplicates_month_and_does_not_repair_last_missing_forecast():
    frame=panel().iloc[:2]
    later=frame.iloc[[0]].copy();later.forecast_date+=pd.Timedelta(days=1);later.forecast=np.nan;later.days_to_release-=1
    frame=_prepare(pd.concat([frame,later],ignore_index=True))
    known=select_history(frame,'nfp',pd.Timestamp('2023-01-01'),pd.Timestamp('2023-01-01'),'pooled','same',None)
    assert len(known)==1
    assert known.target_period.iloc[0]==pd.Timestamp('2022-02-01')


def test_duplicate_outcomes_rejected():
    frame=panel();outcomes=frame[['target','target_period','release_date','actual_first']]
    with pytest.raises(ValueError,match='one first release'):
        evaluate_panel(frame,{},outcomes=pd.concat([outcomes,outcomes.iloc[[0]]]))


@pytest.mark.parametrize('field,value', [('actual_first',999.),('release_date',pd.Timestamp('2025-01-01'))])
def test_inconsistent_target_outcome_rows_fail_closed(field,value):
    frame=panel();extra=frame.iloc[[0]].copy();extra.forecast_date+=pd.Timedelta(days=1)
    extra[field]=value;frame=pd.concat([frame,extra],ignore_index=True)
    frame.days_to_release=(frame.release_date-frame.forecast_date).dt.days
    with pytest.raises(ValueError,match='Inconsistent'):
        evaluate_panel(frame,{})


def test_incorrect_horizon_or_explicit_outcome_fails_closed():
    frame=panel();frame.loc[0,'days_to_release']=999
    with pytest.raises(ValueError,match='days_to_release'):
        evaluate_panel(frame,{})
    frame=panel();outcomes=frame[['target','target_period','release_date','actual_first']].copy()
    outcomes.loc[0,'actual_first']=999
    with pytest.raises(ValueError,match='Explicit outcomes disagree'):
        evaluate_panel(frame,{},outcomes=outcomes)


def test_common_score_excludes_dates_only_longer_outcome_baseline_can_score():
    frame=panel().iloc[10:].copy();outcomes=panel()[['target','target_period','release_date','actual_first']]
    _,_,summary=evaluate_panel(frame,{},outcomes=outcomes,windows=(12,),min_history=3)
    stats=summary['samples']['stress_all']['intervals']
    baseline=next(x for x in stats if x['method']=='prior_outcomes' and x['level']==.9)
    assert baseline['n_scored']==4
    assert baseline['common']['n_scored']==1
