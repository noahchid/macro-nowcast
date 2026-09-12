import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from gdp.backtest.cadence import ScheduledGDPFits, next_opportunity, schedule_dates


def snapshots(ref):
    monthly=pd.DataFrame({'x': 9. if ref>=pd.Timestamp('2016-01-20') else 1.},
                         index=pd.date_range('2005-01-01','2015-12-01',freq='MS'))
    quarterly=pd.DataFrame({'gdp_growth':2.,'goods_growth':3.},index=pd.date_range('2005-01-01','2015-07-01',freq='QS'))
    if ref>=pd.Timestamp('2016-01-29'):
        quarterly.loc[pd.Timestamp('2015-10-01')]=[2.,3.]
    daily=pd.DataFrame({'x':1.},index=pd.date_range('2005-01-01','2015-12-01',freq='MS'))
    return monthly,quarterly,daily,{'provenance':'synthetic_vintage'}


def test_weekdays_plus_weekend_fifteenth_schedule():
    assert next_opportunity('2016-05-14')==pd.Timestamp('2016-05-15')
    assert next_opportunity('2016-05-21')==pd.Timestamp('2016-05-23')
    assert list(schedule_dates('2016-05-13','2016-05-16'))==list(pd.to_datetime(['2016-05-13','2016-05-15','2016-05-16']))


def test_target_gate_ignores_predictor_revisions_and_keeps_prior_fit_across_quarters():
    fits=ScheduledGDPFits(snapshots,{},start='2016-01-01')
    first=fits('2016-01-10','2016-01-01')
    middle=fits('2016-01-25','2016-01-01')
    assert first[3]['fit_key']==middle[3]['fit_key']
    assert middle[0].x.eq(1.).all()
    updated=fits('2016-02-01','2016-01-01')
    assert updated[3]['fit_date']=='2016-01-29'
    assert updated[0].x.eq(9.).all()
    assert len(fits.receipts)==2
    next_quarter=fits('2016-04-03','2016-04-01')
    assert next_quarter[3]['fit_key']==updated[3]['fit_key']
    json.dumps(fits.receipts,allow_nan=False)


def test_event_optimization_matches_daily_checks_and_strict_release_day():
    config={}
    exhaustive=ScheduledGDPFits(snapshots,config,start='2016-01-01')
    optimized=ScheduledGDPFits(snapshots,config,start='2016-01-01',event_dates=['2016-01-28'])
    for ref in ['2016-01-28','2016-01-29','2016-02-08']:
        assert exhaustive(ref,'2016-01-01')[3]==optimized(ref,'2016-01-01')[3]
    assert optimized.receipts[-1]['fit_date']=='2016-01-29'
    earlier=optimized('2016-01-20')
    assert earlier[3]['fit_date']=='2016-01-01'
    assert earlier[0].x.eq(1.).all()  # later predictor vintage must not leak back
    assert earlier[1].index.max()==pd.Timestamp('2015-07-01')
    assert optimized('2016-02-08')[3]['fit_date']=='2016-01-29'
    with pytest.raises(ValueError,match='contains the forecast target'):
        optimized('2016-02-09','2015-10-01')


def test_old_target_revision_opens_gate_without_new_max_quarter():
    def revised(ref):
        m,q,d,a=snapshots(pd.Timestamp('2016-01-01'))
        if ref>=pd.Timestamp('2016-01-20'):
            q.iloc[0,0]=3.
        return m,q,d,a
    fits=ScheduledGDPFits(revised,{},start='2016-01-01')
    first=fits('2016-01-19')[3]
    second=fits('2016-01-20')[3]
    assert first['last_gdp_vintage']==second['last_gdp_vintage']
    assert first['training_signature']!=second['training_signature']


def test_trajectory_retains_scheduled_coefficients_but_refreshes_inference(monkeypatch):
    from gdp.backtest import nowcast_trajectory as t
    quarters=pd.date_range('2010-01-01',periods=15,freq='QS')
    targets=quarters[-2:]
    monthly=pd.DataFrame({'x':1.},index=pd.date_range(quarters[0],quarters[-1],freq='MS'))
    q=pd.DataFrame({'gdp_growth':2.,'goods_growth':3.},index=quarters)
    daily=pd.DataFrame(index=pd.DatetimeIndex([]))
    refs=pd.to_datetime(['2013-05-01','2013-07-01','2013-08-01'])
    grid=pd.DataFrame({'quarter':['2013-Q2','2013-Q2','2013-Q3'],'ref_date':refs})
    releases=pd.Series(quarters+pd.offsets.QuarterEnd()+pd.Timedelta(days=28),index=quarters)
    counts={'fits':0,'engines':0,'forecasts':0}
    def live(ref):
        m=monthly.copy();m.iloc[0,0]=float(ref.month)
        return m,q,daily,{}
    def fit_provider(ref,target):
        train_end=pd.Timestamp('2013-01-01')
        return monthly.loc[:train_end+pd.offsets.QuarterEnd()],q.loc[:train_end],daily,{
            'fit_key':'fixed_snapshot','fit_date':'2013-04-30','training_metadata':{'train_end':str(train_end.date())}}
    class Model:
        def __init__(self,*a,**kw): self.residuals_clean=pd.Series(dtype=float)
        def fit(self,*a,**kw):
            counts['fits']+=1
            assert a[0].iloc[0,0]==1.
            return True
    class Engine:
        def __init__(self,*a,**kw): counts['engines']+=1
        def compute_nowcast(self,panel,m,d,ref,**kw):
            counts['forecasts']+=1
            assert m.iloc[0,0]==float(ref.month)
            return SimpleNamespace(ensemble_headline=2.,bridge_headline=2.,factor_headline=2.,kalman_headline=2.,ci_lower=1.,ci_upper=3.,component_forecasts={'goods':2.})
    for name in ['BridgeModel','FactorModel','KalmanDFM']:monkeypatch.setattr(t,name,Model)
    monkeypatch.setattr(t,'DailyNowcastEngine',Engine)
    monkeypatch.setattr(t,'GDPAggregator',lambda *a: object())
    result=t.run_trajectory(q,monthly,daily,{'goods':object()},{},pd.Series(2.,index=targets),releases,
        oos_start=str(targets[0].date()),use_hf=False,snapshot_provider=live,reference_grid=grid,fit_snapshot_provider=fit_provider)
    assert counts=={'fits':3,'engines':1,'forecasts':3}
    assert result.production_target_match.tolist()==[True,False,True]
    assert result.coefficient_cadence.eq('scheduled_target_gate').all()


def test_event_optimization_recovers_cold_start_on_monthly_release_before_quarterly_event():
    """Missing startup predictors require scheduled retries, not a quarterly wait."""
    def delayed_monthly(ref):
        monthly, quarterly, daily, audit = snapshots(pd.Timestamp('2016-01-01'))
        if pd.Timestamp(ref) < pd.Timestamp('2016-01-05'):
            monthly = monthly.iloc[:0]
        return monthly, quarterly, daily, audit

    exhaustive = ScheduledGDPFits(delayed_monthly, {}, start='2016-01-01')
    optimized = ScheduledGDPFits(delayed_monthly, {}, start='2016-01-01',
                                 event_dates=['2016-01-28'])
    expected = exhaustive('2016-01-06', '2016-01-01')
    assert expected[3]['fit_date'] == '2016-01-05'
    actual = optimized('2016-01-06', '2016-01-01')
    assert actual[3] == expected[3]
    pd.testing.assert_frame_equal(actual[0], expected[0])
