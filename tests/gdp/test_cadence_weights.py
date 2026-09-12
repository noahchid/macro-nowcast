import json
import numpy as np
import pandas as pd
import pytest

from gdp.backtest.cadence_weights import frozen_weight_points


def history():
    refs=pd.date_range('2018-12-01',periods=8,freq='D')
    return pd.DataFrame({'quarter':'2018-Q4','ref_date':refs,'release_date':'2019-01-30',
        'actual_advance':1.,'bridge':2.,'factor':3.,'kalman':5.})


def forecasts(dates=('2019-02-01','2019-03-01'),fit='2019-01-31'):
    return pd.DataFrame({'quarter':'2019-Q1','ref_date':dates,'release_date':'2019-04-26',
        'actual_advance':2.,'bridge':1.,'factor':2.,'kalman':4.,'nowcast':99.,'ci_lower':98.,'ci_upper':100.,
        'fit_receipt':[json.dumps({'fit_date':fit,'fit_key':'fixed'})]*len(dates)})


def test_inverse_mse_all_emitted_rows_and_frozen_between_fit_dates():
    result=frozen_weight_points(forecasts(),history())
    assert result.bridge_weight.tolist()==pytest.approx([16/21]*2)
    assert result.factor_weight.tolist()==pytest.approx([4/21]*2)
    assert result.kalman_weight.tolist()==pytest.approx([1/21]*2)
    assert result.nowcast.tolist()==pytest.approx([28/21]*2)
    assert result.source_nowcast.eq(99.).all()
    assert result[['ci_lower','ci_upper']].isna().all().all()
    audit=json.loads(result.weight_audit.iloc[0])
    assert audit['history_counts']=={'bridge':8,'factor':8,'kalman':8}
    assert audit['latest_outcome_release']=='2019-01-30'
    assert result.weight_audit.nunique()==1


def test_same_day_release_and_future_emitted_poison_excluded():
    hist=history()
    same_day=frozen_weight_points(forecasts(fit='2019-01-30'),hist)
    assert same_day.bridge_weight.eq(1/3).all()
    poison=hist.copy();poison.ref_date=pd.date_range('2019-02-01',periods=8);poison.quarter='2019-Q1';poison.release_date='2019-04-26';poison.actual_advance=99999
    mixed=pd.concat([hist,poison])
    result=frozen_weight_points(forecasts(),mixed)
    assert result.bridge_weight.eq(16/21).all()
    assert json.loads(result.weight_audit.iloc[0])['history_counts']['bridge']==8


def test_minimum_count_per_model_and_missing_point_renormalization():
    hist=history();hist.loc[0,'bridge']=np.nan
    current=forecasts();current['bridge']=np.inf
    result=frozen_weight_points(current,hist)
    assert result.bridge_weight.eq(0.).all()
    assert result.factor_weight.eq(.8).all()
    assert result.kalman_weight.eq(.2).all()
    assert result.nowcast.tolist()==pytest.approx([2.4]*2)


def test_covid_rows_excluded_and_release_day_predictions_not_history():
    hist=history();hist.quarter='2020-Q2';hist.ref_date=pd.date_range('2020-06-01',periods=8);hist.release_date='2020-07-30'
    current=forecasts(dates=('2021-02-01',),fit='2021-01-31');current.quarter='2021-Q1';current.release_date='2021-04-29'
    assert frozen_weight_points(current,hist).bridge_weight.iloc[0]==1/3
    assert frozen_weight_points(current,hist,exclude_quarters=[]).bridge_weight.iloc[0]==16/21
    hist=history();hist.ref_date=pd.Timestamp('2019-01-30')+pd.to_timedelta(np.arange(8),unit='D')
    assert frozen_weight_points(forecasts(),hist).bridge_weight.iloc[0]==1/3


def test_fit_date_freezes_even_after_new_outcome_release():
    hist=history()
    extra=hist.copy();extra.quarter='2019-Q1';extra.ref_date=pd.date_range('2019-03-01',periods=8);extra.release_date='2019-04-26';extra.bridge=101.
    current=forecasts(dates=('2019-04-01','2019-05-01'),fit='2019-01-31')
    result=frozen_weight_points(current,pd.concat([hist,extra]))
    assert result.bridge_weight.eq(16/21).all()
    current.loc[1,'fit_receipt']=json.dumps({'fit_date':'2019-04-29','fit_key':'new'})
    changed=frozen_weight_points(current,pd.concat([hist,extra]))
    assert changed.bridge_weight.iloc[1]<.001


@pytest.mark.parametrize('change',['duplicate','outcome','release','future_fit','fit_key'])
def test_inconsistent_metadata_fails_closed(change):
    hist=history();current=forecasts()
    if change=='duplicate':hist=pd.concat([hist,hist.iloc[[0]]])
    if change=='outcome':hist.loc[0,'actual_advance']=5.
    if change=='release':hist.loc[0,'release_date']='2019-01-31'
    if change=='future_fit':current.loc[0,'fit_receipt']=json.dumps({'fit_date':'2020-01-01','fit_key':'future'})
    if change=='fit_key':current.loc[1,'fit_receipt']=json.dumps({'fit_date':'2019-02-01','fit_key':'fixed'})
    with pytest.raises(ValueError):frozen_weight_points(current,hist)
