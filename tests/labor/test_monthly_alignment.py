from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from labor.models.monthly_features import feature_panel, forecast_features, FEATURE_VERSION
from labor.models.bridge_model import BridgeModel
from labor.nowcast.daily_engine import DailyNowcastEngine


def config():
    return SimpleNamespace(key='unemployment', predictors=[
        {'name':'jolts','source':'fred','lag':1},
        {'name':'hours','source':'fred','lag':0},
        {'name':'unemployment_ar1','source':'self','lag':1}])


def data():
    return pd.DataFrame({'unemployment':[4.,4.1,4.2,99.], 'jolts':[10.,20.,30.,999.],
                         'hours':[30.,31.,32.,999.]}, index=pd.date_range('2026-06-01',periods=4,freq='MS'))


def test_training_and_live_share_calendar_lags_and_ignore_current_target():
    frame=data();cfg=config()
    trained,_,_=feature_panel(frame,cfg)
    features,audit=forecast_features(frame,cfg,'2026-09-11',trained.columns)
    assert features == pytest.approx(trained.loc['2026-09-01'].to_dict())
    assert features['jolts_lag1']==30.  # August, not July or September
    assert features['unemployment_ar1']==4.2  # never the target-month value
    assert audit['jolts_lag1']['requested_period']=='2026-08'
    assert audit['jolts_lag1']['source_period']=='2026-08'


def test_future_rows_cannot_change_a_historical_forecast():
    frame=data();cfg=config()
    a,_=forecast_features(frame,cfg,'2026-08-15',['jolts_lag1','unemployment_ar1'])
    frame.loc['2026-09-01']=[-9999.,-9999.,-9999.]
    b,_=forecast_features(frame,cfg,'2026-08-15',['jolts_lag1','unemployment_ar1'])
    assert a==b


def test_missing_calendar_month_does_not_collapse_lags():
    frame=data().drop(pd.Timestamp('2026-08-01'));cfg=config()
    x,audit=forecast_features(frame,cfg,'2026-09-11',['jolts_lag1'])
    assert x['jolts_lag1']==20.
    assert audit['jolts_lag1']['requested_period']=='2026-08'
    assert audit['jolts_lag1']['source_period']=='2026-07'
    assert audit['jolts_lag1']['status']=='carried_forward'
    assert audit['jolts_lag1']['carried_months']==1
    cfg.predictors[0]['max_carry_months']=0
    x,audit=forecast_features(frame,cfg,'2026-09-11',['jolts_lag1'])
    assert np.isnan(x['jolts_lag1']) and audit['jolts_lag1']['status']=='missing'


def test_missing_values_do_not_apply_an_extra_lag():
    frame=data();frame.loc['2026-08-01':,'jolts']=np.nan
    x,audit=forecast_features(frame,config(),'2026-09-11',['jolts_lag1'])
    assert x['jolts_lag1']==20.  # carry July to requested August, do not select June
    assert audit['jolts_lag1']['source_period']=='2026-07'


def test_carry_is_bounded_and_does_not_borrow_newer_observations():
    frame=data().iloc[:1]
    x,audit=forecast_features(frame,config(),'2026-11-01',['jolts_lag1'])
    assert np.isnan(x['jolts_lag1'])  # June is >3 months before requested October
    assert audit['jolts_lag1']['status']=='missing'
    frame=data();frame.loc[:'2026-08-01','jolts']=np.nan
    x,_=forecast_features(frame,config(),'2026-09-01',['jolts_lag1'])
    assert np.isnan(x['jolts_lag1'])  # September cannot fill August


def test_recursive_values_have_explicit_months_and_do_not_mutate_input():
    frame=data();saved=frame.copy()
    x,audit=forecast_features(frame,config(),'2026-09-11',['unemployment_ar1'],prev_values=[5.])
    assert x['unemployment_ar1']==5.
    assert audit['unemployment_ar1']['source_period']=='2026-08'
    assert audit['unemployment_ar1']['status']=='recursive_forecast'
    pd.testing.assert_frame_equal(frame,saved)


def test_ar_fallback_and_old_model_schema():
    model=BridgeModel(config());model.model=object();model.feature_cols=['unemployment_ar1'];model._using_fallback=True
    model.predict_value=lambda f:f['unemployment_ar1']
    with pytest.raises(ValueError,match='refit'):
        model.forecast_one(data(),'2026-09-11')
    model.feature_version=FEATURE_VERSION
    assert model.forecast_one(data(),'2026-09-11')==4.2


def test_duplicate_months_and_negative_lags_rejected():
    with pytest.raises(ValueError,match='one row'):
        feature_panel(pd.concat([data(),data().iloc[:1]]),config())
    cfg=config();cfg.predictors[0]['lag']=-1
    with pytest.raises(ValueError,match='lags'):
        feature_panel(data(),cfg)


class CapturingModel:
    from labor.models.claims_model import FEATURE_VERSION as feature_version
    model = True
    def forecast_one(self,frame,today):
        self.frame=frame.copy()
        return 1.
    def bootstrap_samples(self,fc,n_boot,rng):
        return np.full(n_boot,fc)


def test_daily_bridge_never_fills_targets_or_includes_future_claims():
    claims,unemployment,nfp=CapturingModel(),CapturingModel(),CapturingModel()
    engine=DailyNowcastEngine(claims,unemployment,nfp,{})
    monthly=data().iloc[:3]
    weekly=pd.DataFrame({'icsa':[200.,np.nan,99999.], 'ccsa':[1000.,1100.,99999.]},
                        index=pd.to_datetime(['2026-08-29','2026-09-05','2026-09-12']))
    saved=monthly.copy()
    result=engine.compute_nowcast(weekly,monthly,pd.DataFrame(),pd.Timestamp('2026-09-11'),n_boot=10)
    assert claims.frame.index.max()==pd.Timestamp('2026-09-05')
    assert np.isnan(unemployment.frame.loc['2026-09-01','unemployment'])
    assert np.isnan(unemployment.frame.loc['2026-09-01','hours'])
    assert unemployment.frame.loc['2026-09-01','icsa_monthly_avg']==200.
    assert unemployment.frame.loc['2026-09-01','ccsa_monthly_avg']==1100.
    assert result.input_alignment['claims_proxies']['icsa_monthly_avg']['method']=='last_week_proxy'
    pd.testing.assert_frame_equal(monthly,saved)


def test_empty_frames_do_not_break_date_guards():
    models=[CapturingModel() for _ in range(3)]
    result=DailyNowcastEngine(*models,{}).compute_nowcast(pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-11'),n_boot=5)
    assert result.input_alignment['claims_proxies']=={}


def test_obsolete_weekly_reading_is_not_relabelled_as_current_month_proxy():
    models=[CapturingModel() for _ in range(3)]
    weekly=pd.DataFrame({'icsa':[200.]},index=pd.to_datetime(['2026-06-06']))
    result=DailyNowcastEngine(*models,{}).compute_nowcast(weekly,data().iloc[:3],pd.DataFrame(),pd.Timestamp('2026-09-11'),n_boot=5)
    assert result.input_alignment['claims_proxies']=={}
    assert pd.Timestamp('2026-09-01') not in models[1].frame.index
