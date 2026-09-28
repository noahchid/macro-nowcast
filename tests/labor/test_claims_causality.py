"""Claims feature availability, weekly alignment, and state safety."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from labor.models.claims_model import ClaimsModel, FEATURE_VERSION
from labor.models.model_registry import build_target_configs


def panel():
    idx=pd.date_range('2008-01-05',periods=180,freq='W-SAT')
    rng=np.random.default_rng(8)
    return pd.DataFrame({'icsa':200000+rng.normal(0,10000,len(idx)),
                         'ccsa':1000000+rng.normal(0,20000,len(idx))},index=idx)


def model(scale=None):
    config=build_target_configs()['icsa']
    if scale=='level':
        config=replace(config,model_scale='level',estimator='ols')
    return ClaimsModel(config)


def test_features_do_not_read_target_or_same_release_continued_claims():
    data=panel();m=model();week=data.index[-1]
    original=m.prepare_features(data).loc[week,m.feature_cols]
    changed=data.copy();changed.loc[week,'icsa']=9e9
    changed.loc[week-pd.Timedelta(days=7),'ccsa']=9e9
    pd.testing.assert_series_equal(original,m.prepare_features(changed).loc[week,m.feature_cols])
    assert original.icsa_4wma==pytest.approx(data.icsa.iloc[-5:-1].mean())
    assert original.ccsa_lag2==data.ccsa.iloc[-3]


@pytest.mark.parametrize('scale',['level','log'])
def test_training_and_forecast_features_match_and_future_rows_do_not_matter(scale):
    data=panel();m=model(scale);week=data.index[-3]
    expected=m.prepare_features(m.to_model_scale(data)).loc[week,m.feature_cols].to_dict()
    if scale=='log':  # audit reports claims units
        expected={k:float(np.exp(v)) for k,v in expected.items()}
    m.model=object();m.predict_value=lambda row: row['icsa_4wma']
    value=m.forecast_one(data,week)
    used={row['feature']:row['value'] for row in m.last_feature_audit}
    assert used==pytest.approx(expected,rel=1e-12)
    changed=data.copy();changed.loc[week:]=9e9
    assert m.forecast_one(changed,week)==value


def test_missing_internal_week_is_not_compressed_into_a_lag():
    data=panel();week=data.index[-1];data=data.drop(week-pd.Timedelta(days=14))
    m=model();m.feature_cols=['icsa_ar2'];m.model=object();m.predict_value=lambda row:row['icsa_ar2']
    assert np.isnan(m.forecast_one(data,week))
    assert m.last_feature_audit[0]['status']=='missing'


def test_recursive_mean_uses_forecasts_at_explicit_week_dates():
    data=panel().iloc[-5:].copy();data['icsa']=[1.,2.,3.,4.,5.]
    m=model('level');m.model=object();m.feature_cols=['icsa_4wma'];m.predict_value=lambda row:row['icsa_4wma']
    week=data.index[-1]+pd.Timedelta(days=14)
    assert m.forecast_one(data,week)==pytest.approx((3+4+5+3.5)/4)
    assert m.last_feature_audit[-1]['status']=='recursive_forecast'


def test_log_recursion_feeds_log_forecasts_back_at_explicit_weeks():
    data=panel().iloc[-5:].copy();data['icsa']=[1.,2.,3.,4.,5.]
    m=model('log');m.model=object();m.feature_cols=['icsa_4wma'];m.predict_value=lambda row:row['icsa_4wma']
    week=data.index[-1]+pd.Timedelta(days=14)
    l=np.log([1.,2.,3.,4.,5.]);first=l[1:].mean()
    assert m.forecast_one(data,week)==pytest.approx(np.exp((l[2]+l[3]+l[4]+first)/4))
    assert m.last_feature_audit[-1]['status']=='recursive_forecast'


def test_prior_forecasts_cannot_override_observations_or_bypass_horizon():
    data=panel();m=model();m.model=object();m.feature_cols=['icsa_ar1'];m.predict_value=lambda row:row['icsa_ar1']
    with pytest.raises(ValueError,match='overwrite'):
        m.forecast_one(data,data.index[-1]+pd.Timedelta(days=7),prev_values=[999.])
    assert np.isnan(m.forecast_one(data,data.index[-1]+pd.Timedelta(days=63),prev_values=[999.]))


def test_residuals_match_training_floor_and_failed_refit_clears_state():
    data=panel();m=model()
    assert m.fit(data,str(data.index[-1].date()))
    assert m.feature_version==FEATURE_VERSION
    assert m.residuals.index.min()>=pd.Timestamp(m.config.train_start)
    assert not m.fit(data.iloc[:3],str(data.index[2].date()))
    assert m.model is None and m.residuals.empty and m.feature_version is None


def test_next_target_is_reference_week_not_wall_clock_iso_week():
    data=pd.DataFrame({'icsa':[210000.,220000.]},index=pd.to_datetime(['2026-08-29','2026-09-05']))
    assert ClaimsModel.next_target_week(data,'2026-08-31')==pd.Timestamp('2026-09-05')
    assert ClaimsModel.next_target_week(data,'2026-09-10')==pd.Timestamp('2026-09-12')
