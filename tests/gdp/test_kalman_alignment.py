import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gdp.models.kalman_dfm import KalmanDFM


def fake_model(fail=False):
    columns=[f'x{i}' for i in range(5)]
    panel=pd.DataFrame(1.,index=pd.date_range('2019-01-01','2020-04-01',freq='MS'),columns=columns)
    calls=[]
    class Applied:
        def get_prediction(self,**kwargs):
            calls.append(('prediction',kwargs))
            index=pd.PeriodIndex([kwargs['end']],freq='M')
            return SimpleNamespace(predicted_mean=pd.DataFrame({'gdp_growth':[7.]},index=index),
                                   se_mean=pd.DataFrame({'gdp_growth':[2.]},index=index))
    class Results:
        model=SimpleNamespace(_index=pd.period_range('2019-01','2019-12',freq='M'))
        def apply(self,**kwargs):
            calls.append(('apply',kwargs))
            if fail:raise ValueError('filter rejected inputs')
            return Applied()
        def get_prediction(self,**kwargs):
            raise AssertionError('must not use stale training prediction')
    model=KalmanDFM(indicator_cols=columns)
    model.results=Results()
    model._fitted_indicators=columns
    model._training_start=pd.Timestamp('2019-01-01')
    model._training_gdp=pd.Series([3.,99.],index=pd.to_datetime(['2019-10-01','2020-01-01']))
    return model,panel,calls


def test_apply_preserves_frequency_initialization_and_available_gdp():
    model,panel,calls=fake_model()
    assert model.predict(panel,target_quarter='2020-01-01')==7.
    kwargs=calls[0][1]
    assert kwargs['k_endog_monthly']==5
    assert kwargs['copy_initialization'] is True
    assert kwargs['retain_standardization'] is True
    assert kwargs['endog'].loc['2019-12-01','gdp_growth']==3.
    assert kwargs['endog'].loc['2020-01-01':,'gdp_growth'].isna().all()
    assert kwargs['endog'].index.max()==pd.Timestamp('2020-03-01')
    assert calls[1][1]=={'start':'2020-03','end':'2020-03','information_set':'filtered'}
    json.dumps(model.prediction_diagnostics,allow_nan=False)


def test_partial_quarter_projects_to_quarter_end_and_samples_same_distribution():
    model,panel,calls=fake_model()
    panel=panel.loc[:'2020-01-01']
    assert model.predict(panel,target_quarter='2020-01-01')==7.
    assert calls[1][1]['end']=='2020-03'
    point,lo,hi=model.nowcast_with_ci()
    assert point==7. and lo<7.<hi
    count=len(calls)
    class RNG:
        def normal(self,mean,se,size):
            assert mean==7. and se==2. and size==9
            return np.full(size,mean)
    assert (model.get_samples(9,RNG())==7.).all()
    assert len(calls)==count


def test_apply_failure_never_substitutes_training_point_or_zero_samples():
    model,panel,calls=fake_model(fail=True)
    assert np.isnan(model.predict(panel,target_quarter='2020-01-01'))
    assert model.prediction_diagnostics['reason'].startswith('apply_failed:')
    assert np.isnan(model.get_samples(9)).all()
    assert all(np.isnan(x) for x in model.nowcast_with_ci())


def test_duplicate_months_and_incomplete_history_explicitly_fail():
    model,panel,calls=fake_model()
    assert np.isnan(model.predict(pd.concat([panel,panel.iloc[[0]]]),target_quarter='2020-01-01'))
    assert 'Duplicate' in model.prediction_diagnostics['reason']
    assert np.isnan(model.predict(panel.iloc[1:],target_quarter='2020-01-01'))
    assert 'history start' in model.prediction_diagnostics['reason']
    assert not calls


def test_failed_refit_clears_previous_results():
    model,panel,_=fake_model()
    assert not model.fit(panel[['x0']],model._training_gdp)
    assert model.results is None and not model._converged
    assert model.fit_diagnostics['status']=='insufficient_indicators'
    assert np.isnan(model.predict(panel,target_quarter='2020-01-01'))


def test_fit_preserves_internal_calendar_gaps_and_retries_invalid_distribution(monkeypatch):
    from gdp.models import kalman_dfm
    seen=[]
    class Constructor:
        def __init__(self, endog, **kwargs):
            seen.append(endog.copy())
        def fit(self, **kwargs):
            value=1e10 if len(seen)==1 else 2.
            class Result:
                params=np.array([1.])
                llf=-10.
                def get_forecast(self, steps):
                    assert steps==3
                    return SimpleNamespace(predicted_mean=pd.DataFrame({'gdp_growth':[value]*3}),
                                           se_mean=pd.DataFrame({'gdp_growth':[1.]*3}))
            return Result()
    monkeypatch.setattr(kalman_dfm,'DynamicFactorMQ',Constructor)
    columns=[f'x{i}' for i in range(5)]
    panel=pd.DataFrame(1.,index=pd.date_range('2010-01-31',periods=72,freq='ME'),columns=columns)
    panel.iloc[30:34]=np.nan
    # An omitted month and a multi-month missing stretch must retain spacing.
    panel=panel.drop(panel.index[40])
    gdp=pd.Series(2.,index=pd.date_range('2010-01-01',periods=24,freq='QS'))
    model=KalmanDFM(indicator_cols=columns)
    assert model.fit(panel,gdp)
    assert len(seen)==2
    assert seen[0].index.freqstr=='MS' and len(seen[0])==72
    assert seen[0].iloc[32:34].isna().all().all()
    assert seen[0].iloc[40].eq(1.).all()
    assert model.fit_diagnostics['attempts'][0]['reason'].endswith('Invalid fitted GDP forecast distribution')
    assert model.fit_diagnostics['attempts'][1]['status']=='fitted'
    json.dumps(model.fit_diagnostics,allow_nan=False)


def test_fit_rejects_duplicate_calendar_months():
    model,panel,_=fake_model()
    panel=pd.concat([panel,panel.iloc[[0]].set_axis([pd.Timestamp('2019-01-31')])])
    assert not model.fit(panel,model._training_gdp)
    assert model.fit_diagnostics['status']=='duplicate_monthly_periods'


def test_all_invalid_fit_distributions_clear_stale_result(monkeypatch):
    from gdp.models import kalman_dfm
    class Constructor:
        def __init__(self, **kwargs): pass
        def fit(self, **kwargs):
            return SimpleNamespace(params=np.array([1.]),llf=-10.,
                get_forecast=lambda **kw: SimpleNamespace(
                    predicted_mean=pd.DataFrame({'gdp_growth':[1e10]*3}),
                    se_mean=pd.DataFrame({'gdp_growth':[1.]*3})))
    monkeypatch.setattr(kalman_dfm,'DynamicFactorMQ',Constructor)
    model,_,_=fake_model()
    panel=pd.DataFrame(1.,index=pd.date_range('2010-01-01',periods=72,freq='MS'),columns=model.indicator_cols)
    gdp=pd.Series(2.,index=pd.date_range('2010-01-01',periods=24,freq='QS'))
    assert not model.fit(panel,gdp)
    assert model.results is None and model.model is None
    assert model.fit_diagnostics['status']=='fit_failed'
    assert len(model.fit_diagnostics['attempts'])==4
    assert all(a['forecast_probe']==[1e10]*3 for a in model.fit_diagnostics['attempts'])
    assert np.isnan(model.predict(panel))
