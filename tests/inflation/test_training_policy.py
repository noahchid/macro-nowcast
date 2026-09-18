import copy

import numpy as np
import pandas as pd
import pytest

from inflation.models.training_policy import policy_spec,training_window,fit_with_policy,policy_identity
from inflation.models.item_model import ItemConfig,ItemModel
from inflation.models.model_registry import load_config


def frame():
    index=pd.date_range('2014-01-01','2026-06-01',freq='MS')
    rng=np.random.default_rng(47)
    return pd.DataFrame({'x':rng.normal(size=len(index)),'y':rng.normal(size=len(index))},index=index)


def model(fallback=False):
    return ItemModel(ItemConfig('test','Test','X',1.,'core_goods','y','multivariate',
                               predictors=[] if fallback else [{'name':'x','lag':6},{'name':'_ar1','lag':1}]))


def test_live_and_evaluation_policies_are_independent_and_legacy_config_migrates():
    config=load_config()
    original=policy_spec(config,'evaluation')
    config['meta']['live_training']={'policy':'expanding'}
    assert policy_spec(config)=={'policy':'expanding'}
    assert policy_spec(config,'evaluation')==original
    assert policy_spec({'meta':{'train_end':'2020-12-01'}})=={'policy':'frozen','cutoff':'2020-12-01'}


def test_frozen_future_cutoff_never_leaks_into_an_earlier_origin():
    start,end=training_window({'policy':'frozen','cutoff':'2022-12-01'},'2020-04-01')
    assert start is None and end==pd.Timestamp('2020-04-01')
    assert training_window({'policy':'expanding'},'2026-05-01')[1]==pd.Timestamp('2026-05-01')
    assert training_window({'policy':'rolling','months':60},'2026-05-01')[0]==pd.Timestamp('2021-06-01')
    with pytest.raises(ValueError):training_window({'policy':'rolling','months':12},'2026-05-01')


@pytest.mark.parametrize('fallback',[False,True])
def test_rolling_fit_and_bootstrap_residuals_use_only_requested_window(fallback):
    m=model(fallback);data=frame()
    assert m.fit(data,'2025-12-01',train_start='2021-01-01')
    assert m.training_bounds['actual_start']=='2021-01-01'
    assert m.training_bounds['actual_end']=='2025-12-01'
    assert m.training_bounds['n_observations']==60
    assert m.residuals.index.min()==pd.Timestamp('2021-01-01')
    assert m.residuals.index.max()==pd.Timestamp('2025-12-01')
    # The first training row retains its six-month pre-window predictor context.
    if not fallback:
        assert m.prepare_features(data).loc['2021-01-01','x_lag6']==data.loc['2020-07-01','x']


def test_failed_refit_cannot_retain_old_coefficients_or_error_window():
    m=model();data=frame()
    assert m.fit(data,'2025-12-01')
    assert not m.fit(data.iloc[-2:],'2026-06-01')
    assert m.model is None and m.residuals.empty and m.fitted_values.empty
    assert m.training_bounds['n_observations']==0


def small_config():
    return {'meta':{},'items':{'test':{'fred_id':'X','weight':1.,'group':'core_goods',
            'target_col':'y','model':{'type':'multivariate','predictors':[{'name':'x','lag':6},{'name':'_ar1','lag':1}]}}},
            'groups':{'core_goods':['test']}}


def test_model_versions_bind_policy_actual_data_and_implementation():
    c=small_config();data=frame();spec={'policy':'frozen','cutoff':'2022-12-01'}
    a,receipt=fit_with_policy(c,data,'2025-12-01',spec)
    changed=data.copy();changed.loc['2023-01-01':,'y']=999.
    b,other=fit_with_policy(c,changed,'2025-12-01',spec)
    assert receipt['model_version']==other['model_version']
    np.testing.assert_allclose(a['test'].model.params,b['test'].model.params)
    changed.loc['2022-12-01','y']=999.
    _,revised=fit_with_policy(c,changed,'2025-12-01',spec)
    assert receipt['model_version']!=revised['model_version']
    assert policy_identity(c,spec)!=policy_identity(c,{'policy':'expanding'})
    assert receipt['items']['test']['actual_end']=='2022-12-01'


def test_live_origin_requires_an_actual_and_respects_release_boundary():
    from inflation.monthly_update import fit_all_models
    c=small_config();c['meta']['live_training']={'policy':'expanding'}
    data=frame().rename(columns={'y':'y'})
    data['cpi_yoy']=data.y;data['core_cpi_yoy']=data.y
    # Avoid production-basket residual derivation in this small model fixture.
    c['groups']={'core_goods':['test']}
    before,_=fit_all_models(data,c,asof='2026-06-10T08:29:59-04:00')
    after,_=fit_all_models(data,c,asof='2026-06-10T08:30:00-04:00')
    assert before['train_end']=='2026-04-01'
    assert after['train_end']=='2026-05-01'
    assert after['training']['policy']=={'policy':'expanding'}
    assert after['training']['items']['test']['actual_end']=='2026-05-01'
    with pytest.raises(ValueError,match='without CPI actuals'):
        fit_all_models(data.drop(columns='cpi_yoy'),c,asof='2026-06-11')


def test_research_or_mismatched_training_cannot_overwrite_calibration(tmp_path):
    from inflation.backtest.walk_forward import save_backtest_results
    from inflation.models.aggregator import CORE_DEFINITION
    path=tmp_path/'out.csv'
    base=pd.DataFrame({'basket_version':['legacy_17'],'core_definition':[CORE_DEFINITION],
                       'training_policy_id':[policy_identity(load_config(),{'policy':'expanding'})]})
    with pytest.raises(ValueError,match='Training-policy mismatch'):
        save_backtest_results(base,path)
    assert not path.exists()
    base['research_only']=True
    with pytest.raises(ValueError,match='Research training'):
        save_backtest_results(base,path)
    assert not path.exists()


def test_policy_aware_error_loading_rejects_legacy_and_mismatched_errors(tmp_path):
    from inflation.nowcast.calibration_store import load_error_frame
    path=tmp_path/'errors.csv'
    pd.DataFrame([{'train_end':'2025-01-01','forecast_date':'2025-02-01','horizon':1,
                   'predicted_headline':2.,'actual_headline':3.,'training_policy_id':policy}
                  for policy in ['match','other',None]]).to_csv(path,index=False)
    out=load_error_frame('headline',path,tmp_path/'missing.csv',training_policy_id='match')
    assert len(out)==1
    pd.read_csv(path).drop(columns='training_policy_id').to_csv(path,index=False)
    assert load_error_frame('headline',path,tmp_path/'missing.csv',training_policy_id='match').empty


def test_research_error_rows_are_rejected_even_without_requested_policy(tmp_path):
    from inflation.nowcast.calibration_store import load_error_frame
    path=tmp_path/'errors.csv'
    pd.DataFrame([{'train_end':'2025-01-01','forecast_date':'2025-02-01','horizon':1,
                   'predicted_headline':2.,'actual_headline':3.,'research_only':True}]).to_csv(path,index=False)
    assert load_error_frame('headline',path,tmp_path/'none.csv').empty
