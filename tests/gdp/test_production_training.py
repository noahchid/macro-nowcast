import pickle
import numpy as np
import pandas as pd
import pytest
from gdp.training import production_training_inputs, training_signature, POLICY


def inputs():
    monthly=pd.DataFrame({'x':np.arange(36.)},index=pd.date_range('2024-01-01',periods=36,freq='MS'))
    quarterly=pd.DataFrame({'gdp_growth':np.arange(12.),'pce_goods_growth':np.arange(12.)},index=pd.date_range('2024-01-01',periods=12,freq='QS'))
    config={'meta':{'train_start':'2025-Q1','oos_start':'2015-Q1'},'components':{}}
    return monthly,quarterly,config


def test_latest_retrieved_completed_target_not_evaluation_start():
    m,q,c=inputs();mt,qt,meta=production_training_inputs(m,q,c,'2026-07-30')
    assert meta['policy']==POLICY
    assert meta['train_end']=='2026-04-01'
    assert qt.index.min()==pd.Timestamp('2025-01-01')
    assert mt.index.max()==pd.Timestamp('2026-06-01')
    assert len(m)==36


def test_missing_headline_cannot_advance_common_cutoff():
    m,q,c=inputs();q.loc['2026-04-01','gdp_growth']=np.inf
    _,qt,meta=production_training_inputs(m,q,c,'2026-07-30')
    assert meta['train_end']=='2026-01-01'
    assert qt.index.max()==pd.Timestamp('2026-01-01')


def test_signature_changes_for_bound_or_policy_not_wall_clock():
    m,q,c=inputs();_,_,a=production_training_inputs(m,q,c,'2026-07-30');_,_,b=production_training_inputs(m,q,c,'2026-07-31')
    assert training_signature(a,c)==training_signature(b,c)
    b['policy']='newpolicy'
    assert training_signature(a,c)!=training_signature(b,c)


def test_no_finite_completed_targets_rejected():
    m,q,c=inputs()
    with pytest.raises(ValueError,match='No finite completed'):
        production_training_inputs(m,q,c,'2024-01-10')


def test_quarterly_main_passes_expanded_bounded_inputs_before_any_real_fit(tmp_path,monkeypatch):
    import gdp.quarterly_update as update
    import gdp.models.bridge_model as bridge
    m,q,c=inputs();c['components']={'pce_goods':{'model':{'predictors':[]}}}
    q.to_csv(tmp_path/'gdp_quarterly.csv',index_label='date')
    pd.DataFrame({'gdp_growth_advance':q.gdp_growth,
                  'advance_release_date':q.index+pd.DateOffset(months=3,days=29)}).to_csv(
                      tmp_path/'gdp_quarterly_advance.csv',index_label='date')
    monkeypatch.setattr(update,'DATA_PROC',tmp_path)
    monkeypatch.setattr(update,'load_config',lambda:c)
    captured={}
    class StopBeforeFit(Exception): pass
    class SpyBridge:
        def __init__(self,*args,**kwargs):pass
        def fit(self,frame,train_end):
            captured.update(frame=frame,train_end=train_end)
            raise StopBeforeFit()
    monkeypatch.setattr(bridge,'BridgeModel',SpyBridge)
    with pytest.raises(StopBeforeFit):
        update.main(refresh=False,macro_df=m,as_of='2026-07-30')
    assert captured['train_end']=='2026-04-01'
    assert captured['frame'].index.min()==pd.Timestamp('2025-01-01')
    assert captured['frame'].index.max()==pd.Timestamp('2026-04-01')
    assert not (tmp_path/'gdp_models.pkl').exists()


def test_vintage_gate_requires_matching_training_signature(tmp_path,monkeypatch):
    import gdp.quarterly_update as update
    m,q,c=inputs();q.to_csv(tmp_path/'gdp_quarterly.csv',index_label='date')
    pd.DataFrame({'gdp_growth_advance':q.gdp_growth,
                  'advance_release_date':q.index+pd.DateOffset(months=3,days=29)}).to_csv(
                      tmp_path/'gdp_quarterly_advance.csv',index_label='date')
    monkeypatch.setattr(update,'DATA_PROC',tmp_path);monkeypatch.setattr(update,'load_config',lambda:c)
    _,_,meta=production_training_inputs(m,q,c,'2026-07-30')
    bundle={'last_gdp_vintage':update.gdp_vintage(q),'runtime_versions':update.runtime_versions(),
            'training_signature':training_signature(meta,c)}
    with (tmp_path/'gdp_models.pkl').open('wb') as f:pickle.dump(bundle,f)
    assert update.main(refresh=False,macro_df=m,as_of='2026-07-30') is False
    # Old bundles without the policy stamp cannot silently retain frozen fits.
    bundle.pop('training_signature')
    with (tmp_path/'gdp_models.pkl').open('wb') as f:pickle.dump(bundle,f)
    class StopAfterGate(Exception):pass
    monkeypatch.setattr(update,'build_component_configs',lambda config:(_ for _ in ()).throw(StopAfterGate()))
    with pytest.raises(StopAfterGate):
        update.main(refresh=False,macro_df=m,as_of='2026-07-30')


def test_older_target_revision_changes_signature_with_unchanged_latest_quarter():
    m,q,c=inputs();_,_,old=production_training_inputs(m,q,c,'2026-07-30')
    q.loc['2025-01-01','pce_goods_growth']+=.1
    _,_,new=production_training_inputs(m,q,c,'2026-07-30')
    assert old['train_end']==new['train_end']
    assert training_signature(old,c)!=training_signature(new,c)
