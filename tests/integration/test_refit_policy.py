import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from runner.refit_policy import assess_refit, record_refit, target_fingerprint, bundle_health


def setup_policy(tmp_path, system='labor'):
    root=tmp_path/'project'; data=root/'data/processed'; data.mkdir(parents=True)
    folder=root/'src'/system/'config';folder.mkdir(parents=True)
    config=({'targets':{'nfp':{'frequency':'monthly','fred_id':'PAYEMS'},'unemployment':{'frequency':'monthly','fred_id':'UNRATE'},'icsa':{'frequency':'weekly','fred_id':'ICSA'}}}
            if system=='labor' else {'items':{'rent':{'fred_id':'RENT','target_col':'rent_yoy'}}})
    (folder/('targets.yaml' if system=='labor' else 'cpi_items.yaml')).write_text(yaml.safe_dump(config))
    frame=pd.DataFrame({'payems_level':[100.,101.], 'unemployment':[4.,4.1], 'icsa_monthly_avg':[200.,202.],
                        'cpi':[100.,101.], 'core_cpi':[100.,101.], 'cpi_shelter':[100.,101.], 'rent':[100.,101.]},index=pd.to_datetime(['2026-07-01','2026-08-01']))
    frame.index.name='date'; frame.to_csv(data/f'{system}_monthly.csv')
    fit=lambda: SimpleNamespace(model=SimpleNamespace(params=np.array([1.,2.])))
    if system=='labor':
        bundle=dict(unemployment_model=fit(),nfp_model=SimpleNamespace(ols_model=fit(),ridge_model=fit()))
    else:
        bundle={'version':1,'models':{'items':{'rent':fit()},'config':config}}
    with (data/f'{system}_models.pkl').open('wb') as handle:pickle.dump(bundle,handle)
    return root,data,frame,config


def decide(root,data,frame,system='labor',**kwargs):
    return assess_refit(system,'monthly',frame,root=root,data_proc=data,as_of=kwargs.pop('as_of','2026-09-12'),**kwargs)


def test_unchanged_daily_proxy_refresh_skips_but_targets_revisions_and_cadence_refit(tmp_path):
    root,data,frame,config=setup_policy(tmp_path)
    initial=decide(root,data,frame); assert initial['due']
    record_refit(initial)
    assert not decide(root,data,frame)['due']
    proxy=frame.copy();proxy['icsa_monthly_avg']+=50.;proxy.loc[pd.Timestamp('2026-09-01')]=999.
    assert not decide(root,data,proxy)['due']
    revised=frame.copy();revised.loc['2026-07-01','payems_level']+=.1
    assert 'target_release_or_revision' in decide(root,data,revised)['reasons']
    assert 'cadence_due' in decide(root,data,frame,as_of='2026-10-01')['reasons']
    assert 'forced' in decide(root,data,frame,force=True)['reasons']


def test_receipt_bundle_integrity_code_change_and_failed_refit_never_committed(tmp_path):
    root,data,frame,_=setup_policy(tmp_path)
    initial=decide(root,data,frame);record_refit(initial)
    receipt=__import__('pathlib').Path(initial['receipt_path']);before=receipt.read_bytes()
    modelpath=data/'labor_models.pkl'; modelpath.write_bytes(b'corrupt')
    d=decide(root,data,frame)
    assert 'unhealthy_bundle' in d['reasons'] and 'bundle_changed_or_unreceipted' in d['reasons']
    with pytest.raises(RuntimeError,match='healthy'):record_refit(d)
    assert receipt.read_bytes()==before
    receipt.write_text('{"schema":1,"system":"labor","fingerprint":null}')
    assert 'missing_or_invalid_receipt' in decide(root,data,frame)['reasons']
    modelpath.unlink();assert 'missing_bundle' in decide(root,data,frame)['reasons']


def test_configuration_model_code_changes_and_inflation_wrapper(tmp_path):
    root,data,frame,_=setup_policy(tmp_path,'inflation')
    initial=decide(root,data,frame,'inflation');record_refit(initial)
    assert not decide(root,data,frame,'inflation')['due']
    models=root/'src/inflation/models';models.mkdir();(models/'fit.py').write_text('# model change')
    assert 'configuration_or_code_changed' in decide(root,data,frame,'inflation')['reasons']
    assert bundle_health('inflation',data/'inflation_models.pkl')
    revised=frame.copy();revised.loc['2026-08-01','rent']+=.5
    assert 'target_release_or_revision' in decide(root,data,revised,'inflation')['reasons']


def test_target_fingerprint_excludes_nonfinite_future_and_weekly_targets(tmp_path):
    _,_,frame,config=setup_policy(tmp_path)
    original=target_fingerprint('labor',frame,config,'2026-09-12')
    changed=frame.copy();changed['icsa']=123.;changed['icsa_monthly_avg']=444.
    changed.loc['2026-09-01']=np.nan
    assert target_fingerprint('labor',changed,config,'2026-09-12')==original
    with pytest.raises(ValueError,match='Duplicate'):
        target_fingerprint('labor',pd.concat([frame,frame.iloc[[0]]]),config,'2026-09-12')


def test_runner_refreshes_even_when_skipped_and_always_delegates_gdp(monkeypatch):
    import runner.refit as runner
    import runner.refit_policy as policy
    import shared.fred
    calls=[]
    interfaces={n:SimpleNamespace(REFIT_CADENCE='monthly',refit=lambda **kwargs:calls.append('fit')) for n in ('labor','inflation','gdp')}
    monkeypatch.setattr(runner,'_interfaces',lambda:interfaces)
    monkeypatch.setattr(shared.fred,'fetch_for_systems',lambda systems:calls.append('refresh') or {})
    monkeypatch.setattr(policy,'assess_refit',lambda *a,**k:dict(due=False,reasons=['unchanged']))
    monkeypatch.setattr(policy,'record_refit',lambda *a:calls.append('receipt'))
    monkeypatch.setattr(policy,'prepare_monthly_cache',lambda *a:calls.append('prepare'))
    monkeypatch.setattr(runner,'_refit_gdp_nowcast',lambda *a,**k:calls.append('gdp_nowcast'))
    result=runner.main()
    assert calls==['refresh','prepare','prepare','fit','gdp_nowcast'] and not result['errors']
    assert result['decisions']['gdp']['reasons']==['delegated_vintage_gate']


def test_runner_does_not_retry_internal_typeerror_or_receipt_failed_fit(monkeypatch):
    import runner.refit as runner
    import runner.refit_policy as policy
    calls=[]
    def fail(refresh,macro_df):
        calls.append('fit');raise TypeError('inside fitting')
    monkeypatch.setattr(runner,'_interfaces',lambda:{'labor':SimpleNamespace(REFIT_CADENCE='monthly',refit=fail)})
    monkeypatch.setattr(policy,'assess_refit',lambda *a,**k:dict(due=True,reasons=['forced']))
    monkeypatch.setattr(policy,'record_refit',lambda *a:calls.append('receipt'))
    result=runner.main(refresh=False,force=True)
    assert calls==['fit'] and result['required_failures']==['labor']
    assert 'inside fitting' in result['errors']['labor']


def test_inflation_inactive_v2_specs_not_missing_models(tmp_path):
    root,data,frame,config=setup_policy(tmp_path,'inflation')
    config['items']['rent_v2']={'fred_id':'RENT','target_col':'rent_yoy'}
    path=data/'inflation_models.pkl'
    payload=pickle.loads(path.read_bytes());payload['models']['config']=config
    path.write_bytes(pickle.dumps(payload))
    assert bundle_health('inflation',path)
    payload['models']['items'].pop('rent');path.write_bytes(pickle.dumps(payload))
    assert not bundle_health('inflation',path)


def test_ridge_result_health_and_future_receipt_recovery(tmp_path):
    root,data,frame,_=setup_policy(tmp_path)
    path=data/'labor_models.pkl';bundle=pickle.loads(path.read_bytes())
    bundle['nfp_model'].ridge_model.model=SimpleNamespace(coefs=np.array([1.]),intercept=2.,_model=object())
    path.write_bytes(pickle.dumps(bundle));assert bundle_health('labor',path)
    decision=decide(root,data,frame);record_refit(decision)
    receipt=__import__('pathlib').Path(decision['receipt_path']);payload=json.loads(receipt.read_text());payload['fitted_as_of']='2026-09-20';receipt.write_text(json.dumps(payload))
    assert 'future_dated_receipt' in decide(root,data,frame)['reasons']


def test_claims_only_rewrite_skips_but_monthly_coefficients_refit(tmp_path):
    root,data,frame,_=setup_policy(tmp_path)
    initial=decide(root,data,frame);record_refit(initial)
    path=data/'labor_models.pkl';bundle=pickle.loads(path.read_bytes())
    bundle['claims_model']=SimpleNamespace(model=SimpleNamespace(params=np.array([777.])))
    bundle['nfp_model']._last_ols_fc=999.
    bundle['nfp_model'].learning_history=[{'dynamic':'receipt'}]
    path.write_bytes(pickle.dumps(bundle))
    after=decide(root,data,frame)
    assert not after['due']
    assert after['current_bundle_sha256']!=after['receipt_bundle_sha256']
    bundle['nfp_model'].ols_model.model.params[0]+=1.
    path.write_bytes(pickle.dumps(bundle))
    assert 'monthly_core_changed_or_unreceipted' in decide(root,data,frame)['reasons']


def test_skipped_labor_refresh_restores_monthly_claims_history(tmp_path):
    from runner.refit_policy import prepare_monthly_cache
    root,data,frame,config=setup_policy(tmp_path)
    frame=frame.drop(columns='icsa_monthly_avg')
    weekly=pd.DataFrame({'icsa':[100.,200.,300.],'ccsa':[500.,600.,700.]},
                        index=pd.to_datetime(['2026-07-04','2026-07-11','2026-08-01']))
    weekly.to_parquet(data/'weekly_hf.parquet')
    before=target_fingerprint('labor',frame,config,'2026-09-12')
    enriched=prepare_monthly_cache('labor',frame,root=root,data_proc=data)
    assert enriched.loc['2026-07-01','icsa_monthly_avg']==150.
    assert enriched.loc['2026-08-01','ccsa_monthly_avg']==700.
    assert target_fingerprint('labor',enriched,config,'2026-09-12')==before


def test_skipped_inflation_refresh_rebuilds_external_and_residual_inputs(tmp_path,monkeypatch):
    from runner.refit_policy import prepare_monthly_cache
    import inflation.data.external_loaders
    import inflation.data.transforms
    root,data,frame,config=setup_policy(tmp_path,'inflation')
    config['items']['residual']={'fred_id':'residual','target_col':'other_yoy'}
    (root/'src/inflation/config/cpi_items.yaml').write_text(yaml.safe_dump(config))
    frame['other_yoy']=999.
    monkeypatch.setattr(inflation.data.external_loaders,'load_all_external',lambda macro,**kwargs:macro.assign(zori_yoy=2.))
    def residuals(macro,config):
        assert 'other_yoy' not in macro
        return macro.assign(other_yoy=3.)
    monkeypatch.setattr(inflation.data.transforms,'compute_all_residuals',residuals)
    before=target_fingerprint('inflation',frame,config,'2026-09-12')
    enriched=prepare_monthly_cache('inflation',frame,root=root,data_proc=data)
    assert (enriched.zori_yoy==2.).all() and (enriched.other_yoy==3.).all()
    assert target_fingerprint('inflation',enriched,config,'2026-09-12')==before


def test_ensemble_policy_change_and_unverifiable_core_refit(tmp_path,monkeypatch):
    import runner.refit_policy as policy
    root,data,frame,_=setup_policy(tmp_path)
    initial=decide(root,data,frame);record_refit(initial)
    path=data/'labor_models.pkl';bundle=pickle.loads(path.read_bytes())
    bundle['nfp_model'].weighting_policy='trailing_inverse_mse';path.write_bytes(pickle.dumps(bundle))
    assert 'monthly_core_changed_or_unreceipted' in decide(root,data,frame)['reasons']
    monkeypatch.setattr(policy,'monthly_core_fingerprint',lambda path:None)
    decision=decide(root,data,frame)
    assert 'unverifiable_monthly_core' in decision['reasons']
    with pytest.raises(RuntimeError,match='unverifiable'):record_refit(decision)


def test_cached_labor_payroll_levels_rederive_stale_differences(tmp_path):
    from runner.refit_policy import prepare_monthly_cache
    root,data,frame,config=setup_policy(tmp_path)
    config['targets']['nfp']['transform']='diff'
    (root/'src/labor/config/targets.yaml').write_text(yaml.safe_dump(config))
    frame['payems_level']=[150000.,150125.];frame['nfp']=999.
    frame.to_csv(data/'labor_monthly.csv')
    enriched=prepare_monthly_cache('labor',root=root,data_proc=data)
    assert enriched.loc['2026-08-01','nfp']==125.
    second=prepare_monthly_cache('labor',root=root,data_proc=data)
    assert second.loc['2026-08-01','nfp']==125.


def test_external_source_root_override_is_isolated(tmp_path):
    from inflation.data.external_loaders import load_all_external
    macro=pd.DataFrame(index=pd.to_datetime(['2026-07-01']))
    isolated=load_all_external(macro,root=tmp_path)
    assert list(isolated.columns)==[]
    folder=tmp_path/'data/external';folder.mkdir(parents=True)
    pd.DataFrame({'RegionType':['country'],'2026-07-01':[1234.]}).to_csv(folder/'zori_test.csv',index=False)
    isolated=load_all_external(macro,root=tmp_path)
    assert 'zori' not in isolated  # retired from automatic loading
    from inflation.data.external_loaders import load_zori
    explicit = load_zori(macro, root=tmp_path)
    assert explicit.loc['2026-07-01','zori']==1234.
