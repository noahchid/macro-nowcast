import json
from types import SimpleNamespace

import pytest

from runner.health_check import REQUIRED_SIGNALS, validate_signals, validate_models
from shared.model_io import save_models, load_models


def signals(folder):
    for system in REQUIRED_SIGNALS:
        (folder/f'{system}.json').write_text(json.dumps({'system':system,'date':'2026-09-12',
            'target_period':'2026-09','point_estimate':2.,'ci_lower':1.,'ci_upper':3.,'probabilities':{'above':.4}}))


def test_missing_all_or_one_signal_fails(tmp_path):
    assert len(validate_signals(signals_dir=tmp_path,run_date='2026-09-12'))==7
    signals(tmp_path)
    assert validate_signals(True,'2026-09-12',tmp_path)==[]
    (tmp_path/'gdp.json').unlink()
    assert 'missing required signal' in validate_signals(True,'2026-09-12',tmp_path)[0]


def test_stale_complete_signal_set_cannot_pass(tmp_path):
    signals(tmp_path)
    assert len(validate_signals(True,'2026-09-13',tmp_path))==7


@pytest.mark.parametrize('change,expected', [({'point_estimate':True},'point estimate'),
    ({'ci_lower':4.},'reversed'),({'ci_upper':None},'bounds'),
    ({'probabilities':{'above':1.01}},'probability'),({'system':'labor'},'system'),
    ({'target_period':''},'target period')])
def test_malformed_signal_contract_fails(tmp_path,change,expected):
    signals(tmp_path);path=tmp_path/'gdp.json';data=json.loads(path.read_text());data.update(change);path.write_text(json.dumps(data))
    assert any(expected in error for error in validate_signals(True,'2026-09-12',tmp_path))


def test_regime_sahm_diagnostics_are_not_probabilities(tmp_path):
    signals(tmp_path);path=tmp_path/'labor.json';data=json.loads(path.read_text());data['probabilities']={'sahm_indicator':1.4,'sahm_distance':-.9};path.write_text(json.dumps(data))
    assert validate_signals(True,'2026-09-12',tmp_path)==[]


def model_bundles(folder):
    fitted=SimpleNamespace(model=object())
    save_models({'unemployment_model':fitted,'nfp_model':SimpleNamespace(ols_model=fitted,ridge_model=None)},folder/'labor_models.pkl')
    save_models({'models':{'items':{'x':fitted},'aggregator':object()}},folder/'inflation_models.pkl')
    bridges={key:fitted for key in ('pce_goods','pce_services','nonres_fixed_investment','residential_investment','inventories','government','net_exports')}
    save_models({'bridge_models':bridges,'factor_model':SimpleNamespace(second_stage=object()),'ensemble':object(),'aggregator':object()},folder/'gdp_models.pkl')


def test_cold_start_corruption_and_missing_bridge_are_visible(tmp_path):
    assert len(validate_models(tmp_path))==3
    model_bundles(tmp_path);assert validate_models(tmp_path)==[]
    path=tmp_path/'gdp_models.pkl';bundle=load_models(path);del bundle['bridge_models']['net_exports'];save_models(bundle,path)
    assert any('net_exports' in e for e in validate_models(tmp_path))
    path.write_bytes(b'corrupt')
    assert any('gdp bundle' in e for e in validate_models(tmp_path))


def test_unfitted_factor_and_valid_ar_fallback_are_distinguished(tmp_path):
    model_bundles(tmp_path)
    path=tmp_path/'gdp_models.pkl';bundle=load_models(path)
    bundle['bridge_models']['net_exports']._using_fallback=True
    save_models(bundle,path)
    assert validate_models(tmp_path)==[]
    bundle['factor_model'].second_stage=None;save_models(bundle,path)
    assert any('factor_model is unfitted' in error for error in validate_models(tmp_path))
