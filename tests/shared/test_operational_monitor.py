from types import SimpleNamespace
import json
import hashlib
import pandas as pd
import pytest
from runner.operational_monitor import bias_checks, monitor_run
from shared.release_scorecard_report import verify_trajectory_manifest


def test_bias_counts_unique_observed_releases_and_excludes_backdated_runs():
    records=[];outcomes=[]
    for p in pd.period_range('2025-01',periods=8,freq='M'):
        day=str(p.end_time.date());release=str((p+1).start_time.date())
        outcomes.append({'target':'nfp','target_period':str(p),'release_date':release,'actual_first':100.})
        for i in range(3):
            records.append({'system':'labor_payrolls','provenance':'observed_run','run_date':day,
                            'emitted_at':day+f'T1{i}:00:00-04:00','target_period':str(p),'record_id':str(i),
                            'signal':{'point_estimate':200.}})
    records.append(dict(records[-1],provenance='restated',signal={'point_estimate':-10000.}))
    check=next(x for x in bias_checks(records,pd.DataFrame(outcomes),'2025-10-01') if x['target']=='nfp')
    assert check['n']==8 and check['bias']==100. and check['status']=='bias_alert'
    earlier=next(x for x in bias_checks(records,pd.DataFrame(outcomes),'2025-09-01') if x['target']=='nfp')
    assert earlier['n']==7 and earlier['status']=='awaiting_observed_history'


def test_monitor_persists_immutable_receipt_and_surfaces_partial_system_checks(tmp_path):
    results={'gdp':{'warnings':[],'result':SimpleNamespace(component_forecasts={},release_fallbacks={},hf_diagnostics={})}}
    check={'system':'gdp','series':'x','status':'overdue'}
    out=monitor_run(results,{},'2026-09-12',tmp_path/'data',tmp_path/'reports',tmp_path/'archive',tmp_path/'blobs',[check])
    assert any(x['status']=='missing_forecast' for x in out['model_checks'])
    assert results['gdp']['warnings']
    assert len(list((tmp_path/'archive/operations/2026-09-12').glob('*.json')))==1
    monitor_run({'gdp':{'warnings':[],'result':results['gdp']['result']}},{},'2026-09-12',tmp_path/'data',tmp_path/'reports',tmp_path/'archive',tmp_path/'blobs',[check])
    assert len(list((tmp_path/'archive/operations/2026-09-12').glob('*.json')))==1


def test_stale_trajectory_manifest_cannot_score_as_verified(tmp_path):
    path=tmp_path/'trajectory.csv';path.write_text('x\n1\n')
    assert verify_trajectory_manifest(path)['status']=='missing_manifest'
    path.with_suffix('.manifest.json').write_text(json.dumps({'trajectory_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}))
    assert verify_trajectory_manifest(path)['status']=='verified'
    path.write_text('x\n2\n')
    with pytest.raises(ValueError,match='checksum'):verify_trajectory_manifest(path)


def test_scorecard_preserves_input_hash_before_overwriting_outcomes(tmp_path):
    from shared.release_scorecard_report import build
    trajectory=tmp_path/'trajectory.csv'
    pd.DataFrame([dict(quarter='2025-Q1',ref_date='2025-04-01',nowcast=2.)]).to_csv(trajectory,index=False)
    trajectory.with_suffix('.manifest.json').write_text(json.dumps({'trajectory_sha256':hashlib.sha256(trajectory.read_bytes()).hexdigest()}))
    # The output may reuse an input filename; source hashes must describe inputs.
    outcomes=tmp_path/'outcomes.csv'
    pd.DataFrame([dict(target='gdp',target_period='2025-Q1',release_date='2025-04-30',actual_first=1.,actual_revised=1.5)]).to_csv(outcomes,index=False)
    original=hashlib.sha256(outcomes.read_bytes()).hexdigest()
    labor=tmp_path/'labor.csv'
    pd.DataFrame([dict(target='nfp',target_period='2025-03-01',release_date='2025-04-04',actual_first=100.,actual_revised=110.)]).to_csv(labor,index=False)
    build(trajectory,labor,[],tmp_path,gdp_outcomes=outcomes)
    manifest=json.loads((tmp_path/'manifest.json').read_text())
    assert manifest['sources'][str(outcomes)]==original
    assert manifest['trajectory_verification']['status']=='verified'
    for filename,digest in manifest['outputs'].items():
        assert digest==hashlib.sha256((tmp_path/filename).read_bytes()).hexdigest()
    assert manifest['outputs']['outcomes.csv']!=original


def test_routine_release_fallbacks_stay_out_of_email_notices(tmp_path):
    import yaml
    from shared.paths import ROOT
    names = yaml.safe_load((ROOT/'src/gdp/config/gdp_components.yaml').read_text())['components']
    forecasts = {name: 1.0 for name in names}
    result = SimpleNamespace(component_forecasts=forecasts, release_fallbacks={'pce_goods': True, 'government': True},
                             hf_diagnostics={}, bridge_headline=1., factor_headline=1., kalman_headline=1.)
    out = monitor_run({'gdp': {'warnings': [], 'result': result}}, {}, '2026-10-05', tmp_path/'data',
                      tmp_path/'reports', tmp_path/'archive', tmp_path/'blobs', [])
    assert {(x['component'], x['status']) for x in out['model_checks']} == {('pce_goods', 'release_fallback'),
                                                                            ('government', 'release_fallback')}
    assert out['notices']['gdp'] == []
