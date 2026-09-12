"""Local-only operational smoke for payroll learning persistence and equal weights.

Historical receipts in this smoke are synthetic fixtures written only to a
TemporaryDirectory. They are not real historical production forecast evidence.
No network, production daily/refit entry points, signals, or model writes occur.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import tempfile

import numpy as np
import pandas as pd

from labor.ensemble_history import refresh_history, PAYEMS_CACHE
from labor.models.ensemble_model import EnsembleNFPModel
from labor.models.model_registry import build_target_configs
from labor.training import fit_available
from shared.forecast_archive import archive_signal, ARCHIVE_ROOT, iter_records
from shared.paths import DATA_PROC, ROOT, BACKTEST_DIR
from shared.signal import _json_safe


def run(output, as_of='2026-09-12', monthly_path=None):
    paths = {'monthly': Path(monthly_path) if monthly_path else DATA_PROC/'labor_monthly.csv', 'model': DATA_PROC/'labor_models.pkl',
             'config': ROOT/'src/labor/config/targets.yaml', 'vintages': PAYEMS_CACHE,
             'local_monthly': DATA_PROC/'labor_monthly.csv'}
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
              for key,path in paths.items()}
    config = build_target_configs()['nfp']
    assert config.ensemble.get('weighting_policy') == 'equal'
    local = pd.read_csv(paths['local_monthly'], index_col='date', parse_dates=True)
    local_model = EnsembleNFPModel(config)
    assert fit_available(local_model, local, as_of=as_of)
    local_point = local_model.forecast_one(local, pd.Timestamp(as_of))
    finite_targets = pd.to_numeric(local.nfp, errors='coerce')
    local_case = {'input': str(paths['local_monthly']), 'as_of': as_of,
                  'latest_finite_nfp_reference': str(finite_targets[np.isfinite(finite_targets)].index.max().date()),
                  'point': float(local_point) if np.isfinite(local_point) else None,
                  'status': 'finite' if np.isfinite(local_point) else 'missing_as_expected_with_stale_inputs',
                  'note': 'No fetch; calendar carry limits correctly retain missing predictors when local cache is obsolete.'}
    monthly = pd.read_csv(paths['monthly'], index_col='date', parse_dates=True)
    model = EnsembleNFPModel(config)
    assert fit_available(model, monthly, as_of=as_of)
    observed_receipts = list(iter_records(ARCHIVE_ROOT, system='labor_payrolls'))
    actual_status = refresh_history(model, as_of)
    actual_pairs = actual_status['scored_targets']
    if not observed_receipts:
        assert actual_pairs == 0 and model.learning_history == []
    point = model.forecast_one(monthly, pd.Timestamp(as_of))
    ols, ridge = model._last_ols_fc, model._last_ridge_fc
    assert np.isfinite([point, ols, ridge]).all()
    old_equal_point = .5 * ols + .5 * ridge
    assert point == old_equal_point
    rng = np.random.default_rng(42)
    old_draws = .5 * model.ols_model.bootstrap_samples(ols,n_boot=2000,rng=rng)
    old_draws += .5 * model.ridge_model.bootstrap_samples(ridge,n_boot=2000,rng=rng)
    draws = model.bootstrap_samples(point,n_boot=2000,rng=np.random.default_rng(42))
    np.testing.assert_array_equal(draws,old_draws)
    assert np.isfinite(draws).all()
    restored = pickle.loads(pickle.dumps(model))
    assert restored.forecast_one(monthly,pd.Timestamp(as_of)) == point
    np.testing.assert_array_equal(restored.bootstrap_samples(point,n_boot=2000,rng=np.random.default_rng(42)),draws)

    with tempfile.TemporaryDirectory(prefix='labor-ensemble-smoke-') as temporary:
        directory=Path(temporary); archive=directory/'archive'; vintage=directory/'PAYEMS.parquet'
        def receipt(day, ols, ridge, hour=15, runtime=None):
            payload={'system':'labor_payrolls','date':day,'target_period':day[:7],
                     'point_estimate':(ols+ridge)/2,'ci_lower':0.,'ci_upper':300.,
                     'components':{'nfp_ensemble':{'ols':ols,'ridge':ridge}}}
            timestamp=datetime.fromisoformat(day).replace(hour=hour,tzinfo=timezone.utc)
            return archive_signal(payload,archive_root=archive,emitted_at=timestamp,code={},runtime=runtime)
        receipt('2026-07-10',80.,160.)
        receipt('2026-07-30',110.,90.,hour=14)
        july=receipt('2026-07-30',120.,80.,hour=16)
        august=receipt('2026-08-31',110.,130.)
        pd.DataFrame({'date':pd.to_datetime(['2026-06-01','2026-07-01','2026-07-01','2026-08-01']),
                      'realtime_start':pd.to_datetime(['2026-07-02','2026-08-07','2026-09-04','2026-09-04']),
                      'value':[1000.,1100.,1130.,1220.]}).to_parquet(vintage,index=False)
        first=refresh_history(model,'2026-09-05',archive,vintage)
        assert first['scored_targets']==2
        assert [entry['record_id'] for entry in model.learning_history]==[july['record_id'],august['record_id']]
        assert [entry['actual_first'] for entry in model.learning_history]==[100.,90.]
        history=pickle.loads(pickle.dumps(model.learning_history))
        repeated=refresh_history(model,'2026-09-05',archive,vintage)
        assert repeated['new_targets']==0 and model.learning_history==history
        assert fit_available(model,monthly,as_of=as_of)
        assert model.learning_history==history
        after_refit=refresh_history(model,'2026-09-05',archive,vintage)
        assert after_refit['new_targets']==0 and model.learning_history==history
        assert pickle.loads(pickle.dumps(model)).learning_history==history
        # Archive the already validated history in a later genuine-format fixture
        # receipt, then delete outcome cache and start with a newly fitted model.
        receipt('2026-09-05',100.,100.,runtime={'nfp_learning_history':history})
        vintage.unlink()
        cold=EnsembleNFPModel(config)
        assert fit_available(cold,monthly,as_of=as_of)
        recovered=refresh_history(cold,'2026-09-06',archive,vintage)
        assert cold.learning_history==history and recovered['preserved_targets']==2
        assert cold.get_weights()==(.5,.5)
        synthetic={'first_update':first,'repeat_update':repeated,'refit_update':after_refit,
                   'missing_cache_recovery':recovered,'paired_history':history,
                   'latest_receipt_per_target_once':True,'preserved_after_refit':True,
                   'serialized_history_exact':True,'recovered_from_archived_runtime':True,
                   'production_weights':[.5,.5]}
    assert hashes=={key:hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
                   for key,path in paths.items()}
    report={'purpose':'Operational smoke, not accuracy evidence. Synthetic historical receipts remain temporary fixtures.',
            'as_of':as_of,'monthly_input':str(paths['monthly']),'input_sha256':hashes,'file_hashes_unchanged':True,'network_requests':0,
            'actual_archive':actual_status,'actual_observed_pairs':actual_pairs,'local_cache_case':local_case,
            'equal_weight_inference':{'point':point,'ols':ols,'ridge':ridge,
                 'ci_90':np.quantile(draws,[.05,.95]).tolist(),'old_equal_point_exact':True,
                 'old_equal_bootstrap_exact':True,'serialization_exact':True,'n_boot':2000,'seed':42},
            'synthetic_fixture_checks':synthetic}
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    print(f'Labor ensemble operational smoke passed: {output}')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=BACKTEST_DIR/'labor_ensemble_learning/live_smoke.json')
    parser.add_argument('--date',default='2026-09-12')
    parser.add_argument('--monthly',type=Path,default=DATA_PROC/'labor_monthly.csv')
    args=parser.parse_args();run(args.output,args.date,args.monthly)


if __name__=='__main__':main()
