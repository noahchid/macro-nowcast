"""GDP input-vintage replay on the frozen item10 forecast grid.

Offline by default. Historical releases are fetched separately into an isolated
research cache; no revised input is substituted for an unavailable vintage.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT
from shared.signal import _json_safe
from gdp.backtest.nowcast_trajectory import run_trajectory
from gdp.backtest.integrated_alignment_report import point_metrics, interval_metrics
from gdp.data.transforms import build_bridge_quarterly
from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates
from gdp.models.bridge_model import ComponentConfig

OUTPUT = ROOT/'results/backtest/gdp_vintages'


def score_comparison(baseline, candidate):
    keys=['quarter','ref_date']
    left=baseline.sort_values(keys).reset_index(drop=True)
    right=candidate.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[keys],right[keys])
    np.testing.assert_allclose(left.actual_advance,right.actual_advance)
    eligible=left.days_to_release>0
    covid=left.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])
    masks={'all_prerelease':eligible,'excluding_covid':eligible&~covid,
           'before_2023':eligible&~covid&(left.quarter<'2023-Q1'),
           'since_2023':eligible&(left.quarter>='2023-Q1'),
           'since_2025':eligible&(left.quarter>='2025-Q1'),'covid':eligible&covid}
    for label,lo,hi in [('1_7d',1,7),('8_21d',8,21),('22_45d',22,45),('46_75d',46,75),('over75d',76,9999)]:
        masks[label]=eligible&left.days_to_release.between(lo,hi)
    report={}
    for window,mask in masks.items():
        common=mask&np.isfinite(left.nowcast)&np.isfinite(right.nowcast)
        item={'attempted':int(mask.sum()),'paired_dates':int(common.sum()),
              'paired_quarters':int(left.loc[common,'quarter'].nunique())}
        band_common=common.copy()
        for frame in [left,right]:
            band_common &= np.isfinite(frame.ci_lower)&np.isfinite(frame.ci_upper)&(frame.ci_lower<=frame.ci_upper)
        item['paired_interval_dates']=int(band_common.sum())
        for name,frame in [('revised_lag_baseline',left),('input_vintage',right)]:
            item[name]={'point':point_metrics(frame.loc[common]) if common.any() else {'n':0,'missing':0,'mae':None,'rmse':None,'bias':None},
                        'bootstrap90':interval_metrics(frame.loc[band_common]),
                        'missing_headline':int((~np.isfinite(frame.loc[mask,'nowcast'])).sum()),
                        'missing_by_model':{col:int((~np.isfinite(frame.loc[mask,col])).sum()) for col in ['bridge','factor','kalman']}}
        report[window]=item
    return report


def run(output=OUTPUT, *, value_policy='asof', max_quarters=None, n_boot=200, coefficient_cadence='input_change'):
    from gdp.data.vintage_inputs import GDPVintageInputs
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    base_path=ROOT/'results/backtest/gdp_alignment/integrated.csv'
    base=pd.read_csv(base_path)
    if max_quarters is not None:
        base=base[base.quarter.isin(sorted(base.quarter.unique())[:max_quarters])].copy()
    config_path=ROOT/'src/gdp/config/gdp_components.yaml'
    daily_path=ROOT/'results/backtest/gdp_hf/baseline_config.yaml'
    advance_path=ROOT/'results/backtest/release_scorecards/gdp_advance_refreshed.csv'
    manifest=json.loads(base_path.with_suffix('.manifest.json').read_text())
    assert hashlib.sha256(base_path.read_bytes()).hexdigest()==manifest['trajectory_sha256']
    for path in [config_path,daily_path,advance_path]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256_inputs'][str(path.relative_to(ROOT))], f'Baseline policy/target changed: {path.name}'
    cfg=yaml.safe_load(config_path.read_text());daily_cfg=yaml.safe_load(daily_path.read_text())
    configs={k:ComponentConfig.from_yaml(k,c) for k,c in cfg['components'].items()}
    monthly_path=ROOT/'data/processed/gdp_monthly.csv';quarterly_path=ROOT/'data/processed/gdp_quarterly.csv'
    # Revised frames establish only the historical quarter grid/train_start in
    # provider mode. Every model input and fitted target comes from snapshots.
    monthly=pd.read_csv(monthly_path,index_col='date',parse_dates=True)
    quarterly=pd.read_csv(quarterly_path,index_col='date',parse_dates=True)
    start=pd.Period(cfg['meta']['train_start'],freq='Q').start_time
    grid_panel=build_bridge_quarterly(monthly).join(quarterly,how='inner').loc[start:]
    frames=GDPVintageInputs(config=cfg,daily_config=daily_cfg,cache_dir=OUTPUT/'input_cache')
    fits=None
    if coefficient_cadence == 'production_gate':
        if value_policy != 'asof':
            raise ValueError('Production gate replay requires asof training and inference values')
        from gdp.backtest.cadence import ScheduledGDPFits
        fits=ScheduledGDPFits(frames,cfg)
    elif coefficient_cadence != 'input_change':
        raise ValueError('Unknown coefficient cadence')
    inputs=[base_path,config_path,daily_path,advance_path,monthly_path,quarterly_path,
            *sorted((OUTPUT/'input_cache').glob('*.csv'))]
    source=[Path(__file__),ROOT/'src/gdp/backtest/nowcast_trajectory.py',ROOT/'src/gdp/data/vintage_inputs.py',ROOT/'src/gdp/data/transforms.py',ROOT/'src/gdp/backtest/integrated_alignment_report.py',
            *sorted((ROOT/'src/gdp/models').glob('*.py')),ROOT/'src/gdp/nowcast/hf_adjust.py',ROOT/'src/gdp/nowcast/daily_engine.py']
    if fits is not None:
        source += [ROOT/'src/gdp/backtest/cadence.py',ROOT/'src/gdp/training.py',ROOT/'src/gdp/quarterly_update.py']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+source}
    def snapshot(ref):
        return frames.snapshot(ref,value_policy=value_policy)
    result=run_trajectory(grid_panel,monthly,pd.DataFrame(),configs,cfg['groups'],
        load_advance_gdp(advance_path),load_advance_release_dates(advance_path),
        oos_start=str(pd.Period(base.quarter.min().replace('-',''),freq='Q').start_time.date()),
        n_boot=n_boot,exclude_quarters=cfg['meta']['exclude_quarters'],kalman_config=cfg['meta']['kalman_dfm'],
        daily_config=daily_cfg,snapshot_provider=snapshot,reference_grid=base[['quarter','ref_date']],fit_snapshot_provider=fits)
    keys=['quarter','ref_date']
    if result.empty:
        result=pd.DataFrame(columns=keys+['days_to_release','actual_advance','nowcast','bridge','factor','kalman','ci_lower','ci_upper'])
    result['ref_date']=pd.to_datetime(result.ref_date).dt.strftime('%Y-%m-%d')
    if result.duplicated(keys).any():raise ValueError('Duplicate replay date')
    aligned=base[keys+['days_to_release','actual_advance']].merge(result.drop(columns=['days_to_release','actual_advance']),on=keys,how='left',validate='one_to_one')
    for col in ['nowcast','bridge','factor','kalman','ci_lower','ci_upper']:
        aligned[col]=pd.to_numeric(aligned[col],errors='coerce')
    aligned['replay_status']=np.where(np.isfinite(pd.to_numeric(aligned.nowcast,errors='coerce')),'emitted','missing_forecast_or_insufficient_history')
    aligned.to_csv(output/'predictions.csv',index=False)
    if fits is not None:
        (output/'fit_receipts.json').write_text(json.dumps(_json_safe(fits.receipts),indent=2,allow_nan=False))
    coverage=frames.coverage()
    report={'purpose':'GDP vintage coefficient-cadence development comparison; ensemble and raw interval comparison policies retained.',
            'value_policy':value_policy,'coefficient_cadence':coefficient_cadence,'grid_dates':len(base),'timing_excluded':int((base.days_to_release<=0).sum()),
            'coverage':coverage,'sha256':hashes,'windows':score_comparison(base,aligned),
            'limitations':['Reused development grid, not independent holdout.','Date-only coefficient refit simulation; historical workflow/cache incidents and production ensemble/calibrator states are not reconstructed.',
            'Baseline has revised values and approximate publication lags, so difference combines availability, revisions and refit timing.',
            'Approximate component shares and existing HF/ensemble/uncertainty policies retained.']}
    assert hashes=={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in hashes},'Replay source or input changed'
    report['predictions_sha256']=hashlib.sha256((output/'predictions.csv').read_bytes()).hexdigest()
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    print(json.dumps(_json_safe(report['windows']),indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--max-quarters',type=int)
    parser.add_argument('--n-boot',type=int,default=200)
    parser.add_argument('--value-policy',choices=['asof','latest_on_available_dates'],default='asof')
    parser.add_argument('--coefficient-cadence',choices=['input_change','production_gate'],default='input_change')
    args=parser.parse_args();run(args.output,value_policy=args.value_policy,max_quarters=args.max_quarters,n_boot=args.n_boot,coefficient_cadence=args.coefficient_cadence)
