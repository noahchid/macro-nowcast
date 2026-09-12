"""Paired GDP bridge calendar-alignment screen on a frozen publication-lag grid.

Refits both bridge variants and their HF residual adjusters identically. Stored
factor/Kalman forecasts and ensemble weights are held fixed: this is a component
screen, not a full adaptive ensemble replay or a release-vintage accuracy claim.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT, BACKTEST_DIR, DATA_PROC
from shared.signal import _json_safe
from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.models.aggregator import GDPAggregator
from gdp.data.transforms import build_bridge_quarterly
from gdp.data.advance_gdp import load_advance_release_dates
from gdp.backtest.nowcast_trajectory import _mask_monthly, _mask_daily, _bridge_panel
from gdp.nowcast.hf_adjust import HFAdjuster, build_hf_quarterly, component_feature_map

BASELINE = '81f7b33'


def load_baseline():
    source = subprocess.check_output(['git','show',f'{BASELINE}:src/gdp/models/bridge_model.py'],cwd=ROOT,text=True)
    module = types.ModuleType('gdp_alignment_baseline')
    sys.modules[module.__name__] = module
    exec(compile(source,f'{BASELINE}:bridge_model.py','exec'),module.__dict__)
    return module,source


def metrics(values, actual):
    errors = np.asarray(values,float)-np.asarray(actual,float)
    errors = errors[np.isfinite(errors)]
    return {'n':len(errors),'mae':float(np.mean(abs(errors))),
            'rmse':float(np.sqrt(np.mean(errors**2))),'bias':float(np.mean(errors))}


def summarize(frame, excluded):
    # Retain all dates for reproduction, but score only strictly prerelease rows.
    if {'ref_date','release_date'} <= set(frame):
        frame = frame[pd.to_datetime(frame.ref_date) < pd.to_datetime(frame.release_date)].copy()
    groups = {'all_development':np.ones(len(frame),bool),
              'ex_covid_development':~frame.quarter.isin(excluded),
              'since_2023':frame.quarter >= '2023-Q1',
              'since_2025':frame.quarter >= '2025-Q1',
              'covid':frame.quarter.isin(excluded)}
    rows=[]
    for label,mask in groups.items():
        sample=frame.loc[mask]
        if sample.empty:continue
        for column in ('frozen_bridge','old_bridge','aligned_bridge','frozen_headline_fixed_weights','old_headline','aligned_headline_fixed_weights'):
            rows.append({'window':label,'forecast':column,'periods':sample.quarter.nunique(),
                         **metrics(sample[column],sample.actual_advance)})
    return pd.DataFrame(rows)


def run(grid_path, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    grid_path=Path(grid_path)
    manifest=json.loads(grid_path.with_suffix('.manifest.json').read_text())
    (output/'grid_manifest.json').write_text(json.dumps(manifest,indent=2))
    assert hashlib.sha256(grid_path.read_bytes()).hexdigest()==manifest['trajectory_sha256']
    for name,digest in manifest['sha256_inputs'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, f'Changed grid input: {name}'
    module,source=load_baseline()
    (output/'baseline_bridge_model.py').write_text(source)
    config=yaml.safe_load((ROOT/'src/gdp/config/gdp_components.yaml').read_text())
    daily_config=yaml.safe_load((ROOT/manifest['arguments']['daily_config']).read_text())
    configs={key:ComponentConfig.from_yaml(key,value) for key,value in config['components'].items()}
    old_configs={key:module.ComponentConfig.from_yaml(key,value) for key,value in config['components'].items()}
    excluded=config['meta'].get('exclude_quarters',[])
    monthly=pd.read_csv(DATA_PROC/'gdp_monthly.csv',index_col='date',parse_dates=True)
    quarterly=pd.read_csv(DATA_PROC/'gdp_quarterly.csv',index_col='date',parse_dates=True)
    daily=pd.read_parquet(DATA_PROC/'gdp_daily_hf.parquet')
    releases=load_advance_release_dates(ROOT/manifest['arguments']['advance_path'])
    merged=build_bridge_quarterly(monthly).join(quarterly,how='inner')
    targets=[column for column in merged if column.endswith('_growth')]
    grid=pd.read_csv(grid_path,parse_dates=['ref_date'])
    hf_full=build_hf_quarterly(daily,daily_config)
    component_map=component_feature_map(daily_config)
    agg=GDPAggregator(configs,config.get('groups',{}))
    fit_key=None;models={};adjusters={};rows=[];audits=[]
    for row in grid.itertuples():
        q=pd.Period(row.quarter.replace('-Q','Q'),freq='Q').start_time
        ref=row.ref_date
        mask=_mask_monthly(monthly,ref,manifest['arguments']['monthly_lag'])
        mask=mask.loc[mask.index < q+pd.offsets.QuarterBegin(startingMonth=1)]
        eligible=(releases.reindex(merged.index)<ref)&(merged.index<q)
        known=merged.index[eligible];train_end=known.max()
        training=build_bridge_quarterly(mask).join(merged[targets],how='left')
        training.loc[~eligible.reindex(training.index,fill_value=False),targets]=np.nan
        key=(q,tuple(known),mask.index.max())
        if key!=fit_key:
            for label,cls,cfgs in [('frozen',module.BridgeModel,old_configs),('old',module.BridgeModel,old_configs),('aligned',BridgeModel,configs)]:
                fitting_end = pd.Timestamp('2015-01-01') if label == 'frozen' else train_end
                children={}
                for name,cfg in cfgs.items():
                    model=cls(cfg,exclude_quarters=excluded)
                    if model.fit(training,str(fitting_end)):children[name]=model
                models[label]=children
                adjusters[label]=HFAdjuster.from_config(daily_config).fit(hf_full,
                    {name:model.residuals_clean for name,model in children.items()},component_map,
                    exclude_quarters=excluded,train_end=str(fitting_end))
            fit_key=key
        forecast_panel=_bridge_panel(mask,merged,q,ref,releases)
        hf_panel=build_hf_quarterly(_mask_daily(daily,ref,manifest['arguments']['daily_lag']),daily_config)
        record={'quarter':row.quarter,'ref_date':str(ref.date()),'release_date':str(pd.Timestamp(releases.loc[q]).date()),'actual_advance':row.actual_advance,
                'saved_bridge':row.bridge,'old_headline':row.nowcast,'bridge_weight':row.bridge_weight}
        for label in ('frozen','old','aligned'):
            forecasts={name:model.forecast_one(forecast_panel,q) for name,model in models[label].items()}
            if label=='aligned':
                for name,model in models[label].items():
                    for audit in getattr(model,'last_feature_audit',[]):
                        audits.append({'quarter':row.quarter,'ref_date':str(ref.date()),'component':name,**audit})
            if q in hf_panel.index:
                adjustable={name:value for name,value in forecasts.items()
                            if not getattr(models[label][name],'last_release_fallback',False)}
                adjusted,_,_=adjusters[label].adjust(adjustable,hf_panel.loc[q]);forecasts.update(adjusted)
            record[f'{label}_bridge']=agg.headline(forecasts)
            record[f'{label}_missing_components']=sum(not np.isfinite(forecasts.get(k,np.nan)) for k in configs)
            record[f'{label}_components']=json.dumps(_json_safe(forecasts),sort_keys=True)
        record['frozen_headline_fixed_weights']=row.nowcast+row.bridge_weight*(record['frozen_bridge']-record['old_bridge'])
        record['aligned_headline_fixed_weights']=row.nowcast+row.bridge_weight*(record['aligned_bridge']-record['old_bridge'])
        rows.append(record)
    result=pd.DataFrame(rows);audit_frame=pd.DataFrame(audits)
    max_delta=float(abs(result.old_bridge-result.saved_bridge).max())
    result.to_csv(output/'predictions.csv',index=False);audit_frame.to_csv(output/'feature_audit.csv',index=False)
    excluded_labels=[f'{pd.Timestamp(p).year}-Q{pd.Timestamp(p).quarter}' for p in excluded]
    scores=summarize(result,excluded_labels);scores.to_csv(output/'summary.csv',index=False)
    report={'purpose':'Calendar-alignment paired component screen; fixed factor/Kalman/weights; revised inputs, publication-lag approximation; no independent holdout.',
            'frozen_policy':'Legacy lookup, fit through2015Q1 with currentcomponentconfig; fixedfactor/Kalman/ensembleweights, not originalproductionbundle reconstruction.',
            'baseline_commit':BASELINE,'baseline_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'aligned_source_sha256':hashlib.sha256((ROOT/'src/gdp/models/bridge_model.py').read_bytes()).hexdigest(),
            'input_hashes_verified_against_grid_manifest':True,'input_sha256':manifest['sha256_inputs'],
            'grid_sha256':manifest['trajectory_sha256'],'rows':len(result),
            'timing_excluded_rows':int((pd.to_datetime(result.ref_date) >= pd.to_datetime(result.release_date)).sum()),
            'calendar_alignment_max_abs_delta':float(abs(result.aligned_bridge-result.old_bridge).max()),
            'baseline_max_abs_bridge_delta':max_delta,'baseline_reproduced':max_delta<1e-8,
            'feature_status_counts':dict(Counter(audit_frame.status)),
            'old_missing_components':int(result.old_missing_components.sum()),
            'aligned_missing_components':int(result.aligned_missing_components.sum()),
            'scores':scores.to_dict('records')}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    assert max_delta<1e-8,f'Baseline failed reproduction: {max_delta}'
    print(scores.to_string(index=False));print(f'Baseline max delta {max_delta:.3g}; {len(result)} paired dates')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid',type=Path,default=ROOT/'docs/gdp-hf-validation/baseline.csv')
    parser.add_argument('--output',type=Path,default=BACKTEST_DIR/'gdp_alignment')
    args=parser.parse_args();run(args.grid,args.output)
