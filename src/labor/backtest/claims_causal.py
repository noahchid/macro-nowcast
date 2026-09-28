"""Offline first-release claims comparison; financial addition is experimental.

Caches retain historical vintages. Replays never fetch or mutate production data.
Legacy recursive predictions append only their own predictions to the frozen
available panel; corrected ClaimsModel performs its own calendar recursion.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pandas as pd
from shared.vintage import read_cache
from fed.data import asof_series
from labor.data.release_outcomes import release_table
from labor.models.claims_model import ClaimsModel
from labor.models.model_registry import build_target_configs
from shared.paths import ROOT, DATA_PROC, BACKTEST_DIR
from shared.signal import _json_safe

FINANCE={'credit_spread':'BAMLC0A4CBBB','yield_10y2y':'T10Y2Y','vix':'VIXCLS'}


def weekly_snapshot(frames, cutoff):
    values={name:asof_series(frames[sid],cutoff) for name,sid in {'icsa':'ICSA','ccsa':'CCSA'}.items()}
    for name,sid in FINANCE.items():
        series=asof_series(frames[sid],cutoff).resample('W-SAT').mean()
        values[name]=series[series.index<cutoff]  # completed financial weeks only
    return pd.DataFrame(values).sort_index().asfreq('W-SAT')


def legacy_recursive(model, panel, target):
    frame=panel.copy();known=frame.icsa.dropna()
    if known.empty:return np.nan
    week=known.index.max()+pd.Timedelta(days=7);forecast=np.nan
    while week<=target:
        forecast=model.forecast_one(frame,week)
        if not np.isfinite(forecast):return np.nan
        frame.loc[week,'icsa']=forecast
        frame=frame.sort_index();week+=pd.Timedelta(days=7)
    return float(forecast)


def baseline_forecasts(panel,target):
    series=panel.icsa.dropna();last=series.index.max();regular=series.asfreq('W-SAT')
    result={'last_known':float(series.iloc[-1]),'last_four_week_mean':float(regular.iloc[-4:].mean()) if regular.iloc[-4:].notna().all() and len(regular)>=4 else np.nan}
    pairs=pd.concat([regular.rename('actual'),regular.shift(1).rename('lag')],axis=1).dropna().loc['2010-01-01':]
    prediction=float(series.iloc[-1])
    if len(pairs)>=26:
        coef=np.linalg.lstsq(np.column_stack([np.ones(len(pairs)),pairs.lag]),pairs.actual,rcond=None)[0]
        for _ in range(int((target-last).days/7)):prediction=float(coef[0]+coef[1]*prediction)
        result['ar1']=prediction
    else:result['ar1']=np.nan
    return result


def paired_scores(predictions):
    """Compare each policy only on the same finite target/horizon observations."""
    results=[]
    core=['legacy_core','corrected_core','last_known','last_four_week_mean','ar1']
    for cohort,models in [('core_and_baselines',core),('financial_common',core+['corrected_financial_experimental'])]:
        selected=predictions[predictions.model.isin(models)].copy()
        panel=selected.pivot(index=['target_period','horizon_days'],columns='model',values='forecast')
        panel=panel.reindex(columns=models).replace([np.inf,-np.inf],np.nan).dropna(subset=models)
        actuals=selected.drop_duplicates(['target_period','horizon_days']).set_index(['target_period','horizon_days']).actual_first
        panel=panel.join(actuals).reset_index()
        for label,mask in {'all':np.ones(len(panel),bool),'excluding_2020':~panel.target_period.str.startswith('2020'),
                           'before_2023':panel.target_period<'2023','since_2023':panel.target_period>='2023','since_2025':panel.target_period>='2025'}.items():
            for horizon,group in panel.loc[mask].groupby('horizon_days'):
                for name in models:
                    error=group[name]-group.actual_first
                    results.append({'cohort':cohort,'window':label,'horizon_days':int(horizon),'model':name,'n':len(group),
                        'mae':float(abs(error).mean()),'rmse':float(np.sqrt((error**2).mean())),'bias':float(error.mean())})
    return pd.DataFrame(results)


def run(output,start='2015-01-01',as_of='2026-09-12',horizons=(28,14,7,1)):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    corrected_source=(ROOT/'src/labor/models/claims_model.py').read_bytes()
    (output/'corrected_claims_model.py').write_bytes(corrected_source)
    paths={sid:DATA_PROC/'fed_vintages'/f'{sid}.parquet' for sid in ['ICSA','CCSA']}
    paths.update({sid:output/'input_cache'/f'{sid}.parquet' for sid in FINANCE.values()})
    hashes={sid:hashlib.sha256(path.read_bytes()).hexdigest() for sid,path in paths.items()}
    frames={sid:read_cache(path,sid) for sid,path in paths.items()}
    outcomes=release_table(frames['ICSA'],'icsa',as_of,start=start)
    source=subprocess.check_output(['git','show','3b98d5d:src/labor/models/claims_model.py'],cwd=ROOT,text=True)
    module=types.ModuleType('legacy_claims_causal');sys.modules[module.__name__]=module
    exec(compile(source,'3b98d5d:claims_model.py','exec'),module.__dict__)
    (output/'legacy_claims_model.py').write_text(source)
    core=copy.deepcopy(build_target_configs()['icsa'])
    core.predictors=[p for p in core.predictors if p.get('source')!='daily']
    core.model_scale,core.estimator='level','ols'  # item 11 evaluated the level/OLS core
    for pred in core.predictors:
        if pred.get('transform')=='ma4':pred['lag']=1
        if pred['name']=='ccsa':pred['lag']=2
    old=copy.deepcopy(core)
    for pred in old.predictors:
        if pred.get('transform')=='ma4':pred['lag']=0
        if pred['name']=='ccsa':pred['lag']=1
    full=copy.deepcopy(core)
    full.predictors += [{'name':name,'source':'daily','lag':1,'transform':'weekly_avg'} for name in FINANCE]
    rows=[];cached={}
    for outcome_index,obs in enumerate(outcomes.itertuples()):
        if outcome_index % 50 == 0:print(f"Claims replay {outcome_index}/{len(outcomes)}",flush=True)
        target,release=pd.Timestamp(obs.target_period),pd.Timestamp(obs.release_date)
        for horizon in horizons:
            cutoff=release-pd.Timedelta(days=horizon)
            if cutoff not in cached:cached[cutoff]=weekly_snapshot(frames,cutoff)
            panel=cached[cutoff];known=panel.icsa.dropna()
            if known.empty:continue
            last=known.index.max();training=panel.loc['2010-01-01':last]
            common={'target_period':str(target.date()),'release_date':str(release.date()),'forecast_date':str(cutoff.date()),
                'horizon_days':horizon,'steps':int((target-last).days/7),'last_known_target':str(last.date()),'actual_first':obs.actual_first}
            for name,cls,cfg in [('legacy_core',module.ClaimsModel,old),('corrected_core',ClaimsModel,core),('corrected_financial_experimental',ClaimsModel,full)]:
                model=cls(cfg)
                finance_insufficient=False
                if name=='corrected_financial_experimental':
                    prepared=model.prepare_features(training)
                    finance_insufficient=(len(prepared)<52 or bool(model.omitted_predictors) or
                        not all(f'{name}_lag1' in model.feature_cols for name in FINANCE))
                fitted=model.fit(training,str(last.date())) if not finance_insufficient else False
                forecast=(legacy_recursive(model,panel,target) if name=='legacy_core' else model.forecast_one(panel,target)) if fitted else np.nan
                if name=='corrected_financial_experimental' and model._using_fallback:forecast=np.nan
                audit=getattr(model,'last_feature_audit',{})
                ci_lower,ci_upper=np.nan,np.nan
                if fitted and np.isfinite(forecast):
                    samples=model.bootstrap_samples(forecast,n_boot=500,rng=np.random.default_rng(42))
                    if np.isfinite(samples).all():ci_lower,ci_upper=map(float,np.quantile(samples,[.05,.95]))
                audits=audit if isinstance(audit,list) else []
                rows.append(dict(common,model=name,forecast=forecast,
                    status='insufficient_financial_training' if finance_insufficient else 'fit_failed' if not fitted else 'fallback' if name=='corrected_financial_experimental' and model._using_fallback else 'missing_forecast' if not np.isfinite(forecast) else 'fallback' if model._using_fallback else 'ok',
                    fallback=bool(model._using_fallback),ci_lower=ci_lower,ci_upper=ci_upper,
                    omitted_predictors=json.dumps(getattr(model,'omitted_predictors',[])),
                    projected_carry_features=sum(item.get('status')=='projected_carry' for item in audits),
                    recursive_features=sum(item.get('status')=='recursive_forecast' for item in audits),feature_audit=json.dumps(_json_safe(audit),sort_keys=True),
                    provenance='release_vintage_refit',training_feature_policy='target_contaminated_ma4' if name=='legacy_core' else 'causal_prior_week'))
            for name,forecast in baseline_forecasts(panel,target).items():
                rows.append(dict(common,model=name,forecast=forecast,status='ok' if np.isfinite(forecast) else 'missing_forecast',fallback=False,feature_audit='{}',provenance='release_vintage_baseline',training_feature_policy='causal_prior_week'))
    predictions=pd.DataFrame(rows);predictions.to_csv(output/'predictions.csv',index=False)
    outcomes.to_csv(output/'outcomes.csv',index=False)
    paired_scores(predictions).to_csv(output/'paired_summary.csv',index=False)
    summaries=[]
    masks={'all':np.ones(len(predictions),bool),'excluding_2020':~predictions.target_period.str.startswith('2020'),
           'before_2023':predictions.target_period<'2023','since_2023':predictions.target_period>='2023','since_2025':predictions.target_period>='2025'}
    for window,mask in masks.items():
        for (name,horizon),group in predictions.loc[mask].groupby(['model','horizon_days']):
            errors=group.forecast-group.actual_first;finite=np.isfinite(errors);values=errors[finite]
            intervals=np.isfinite(group.ci_lower)&np.isfinite(group.ci_upper)&np.isfinite(group.actual_first)
            summaries.append({'window':window,'model':name,'horizon_days':int(horizon),'attempted':len(group),'scored':int(finite.sum()),
                'fallbacks':int(group.fallback.sum()),'negative_forecasts':int((group.forecast<0).sum()),
                'intervals':int(intervals.sum()),'raw_bootstrap_coverage90':float(((group.loc[intervals,'actual_first']>=group.loc[intervals,'ci_lower'])&(group.loc[intervals,'actual_first']<=group.loc[intervals,'ci_upper'])).mean()),
                'raw_bootstrap_mean_width90':float((group.loc[intervals,'ci_upper']-group.loc[intervals,'ci_lower']).mean()),
                'carry_features':int(group.projected_carry_features.fillna(0).sum()),'mae':float(abs(values).mean()),'rmse':float(np.sqrt((values**2).mean())),'bias':float(values.mean())})
    pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False)
    assert hashes=={sid:hashlib.sha256(path.read_bytes()).hexdigest() for sid,path in paths.items()}
    assert corrected_source==(ROOT/'src/labor/models/claims_model.py').read_bytes(), 'Claims source changed during replay'
    report={'purpose':'First-release claims vintage development comparison; old MA4 training includes target and is a contaminated comparator, not valid training skill.',
            'as_of':as_of,'start':start,'horizons':list(horizons),'input_sha256':hashes,'input_files':{k:str(v) for k,v in paths.items()},
            'baseline_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'corrected_source_sha256':hashlib.sha256(corrected_source).hexdigest(),
            'training_floor':'2010-01-01 for all fitted variants, including old comparator; isolates feature leakage from training-floor changes',
            'intervals':'Terminal-model residual bootstrap,500draws seed42; descriptive only, not horizon-calibrated or validated for recursive uncertainty',
            'financial_addition':'experimental only; production core unchanged','cache_coverage':{sid:{'first_observation':str(f.date.min()),'last_observation':str(f.date.max()),'last_vintage':str(f.realtime_start.max())} for sid,f in frames.items()},
            'rows':len(predictions),'outcomes':len(outcomes),
            'status_counts':predictions.groupby('model').status.value_counts().unstack(fill_value=0).to_dict('index'),'summaries':summaries}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False));print(f'Completed {len(outcomes)} outcomes, {len(predictions)} forecasts');return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=BACKTEST_DIR/'claims_causal');parser.add_argument('--start',default='2015-01-01');parser.add_argument('--as-of',default='2026-09-12');args=parser.parse_args();run(args.output,args.start,args.as_of)
