"""Offline claims policy screen on the frozen causal replay's release grid."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.vintage import read_cache
import statsmodels.api as sm
from shared.paths import ROOT
from shared.signal import _json_safe
from labor.backtest.claims_causal import weekly_snapshot, FINANCE
from labor.models.claims_model import ClaimsModel, FEATURE_VERSION
from labor.models.model_registry import build_target_configs

POLICIES=['corrected_core','last_known','last_four_week_mean','rolling104','rolling260','blend_last25','nonnegative_core']


def paired_fit(core_config, full_config, training, target, panel):
    """Fit both specifications on exactly the same complete training weeks."""
    core,full=ClaimsModel(core_config),ClaimsModel(full_config)
    left,right=core.prepare_features(training),full.prepare_features(training)
    sample=left.index.intersection(right.index)
    sample=sample[sample>=pd.Timestamp(core_config.train_start)]
    result={'matched_core':np.nan,'matched_financial':np.nan,'matched_n':len(sample),
            'matched_sample_sha256':hashlib.sha256(str(list(sample)).encode()).hexdigest()}
    if len(sample)<52 or full.omitted_predictors or len(full.feature_cols)!=len(core.feature_cols)+len(FINANCE):
        return result
    for name,model,frame in [('matched_core',core,left),('matched_financial',full,right)]:
        fit=frame.loc[sample]
        model.model=sm.OLS(fit.icsa,sm.add_constant(fit[model.feature_cols],has_constant='add')).fit(cov_type='HAC',cov_kwds={'maxlags':8})
        model.feature_version=FEATURE_VERSION
        result[name]=model.forecast_one(panel,target)
    return result


def bands(panel, policies, window=52, minimum=26):
    """No future/same-day outcomes; one error per reference week and horizon."""
    records=[]
    for row in panel.itertuples():
        hist=panel[(panel.target_period<row.target_period)&(panel.release_date<row.forecast_date)
                   &(panel.forecast_date<row.forecast_date)&(panel.horizon_days==row.horizon_days)]
        if hist.target_period.duplicated().any():raise ValueError('Duplicate same-horizon outcome history')
        for policy in policies:
            history=hist[np.isfinite(hist[[policy,'actual_first']]).all(axis=1)].sort_values('release_date').tail(window)
            error=history.actual_first-history[policy]
            point=getattr(row,policy)
            lo,hi=(point+np.quantile(error,[.05,.95])) if len(error)>=minimum and np.isfinite(point) else (np.nan,np.nan)
            records.append(dict(target_period=row.target_period,forecast_date=row.forecast_date,release_date=row.release_date,
                                horizon_days=row.horizon_days,policy=policy,forecast=point,actual_first=row.actual_first,
                                lower=lo,upper=hi,n_history=len(history),latest_outcome=history.release_date.max()))
    return pd.DataFrame(records)


def score(panel,intervals):
    rows=[]
    windows={'all':panel.target_period.notna(),'excluding2020':panel.target_period.dt.year!=2020,
             'since2023':panel.target_period.dt.year>=2023,'since2025':panel.target_period.dt.year>=2025,
             'stress2020':panel.target_period.dt.year==2020}
    for cohort,policies in [('core',POLICIES),('financial_matched',['matched_core','matched_financial','last_known'])]:
        for window,mask in windows.items():
            for horizon in (28,14,7,1):
                attempted=panel[mask & (panel.horizon_days==horizon)]
                sample=attempted[np.isfinite(attempted[policies+['actual_first']]).all(axis=1)]
                for policy in policies:
                    error=sample[policy]-sample.actual_first
                    rows.append(dict(cohort=cohort,window=window,horizon=horizon,policy=policy,attempted=len(attempted),n=len(sample),
                                     mae=abs(error).mean(),rmse=np.sqrt((error**2).mean()),bias=error.mean(),negative=int((sample[policy]<0).sum())))
    scores=[]
    for window,mask in windows.items():
        for horizon in (28,14,7,1):
            subset=panel[mask & (panel.horizon_days==horizon)]
            part=intervals[(intervals.target_period.isin(subset.target_period))&(intervals.horizon_days==horizon)].copy()
            finite=np.isfinite(part[['lower','upper','actual_first']]).all(axis=1)&(part.lower<=part.upper)
            part['common']=finite.groupby(part.target_period).transform('all')
            common=part[part.common]
            for policy,group in common.groupby('policy'):
                width=group.upper-group.lower
                interval_score=width+20*(group.lower-group.actual_first).clip(lower=0)+20*(group.actual_first-group.upper).clip(lower=0)
                scores.append(dict(window=window,horizon=horizon,policy=policy,n=len(group),coverage=group.actual_first.between(group.lower,group.upper).mean(),
                                   width=width.mean(),interval_score=interval_score.mean()))
    return pd.DataFrame(rows),pd.DataFrame(scores)


def run(output=ROOT/'results/backtest/claims_selection'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/backtest/claims_causal';manifest_path=source/'report.json';prediction_path=source/'predictions.csv'
    manifest=json.loads(manifest_path.read_text())
    paths={sid:Path(p) for sid,p in manifest['input_files'].items()}
    for sid,path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['input_sha256'][sid]:
            raise ValueError('Original claims vintage input changed: '+sid)
    model_path=ROOT/'src/labor/models/claims_model.py'
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=manifest['corrected_source_sha256']:
        raise ValueError('Corrected claims model changed; original comparison must be rebuilt')
    sources=[manifest_path,prediction_path,model_path,Path(__file__),ROOT/'src/labor/config/targets.yaml',
             ROOT/'src/labor/models/model_registry.py',ROOT/'src/labor/backtest/claims_causal.py',ROOT/'src/fed/data.py',*paths.values()]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    original=pd.read_csv(prediction_path)
    keys=['target_period','forecast_date','release_date','horizon_days','actual_first']
    if original.duplicated(['target_period','horizon_days','model']).any():raise ValueError('Duplicate archived forecast keys')
    grid=original[original.model=='corrected_core'][keys+['ci_lower','ci_upper','forecast','steps']].rename(columns={'forecast':'corrected_core'})
    for name in ['last_known','last_four_week_mean']:
        grid=grid.merge(original[original.model==name][keys+['forecast']].rename(columns={'forecast':name}),on=keys,validate='one_to_one')
    for c in ['target_period','forecast_date','release_date']:grid[c]=pd.to_datetime(grid[c])
    if (grid.forecast_date>=grid.release_date).any():raise ValueError('Screen requires prerelease forecasts')
    frames={sid:read_cache(path,sid) for sid,path in paths.items()}
    core=copy.deepcopy(build_target_configs()['icsa']);core.predictors=[p for p in core.predictors if p.get('source')!='daily']
    core.model_scale,core.estimator='level','ols'  # item 22 evaluated the level/OLS core
    full=copy.deepcopy(core);full.predictors += [{'name':name,'source':'daily','lag':1,'transform':'weekly_avg'} for name in FINANCE]
    rows=[];cache={}
    for i,row in enumerate(grid.sort_values('forecast_date').itertuples()):
        if row.forecast_date not in cache:cache[row.forecast_date]=weekly_snapshot(frames,row.forecast_date)
        panel=cache[row.forecast_date];known=panel.icsa.dropna();last=known.index.max()
        training=panel.loc['2010-01-01':last]
        result=row._asdict();result.pop('Index',None)
        for weeks in (104,260):
            config=copy.deepcopy(core);config.train_start=str((last-pd.Timedelta(weeks=weeks-1)).date())
            model=ClaimsModel(config);ok=model.fit(training,str(last.date()))
            result[f'rolling{weeks}']=model.forecast_one(panel,row.target_period) if ok else np.nan
            result[f'rolling{weeks}_fallback']=model._using_fallback
        result.update(paired_fit(core,full,training,row.target_period,panel))
        result['blend_last25']=.75*row.corrected_core+.25*row.last_known
        result['nonnegative_core']=max(0.,row.corrected_core) if np.isfinite(row.corrected_core) else np.nan
        rows.append(result)
        if i%200==0:print(f'Claims selection {i}/{len(grid)}',flush=True)
    panel=pd.DataFrame(rows);intervals=bands(panel,POLICIES)
    raw=panel[['target_period','forecast_date','release_date','horizon_days','actual_first','ci_lower','ci_upper']].rename(columns={'ci_lower':'lower','ci_upper':'upper'})
    raw['policy']='saved_core_raw90';intervals=pd.concat([intervals,raw],ignore_index=True)
    summary,interval_summary=score(panel,intervals)
    for name,frame in [('predictions',panel),('intervals',intervals)]:frame.to_csv(output/f'{name}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary.to_csv(output/'summary.csv',index=False);interval_summary.to_csv(output/'interval_summary.csv',index=False)
    if hashes!={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}:raise ValueError('Claims screen inputs changed')
    report={'hashes':hashes,'rows':len(panel),'targets':panel.target_period.nunique(),
            'availability':{p:int(np.isfinite(panel[p]).sum()) for p in POLICIES+['matched_core','matched_financial']},
            'metrics':summary.to_dict('records'),'interval_metrics':interval_summary.to_dict('records'),
            'limitations':['Research only; unchanged production model and source wiring.',
                'Original frozen vintage grid and first-release labels; older archive completeness/withdrawal limitations remain under item23.',
                'Refit at every cutoff, not historical production cadence. Multiple horizons of a target are dependent.',
                'Rolling windows are calendar weeks with prior-week features; fallback status retained.',
                'Financial and core controls share exact complete-case training weeks, >=52; financial archive coverage remains short.',
                'Zero floor applies only to final forecast, not recursive intermediate values; not a probabilistic censoring policy.',
                'Residual bands use52 earlier released same-horizon errors, min26, empirical90%; no finite-sample coverage guarantee.',
                'Reused development data; no independent holdout or deployment evidence.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    print(summary[(summary.window=='since2023')&(summary.horizon.isin([1,28]))].to_string(index=False))
    return report


if __name__=='__main__':run()
