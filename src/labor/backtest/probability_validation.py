"""Research uncertainty comparison on cached cadence payroll/unemployment forecasts.

Release-causal empirical distributions use one prior outcome/error per target
and exact release horizon. No production state, fitted model, or OOS store is
changed. Saved raw-bootstrap intervals are retained, never reverse-engineered
into probabilities.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labor.backtest.horizon_calibration import evaluate_panel,interval_score,_prepare,select_history
from labor.data.fred_fetcher import _load_config
from shared.paths import ROOT
from shared.signal import _json_safe


def common_summary(frame,kind,expected_policies=None):
    """Availability and paired scores on identical target/horizon/event keys."""
    if frame.empty:return pd.DataFrame()
    detail='level' if kind=='interval' else 'threshold'
    metrics=['covered','width','interval_score'] if kind=='interval' else ['brier']
    policies=set(expected_policies or zip(frame.method.astype(str),frame.window.astype(str)))
    frame=frame.copy();frame['window']=frame.window.astype(str)
    identity=['target','horizon',detail,'target_period','forecast_date','method','window']
    if frame.duplicated(identity).any():raise ValueError('Duplicate uncertainty policy rows')
    rows=[]
    for sample,mask in [('since2023',frame.target_period>='2023'),('since2025',frame.target_period>='2025'),
        ('since2023_production_comparable',(frame.target_period>='2023')&frame.production_comparable),
        ('since2025_production_comparable',(frame.target_period>='2025')&frame.production_comparable)]:
        part=frame[mask].copy()
        if part.empty:continue
        keys=['target','horizon',detail,'target_period','forecast_date']
        valid=np.isfinite(part[metrics]).all(axis=1)
        grouping=[part[c] for c in keys]
        complete=part.groupby(keys,dropna=False).apply(lambda g: set(zip(g.method,g.window))==policies,include_groups=False)
        membership=pd.MultiIndex.from_frame(part[keys]).map(complete.to_dict())
        part['_common']=valid.groupby(grouping,dropna=False).transform('all') & np.asarray(membership,dtype=bool)
        for key,g in part.groupby(['target','horizon',detail,'method','window']):
            common=g[g._common];available=g[np.isfinite(g[metrics]).all(axis=1)]
            row=dict(zip(['target','horizon',detail,'method','window'],key))
            row.update(sample=sample,n_expected=len(g),n_available=len(available),n_common=len(common),unique_periods=common.target_period.nunique())
            row.update({metric:float(common[metric].mean()) for metric in metrics})
            if kind=='probability':
                row.update(events=int(common.outcome.sum()),event_rate=float(common.outcome.mean()),mean_probability=float(common.probability.mean()))
            rows.append(row)
    return pd.DataFrame(rows)


def absolute_rank_intervals(panel,window=24,min_history=12):
    """Symmetric interval using ceil((n+1)*level)-th prior absolute residual.

    Rank beyond available history is unsupported rather than clipped. Dependence
    and regime changes prevent interpreting the rank rule as a coverage promise.
    """
    frame=_prepare(panel);rows=[]
    for row in frame[frame.forecast_date<frame.release_date].itertuples():
        known=select_history(frame,row.target,row.target_period,row.forecast_date,'exact_horizon',row.horizon,window)
        errors=np.sort(np.abs(known.actual_first-known.forecast).to_numpy())
        for level in (.8,.9):
            rank=int(np.ceil((len(errors)+1)*level))
            status='insufficient_history' if len(errors)<min_history else 'rank_unavailable' if rank>len(errors) else 'forecast_missing' if not np.isfinite(row.forecast) else 'ok'
            radius=errors[rank-1] if status=='ok' else np.nan
            lo,hi=row.forecast-radius,row.forecast+radius
            rows.append({'target':row.target,'target_period':str(row.target_period.date()),'forecast_date':str(row.forecast_date.date()),
                         'horizon':str(row.horizon),'method':'absolute_rank24','window':str(window),'level':level,
                         'lower':lo,'upper':hi,'covered':float(lo<=row.actual_first<=hi) if status=='ok' else np.nan,
                         'width':hi-lo,'interval_score':interval_score(row.actual_first,lo,hi,level) if status=='ok' else np.nan,
                         'n_history':len(errors),'rank':rank,'history_last_release':str(known.release_date.max().date()) if len(known) else None,'status':status})
    return pd.DataFrame(rows)


def evaluate_cadence(panel,thresholds,windows=(None,12,24,36),min_history=12):
    if 'model' in panel:panel=panel[panel.model=='cadence'].copy()
    panel=panel[panel.target.isin(['nfp','unemployment'])].copy()
    if panel.empty:raise ValueError('Cadence payroll/unemployment forecast panel is empty')
    date=pd.to_datetime(panel.forecast_date);period=pd.to_datetime(panel.target_period)
    if 'status' in panel:panel.loc[panel.status!='ok','forecast']=np.nan
    panel['production_comparable']=(date.dt.dayofweek<5)&(date.dt.to_period('M')==period.dt.to_period('M'))
    intervals,probabilities,_=evaluate_panel(panel,thresholds,windows=windows,min_history=min_history)
    intervals=intervals[intervals.method.isin(['exact_horizon','prior_outcomes'])].copy()
    if not probabilities.empty:
        probabilities=probabilities[probabilities.method.isin(['exact_horizon','prior_outcomes'])].copy()
    keys=['target','target_period','forecast_date']
    metadata=panel[keys+['production_comparable']].copy()
    for col in ['target_period','forecast_date']:metadata[col]=pd.to_datetime(metadata[col]).dt.strftime('%Y-%m-%d')
    intervals=pd.concat([intervals,absolute_rank_intervals(panel,min_history=min_history)],ignore_index=True)
    intervals=intervals.merge(metadata,on=keys,validate='many_to_one')
    if not probabilities.empty:probabilities=probabilities.merge(metadata,on=keys,validate='many_to_one')
    raw=[]
    for r in panel.itertuples():
        if pd.Timestamp(r.forecast_date)>=pd.Timestamp(r.release_date):continue
        for level in (80,90):
            lo,hi=getattr(r,f'ci{level}_lower',np.nan),getattr(r,f'ci{level}_upper',np.nan)
            if getattr(r,'status','ok')!='ok':lo,hi=np.nan,np.nan
            finite=np.isfinite([lo,hi,r.actual_first]).all()
            if finite and lo>hi:raise ValueError('Inverted saved bootstrap interval')
            raw.append({'target':r.target,'target_period':str(pd.Timestamp(r.target_period).date()),'forecast_date':str(pd.Timestamp(r.forecast_date).date()),'horizon':str(r.days_to_release),
                        'method':'saved_raw_bootstrap','window':'saved','level':level/100,'lower':lo,'upper':hi,
                        'covered':float(lo<=r.actual_first<=hi) if finite else np.nan,'width':hi-lo,
                        'interval_score':interval_score(r.actual_first,lo,hi,level/100) if finite else np.nan,
                        'production_comparable':r.production_comparable,'status':'saved_unchanged' if finite else 'unavailable'})
    intervals=pd.concat([intervals,pd.DataFrame(raw)],ignore_index=True)
    expected={(method,'expanding' if window is None else str(window)) for method in ('exact_horizon','prior_outcomes') for window in windows}
    return intervals,probabilities,common_summary(intervals,'interval',expected|{('saved_raw_bootstrap','saved'),('absolute_rank24','24')}),common_summary(probabilities,'probability',expected)


def run(output=ROOT/'results/backtest/labor_probability_validation',path=ROOT/'results/backtest/cadence/labor/predictions.csv'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);path=Path(path)
    manifest_path=path.with_name('manifest.json')
    dependencies=[path,Path(__file__),ROOT/'src/labor/backtest/horizon_calibration.py',ROOT/'src/labor/config/targets.yaml']
    if manifest_path.exists():dependencies.append(manifest_path)
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies}
    config=_load_config();thresholds={k:v['thresholds'] for k,v in config['targets'].items() if k in ('nfp','unemployment')}
    intervals,probabilities,interval_summary,probability_summary=evaluate_cadence(pd.read_csv(path),thresholds)
    for name,frame in [('intervals',intervals),('probabilities',probabilities),('interval_summary',interval_summary),('probability_summary',probability_summary)]:
        if name in ('intervals','probabilities'):
            frame.to_csv(output/f'{name}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
            (output/f'{name}.csv').unlink(missing_ok=True)
        else:frame.to_csv(output/f'{name}.csv',index=False)
    if hashes!={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies}:
        raise RuntimeError('Evaluation dependencies changed during the run')
    cadence_changes=[]
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        archived=dict(manifest.get('inputs',{}).get('source_code',{}),**manifest.get('cadence_dependencies',{}))
        configuration=manifest.get('inputs',{}).get('configuration')
        if configuration:archived[configuration['source_path']]=configuration
        for relative,receipt in archived.items():
            current=ROOT/relative
            actual=hashlib.sha256(current.read_bytes()).hexdigest() if current.exists() else None
            if actual!=receipt.get('sha256'):cadence_changes.append({'path':relative,'archived_sha256':receipt.get('sha256'),'current_sha256':actual})
    report={'input_sha256':hashes,'dependencies_unchanged_during_evaluation':True,'cadence_dependency_changes':cadence_changes,
            'policy':{'history':'same target and exact horizon, one unique economic period, release strictly before current forecast; own/future target excluded',
                      'windows':[12,24,36,'expanding'],'minimum_history':12,'quantiles':'linear empirical80/90; no finite-sample guarantee',
                      'absolute_rank24':'interval-only symmetric abs-error order statistic ceil((n+1)*level); unavailable if rank exceeds n; no coverage promise under dependence',
                      'probabilities':'empirical residual distribution vs prior observed event frequency','scoring':'common finite denominators across all compared methods/windows'},
            'thresholds':thresholds,'interval_summary':interval_summary.to_dict('records'),'probability_summary':probability_summary.to_dict('records'),
            'limitations':['Research only; no production promotion, historical model refits, or calibration-store changes.',
                'Histories come from simulated cadence release-horizon forecasts, not observed live receipts.',
                'Calibration is refreshed at each forecast date in this experiment, not only operational refresh dates.',
                'Production-comparable cohort filters forecast target calendar month and weekdays; conservative date-only release cutoffs differ from intraday live inputs.',
                'Error banks retain counterfactual exact-horizon rows; cohort filtering is for scored rows, not a reconstruction of actual live receipt history.',
                'Outcomes/errors begin2019; missing October2025 unemployment and unavailable model forecasts remain unsupported.',
                'Repeated forecast dates within economic periods are dependent; horizon scores and distinct-period counts are reported.',
                'No saved raw-bootstrap probability draws exist, so no raw probability comparator is fabricated.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'results/backtest/labor_probability_validation');args=parser.parse_args();run(args.output)
