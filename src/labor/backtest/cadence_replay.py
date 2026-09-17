"""Offline cadence experiment: release-vintage data, simulated successful caches.

Weekday gate + calendar 15th invoke the monthly runner; finite completed target
fingerprints/month changes trigger fits. Thursday always refreshes claims and
calibration. All observations/releases strictly precede event dates. This is a
conservative date-only schedule, not an intraday historical production archive.
"""
from __future__ import annotations
import argparse
import contextlib
import io
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.vintage import read_cache
from fed.data import asof_series
from labor.backtest.release_vintage_replay import monthly_snapshot, snapshot_manifest
from labor.data.fred_fetcher import _collect_fred_series, _load_config, apply_target_transforms
from labor.data.release_outcomes import release_table, SERIES
from labor.models.model_registry import build_target_configs
from labor.models.bridge_model import BridgeModel
from labor.models.ensemble_model import EnsembleNFPModel
from labor.models.claims_model import ClaimsModel
from labor.training import fit_available
from runner.refit_policy import target_fingerprint
from shared.paths import ROOT
from shared.signal import _json_safe


def weekly_snapshot(frames, cutoff):
    return pd.DataFrame({key:asof_series(frames[sid],cutoff) for key,sid in [('icsa','ICSA'),('ccsa','CCSA')]}).sort_index().asfreq('W-SAT')


def inference_monthly(monthly, weekly, cutoff):
    """Mirror current-month claims proxies in DailyNowcastEngine, without target filling."""
    frame=monthly.copy();month=cutoff.replace(day=1);audit={}
    for col in ('icsa','ccsa'):
        known=weekly[col].dropna().loc[:cutoff]
        current=known.loc[month:cutoff]
        source=current if len(current) else known.tail(1)
        if source.empty or (cutoff-source.index.max()).days>21:continue
        name=f'{col}_monthly_avg';frame.loc[month,name]=float(source.mean())
        audit[name]={'method':'partial_month_mean' if len(current) else 'last_week_proxy','last_week_ending':str(source.index.max().date())}
    return frame.sort_index(),audit


def gate_events(frames, start, end, config=None):
    """Pure schedule receipts using the production target fingerprint function."""
    config=config or _load_config();last=None;events=[]
    for day in pd.date_range(start,end):
        if day.dayofweek>=5 and day.day!=15:continue
        targets=pd.DataFrame({name:asof_series(frames[sid],day).resample('MS').last() for name,sid in [('nfp','PAYEMS'),('unemployment','UNRATE')]})
        targets=apply_target_transforms(targets)
        fingerprint=target_fingerprint('labor',targets,config,day)
        current=(str(day.to_period('M')),fingerprint)
        due=last!=current
        reason='cold_start' if last is None else 'month_or_target_fingerprint_changed' if due else 'unchanged'
        events.append({'date':day,'monthly_refit':due,'claims_refit':due or day.dayofweek==3,'calibration_refresh':due or day.dayofweek==3,'reason':reason,'target_fingerprint':fingerprint})
        if due:last=current
    return events


def replay(frames, outcomes, start='2019-01-01', horizons=(28,14,7,1), n_boot=2000):
    configs=build_target_configs();selected=outcomes[pd.to_datetime(outcomes.target_period)>=pd.Timestamp(start)]
    tasks={}
    for obs in selected.itertuples():
        for horizon in horizons:
            day=pd.Timestamp(obs.release_date)-pd.Timedelta(days=horizon)
            tasks.setdefault(day,[]).append((obs,horizon))
    if not tasks:return pd.DataFrame(),pd.DataFrame()
    first=min(tasks)-pd.DateOffset(months=2);events=gate_events(frames,first,max(tasks))
    eventmap={r['date']:r for r in events};models={};fitdates={};rows=[];receipts=[];caldate=None
    snapshots={}
    def snapshot(kind,day):
        key=(kind,day)
        if key not in snapshots:
            snapshots[key]=weekly_snapshot(frames,day) if kind=='weekly' else monthly_snapshot(frames,day)
        return snapshots[key]
    def fit(target,day):
        panel=snapshot('weekly' if target=='icsa' else 'monthly',day)
        model=ClaimsModel(configs[target]) if target=='icsa' else EnsembleNFPModel(configs[target]) if target=='nfp' else BridgeModel(configs[target])
        with contextlib.redirect_stdout(io.StringIO()):success=fit_available(model,panel,as_of=day)
        return model,success
    def update(target,day,reason):
        model,success=fit(target,day)
        receipts.append({'target':target,'fit_date':str(day.date()),'reason':reason,'success':success})
        if success:models[target]=model;fitdates[target]=day
    for day in sorted(set(tasks)|set(eventmap)):
        snapshots.clear()
        direct_models={}
        event=eventmap.get(day)
        if event:
            if event['monthly_refit']:
                for target in ('nfp','unemployment'):update(target,day,event['reason'])
            if event['claims_refit']:update('icsa',day,'monthly_or_thursday')
            if event['calibration_refresh']:caldate=day
        if day not in tasks:continue
        weekly=snapshot('weekly',day)
        monthly,proxy=inference_monthly(snapshot('monthly',day),weekly,day)
        for obs,horizon in tasks[day]:
            target=obs.target;period=pd.Timestamp(obs.target_period)
            # Production self-heals only missing/incompatible claims bundles.
            if target=='icsa' and target not in models:update(target,day,'daily_self_heal')
            if target not in direct_models:direct_models[target]=fit(target,day)
            direct,success=direct_models[target]
            for policy,model,fitted in [('cadence',models.get(target),target in models),('every_cutoff',direct,success)]:
                forecast=np.nan;audit={};fallback=False
                if fitted:
                    panel=weekly if target=='icsa' else monthly
                    forecast=model.forecast_one(panel,period)
                    children=[model.ols_model,model.ridge_model] if target=='nfp' else [model]
                    fallback=any(child._using_fallback for child in children)
                    audit=[getattr(child,'last_feature_audit',{}) for child in children]
                row={'system':'labor','target':target,'target_period':str(period.date()),'release_date':obs.release_date,'forecast_date':str(day.date()),'days_to_release':horizon,'model':policy,'forecast':forecast,'actual_first':obs.actual_first,'fit_date':str((fitdates[target] if policy=='cadence' else day).date()) if fitted else None,'calibration_refresh_date':str(caldate.date()) if caldate is not None else None,'status':'fit_failed' if not fitted else 'missing_features' if not np.isfinite(forecast) else 'fallback' if fallback else 'ok','fallback':fallback,'production_target_match':period==ClaimsModel.next_target_week(weekly,day) if target=='icsa' else period.to_period('M')==day.to_period('M'),'production_eligible':period==ClaimsModel.next_target_week(weekly,day) if target=='icsa' else period.to_period('M')==day.to_period('M'),'feature_audit':json.dumps(_json_safe(audit)),'claims_proxy_audit':json.dumps(proxy),'interval_policy':'raw_in_sample_residual_bootstrap','provenance':'release_vintage_simulated_cadence'}
                samples=model.bootstrap_samples(forecast,n_boot=n_boot,rng=np.random.default_rng(42)) if fitted and np.isfinite(forecast) else np.array([np.nan])
                for level in (80,90):
                    lo,hi=np.quantile(samples,[(1-level/100)/2,1-(1-level/100)/2])
                    row[f'ci{level}_lower'],row[f'ci{level}_upper']=float(lo),float(hi)
                rows.append(row)
        if day.day<=7:print(f'Cadence {day.date()}: {len(rows)} rows',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(receipts)


def summarize(frame):
    rows=[];keys=['target','target_period','forecast_date']
    common=frame.pivot(index=keys,columns='model',values='forecast').replace([np.inf,-np.inf],np.nan).dropna().index
    panel=frame.set_index(keys).loc[common].reset_index()
    for label,subset in [('all',panel),('since2023',panel[panel.target_period>='2023']),('since2025',panel[panel.target_period>='2025']),('production_eligible',panel[panel.production_eligible])]:
        for (target,model,horizon),g in subset.groupby(['target','model','days_to_release']):
            error=g.forecast-g.actual_first
            row={'sample':label,'target':target,'model':model,'horizon':horizon,'n':len(g),'mae':abs(error).mean(),'rmse':np.sqrt((error**2).mean()),'bias':error.mean()}
            for level in (80,90):
                lo,hi=g[f'ci{level}_lower'],g[f'ci{level}_upper'];width=hi-lo;alpha=1-level/100
                row.update({f'coverage{level}':((lo<=g.actual_first)&(hi>=g.actual_first)).mean(),f'width{level}':width.mean(),f'interval_score{level}':(width+2/alpha*(lo-g.actual_first).clip(lower=0)+2/alpha*(g.actual_first-hi).clip(lower=0)).mean()})
            rows.append(row)
    return pd.DataFrame(rows)


def run(output,start='2019-01-01',as_of='2026-09-12'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    ids=set(_collect_fred_series(_load_config()).values())|{'CCSA'}
    paths={sid:ROOT/'data/processed/fed_vintages'/f'{sid}.parquet' for sid in ids}
    frames={sid:read_cache(path,sid) for sid,path in paths.items()}
    outcomes=pd.concat([release_table(frames[sid],target,as_of,start=start) for target,(sid,_) in SERIES.items()],ignore_index=True)
    forecasts,receipts=replay(frames,outcomes,start)
    forecasts.to_csv(output/'predictions.csv',index=False);receipts.to_csv(output/'fit_receipts.csv',index=False);outcomes.to_csv(output/'outcomes.csv',index=False)
    summarize(forecasts).to_csv(output/'summary.csv',index=False)
    manifest={'inputs':snapshot_manifest(output,paths),'start':start,'as_of':as_of,'policy':'weekday_target_fingerprint_or_month_change_plus_15th; claims_also_Thursday','limitations':['Date-only availability excludes same-day releases even scheduled post-release runs.','Assumes successful cached bundle persistence; cold-start initialized two months before first forecast.','No historical code-change, manual-run, cache-eviction or intraday workflow-order reconstruction.','Raw bootstrap only; legacy calibration stores are not release-causal.','Monthly predictors may include latest-value carry allowed by the current model; audit retained.','Existing vintage caches dropped explicit missing values during collection; withdrawals cannot be reconstructed.'],'status_counts':forecasts.groupby(['target','model','status']).size().reset_index(name='n').to_dict('records')}
    dependency_paths=[Path(__file__),ROOT/'src/runner/refit_policy.py',ROOT/'src/labor/nowcast/daily_engine.py',ROOT/'.github/workflows/daily.yml',ROOT/'.github/workflows/refit.yml',ROOT/'.github/workflows/weekly-labor.yml']
    manifest['cadence_dependencies']={}
    for path in dependency_paths:
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        destination=output/'inputs/source'/f'{path.stem}_{digest}{path.suffix}'
        destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(path.read_bytes())
        manifest['cadence_dependencies'][str(path.relative_to(ROOT))]={'sha256':digest,'snapshot_path':str(destination.relative_to(output))}
    (output/'manifest.json').write_text(json.dumps(_json_safe(manifest),indent=2))
    return forecasts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'results/backtest/cadence/labor');parser.add_argument('--start',default='2019-01-01');parser.add_argument('--as-of',default='2026-09-12');args=parser.parse_args();run(args.output,args.start,args.as_of)
