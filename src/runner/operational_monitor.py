"""Operational receipts and observed forecast-bias checks; no model fitting."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.vintage import read_cache
from shared.paths import DATA_PROC, REPORTS_DIR, ROOT
from shared.forecast_archive import ARCHIVE_ROOT, BLOB_ROOT, iter_records, snapshot_files, _put_immutable
from shared.signal import _json_safe


def bias_checks(records, outcomes, as_of, window=12, min_periods=8):
    """One latest genuine prerelease forecast per target; never score replays.

    Alerts are operational heuristics, not significance tests: >=75% same-sign
    errors and absolute bias above both a practical floor and half the MAE.
    """
    mapping = {'gdp':'gdp','labor_payrolls':'nfp','labor_unemployment':'unemployment','labor_claims':'icsa'}
    cutoff = pd.Timestamp(as_of).date()
    out = outcomes.copy()
    if out.empty:
        return [{'target':t,'status':'awaiting_outcomes','n':0} for t in mapping.values()]
    from shared.scorecards import period_start
    out['target_period'] = [period_start(p,t) for p,t in zip(out.target_period,out.target)]
    if out.duplicated(['target','target_period']).any():
        raise ValueError('Duplicate bias-monitor outcomes')
    latest = {}
    for r in records:
        if r.get('provenance') != 'observed_run' or r.get('system') not in mapping:
            continue
        try:
            emitted = pd.Timestamp(r['emitted_at'])
            if emitted.tzinfo is None: continue
            day = emitted.tz_convert('America/New_York').date()
            if day != pd.Timestamp(r['run_date']).date() or day >= cutoff: continue
            t = mapping[r['system']]; p = r['target_period']
            if t == 'icsa' and '-W' in p:
                from datetime import date
                year,week=p.split('-W');p=date.fromisocalendar(int(year),int(week),6)
            p = period_start(p,t)
            rows = out[(out.target==t)&(out.target_period==p)]
            if len(rows)!=1: continue
            actual=rows.iloc[0]; released=pd.Timestamp(actual.release_date).date()
            if not day < released < cutoff: continue
            key=(t,p); order=(emitted,r['record_id'])
            if key not in latest or order>latest[key][0]:
                latest[key]=(order,r['signal'].get('point_estimate'),actual)
        except (KeyError,TypeError,ValueError):
            continue
    checks=[]; floors={'gdp':.5,'nfp':50.,'unemployment':.15,'icsa':20000.}
    for target in mapping.values():
        errors=[]
        for (t,p),(_,forecast,actual) in sorted(latest.items()):
            if t!=target or forecast is None:continue
            if np.isfinite([forecast,actual.actual_first]).all():
                errors.append((p,float(forecast)-float(actual.actual_first)))
        errors=errors[-window:]; values=np.array([v for _,v in errors])
        row={'target':target,'n':len(errors),'window':window,'minimum_periods':min_periods,
             'status':'awaiting_observed_history','error_convention':'forecast_minus_first_release_actual'}
        if len(values):row.update(bias=float(values.mean()),mae=float(abs(values).mean()),last_target=str(errors[-1][0].date()))
        if len(values)>=min_periods:
            sign_share=float(max((values>0).mean(),(values<0).mean()))
            alert=abs(values.mean())>max(floors[target],.5*abs(values).mean()) and sign_share>=.75
            row.update(status='bias_alert' if alert else 'ok',same_sign_fraction=sign_share,practical_floor=floors[target])
        checks.append(row)
    return checks


def cached_outcomes(data_dir, as_of):
    from labor.data.release_outcomes import release_table, SERIES
    parts=[]
    for target,(sid,_) in SERIES.items():
        path=Path(data_dir)/'fed_vintages'/f'{sid}.parquet'
        if path.exists():
            vintages=read_cache(path,sid)
            labels=release_table(vintages,target,str(pd.Timestamp(as_of).date()))
            labels['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            labels['source_receipt_status']=vintages.attrs['vintage_receipt']['status']
            parts.append(labels)
    path=Path(data_dir)/'gdp_quarterly_advance.csv'
    if path.exists():
        d=pd.read_csv(path)
        if {'date','advance_release_date','gdp_growth_advance'}<=set(d):
            parts.append(pd.DataFrame({'target':'gdp','target_period':d.date,'release_date':d.advance_release_date,'actual_first':d.gdp_growth_advance,
                                       'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                       'source_receipt_status':'advance_cache_not_independently_verified'}))
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()


def monitor_run(results, errors, as_of, data_dir=DATA_PROC, report_dir=REPORTS_DIR,
                archive_root=ARCHIVE_ROOT, blob_root=BLOB_ROOT, source_checks=None):
    from runner.source_health import source_health_checks
    checks=source_checks if source_checks is not None else source_health_checks(data_dir,as_of)
    notices={name:[] for name in results}
    for system in results:
        bad=[c for c in checks if c['system']==system and c.get('active_predictor', True) and c['status'] in {'missing','overdue','stale','invalid','unreadable'}]
        if bad:
            names=', '.join(c['series'] for c in bad[:5])
            notices[system].append(f'{system}: {len(bad)} source checks need attention ({names}); see operational report')
    model_checks=[]
    gdp=results.get('gdp',{}).get('result')
    if gdp is not None:
        forecasts=getattr(gdp,'component_forecasts',{})
        import yaml
        expected=yaml.safe_load((ROOT/'src/gdp/config/gdp_components.yaml').read_text())['components']
        for name in expected:
            value=forecasts.get(name)
            if value is None or not np.isfinite(value):model_checks.append({'system':'gdp','component':name,'status':'missing_forecast'})
        for name,used in getattr(gdp,'release_fallbacks',{}).items():
            if used:model_checks.append({'system':'gdp','component':name,'status':'release_fallback'})
        for name,d in getattr(gdp,'hf_diagnostics',{}).items():
            if d.get('clipped'):model_checks.append({'system':'gdp','component':name,'status':'hf_cap','raw':d.get('raw'),'applied':d.get('applied')})
        for name in ['bridge_headline','factor_headline','kalman_headline']:
            value=getattr(gdp,name,None)
            if value is None or not np.isfinite(value):model_checks.append({'system':'gdp','component':name,'status':'missing_model'})
    for row in model_checks:
        # Routine early-quarter release fallbacks stay in the operational receipt only.
        if row['status'] in {'missing_model','missing_forecast'}:
            notices['gdp'].append(f"gdp: {row['component']} {row['status'].replace('_',' ')}")
    labor=results.get('labor',{}).get('model_result')
    if labor is not None:
        for name in ['ols','ridge']:
            components=getattr(labor,'nfp_ensemble',{})
            if components and components.get(name) is None:
                model_checks.append({'system':'labor','component':name,'status':'missing_model'})
                notices['labor'].append(f'labor: payroll {name} forecast unavailable; using available model')
    archive_status={'status':'ok'}
    calibration_status={'status':'unavailable'}
    try:
        records=list(iter_records(archive_root))
        outcomes=cached_outcomes(data_dir,as_of)
        bias=bias_checks(records,outcomes,as_of)
        from shared.calibration_history import ingest_errors
        # Conservative date-only cutoff; never backdate the actual ingestion time.
        calibration_status=ingest_errors(records,outcomes,
            as_of=pd.Timestamp(as_of).tz_localize('America/New_York'),
            path=Path(data_dir)/'observed_calibration_errors.json')
        latest={}
        for record in sorted(records,key=lambda r:r['emitted_at']):
            emitted = pd.Timestamp(record['emitted_at'])
            if record.get('provenance') != 'observed_run' or emitted.tzinfo is None:
                continue
            if emitted.tz_convert('America/New_York').date() > pd.Timestamp(as_of).date():
                continue
            latest[record['system']]=record
        blob_issues=[]
        for record in latest.values():
            for label,snapshot in record.get('snapshots',{}).items():
                if snapshot.get('status')!='captured':continue
                digest=snapshot.get('sha256','')
                if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
                    blob_issues.append({'system':record['system'],'snapshot':label,'status':'invalid_hash'});continue
                path=Path(blob_root)/digest[:2]/digest
                if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                    blob_issues.append({'system':record['system'],'snapshot':label,'status':'missing_or_corrupt_blob'})
        if blob_issues:
            archive_status={'status':'incomplete_snapshots','issues':blob_issues}
            for system in notices:notices[system].append('monitor: latest forecast snapshots are incomplete; exact replay may be unavailable')
    except Exception:
        records=[];bias=[];archive_status={'status':'invalid','reason':'Archive or outcome validation failed'}
        for system in notices:notices[system].append('monitor: observed forecast history could not be validated')
    for row in bias:
        if row['status']=='bias_alert':
            system='gdp' if row['target']=='gdp' else 'labor'
            if system in notices:notices[system].append(f"{system}: observed {row['target']} bias {row['bias']:+.2f} across {row['n']} releases")
    paths={name:Path(data_dir)/name for name in ['gdp_models.pkl','labor_models.pkl','inflation_models.pkl',
           'gdp_monthly.csv','labor_monthly.csv','inflation_monthly.csv','gdp_quarterly.csv',
           'gdp_daily_hf.parquet','labor_daily_hf.parquet','inflation_daily_hf.parquet','weekly_hf.parquet']}
    for system in ['labor','inflation']:
        paths[f'{system}_refit_receipt']=Path(data_dir)/'refit_receipts'/f'{system}.json'
    paths['observed_calibration_errors']=Path(data_dir)/'observed_calibration_errors.json'
    for system in ['labor','gdp','inflation']:
        paths[f'{system}_refit_version']=Path(data_dir)/'refit_versions'/f'{system}.json'
    snapshots=snapshot_files(paths,blob_root=blob_root)
    payload=_json_safe({'schema':'operational-monitor/1','run_date':str(pd.Timestamp(as_of).date()),
              'calibration_status':calibration_status,'source_checks':checks,'model_checks':model_checks,'bias_checks':bias,'archive_status':archive_status,
              'system_errors':{k:(str(v).splitlines() or ['Unknown error'])[-1] for k,v in errors.items()},'notices':notices,
              'snapshots':snapshots,'retention':'Receipts persisted in git; exact blobs in cache and 90-day workflow artifacts; optional durable storage is verified separately after delivery in forecast_archive_sync_status.json; this receipt does not confirm remote retention'})
    data=json.dumps(payload,sort_keys=True,indent=2,allow_nan=False).encode();digest=hashlib.sha256(data).hexdigest()
    _put_immutable(Path(archive_root)/'operations'/payload['run_date']/f'{digest}.json',data)
    report=Path(report_dir)/f"{payload['run_date']}_operations.json";report.parent.mkdir(parents=True,exist_ok=True)
    report.write_bytes(data)
    for system,items in notices.items():
        results[system].setdefault('warnings',[]).extend(x for x in items if x not in results[system].get('warnings',[]))
    return payload
