"""Build GDP/labor scorecards from explicit dated forecasts and release outcomes.

Inputs and forecasts with different provenance remain separate. This command
scores existing artifacts; it does not regenerate forecasts or send reports.
"""
from __future__ import annotations
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT, BACKTEST_DIR, DATA_PROC
from shared.scorecards import attach_outcomes, summarize


def gdp_forecasts(trajectory):
    rows = []
    for model, column in [('ensemble','nowcast'),('bridge','bridge'),('factor','factor'),('kalman','kalman'),('gdpnow','gdpnow'),('ar1','ar1')]:
        if column not in trajectory: continue
        part = pd.DataFrame({'system':'gdp', 'target':'gdp', 'target_period':trajectory.quarter,
                             'forecast_date':trajectory.ref_date, 'model':model, 'forecast':trajectory[column],
                             'provenance':trajectory.get('provenance','publication_lag_replay')})
        if model in ('gdpnow','ar1'):
            part['provenance'] = 'release_vintage_benchmark' if model == 'gdpnow' else 'first_release_history_baseline'
        if model == 'ensemble':
            for column in ['ci_lower','ci_upper']:
                if column in trajectory: part[column] = trajectory[column]
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def archived_forecasts(records):
    mapping = {'gdp':('gdp','gdp'), 'labor_payrolls':('labor','nfp'),
               'labor_unemployment':('labor','unemployment'), 'labor_claims':('labor','icsa')}
    rows = []
    for record in sorted(records, key=lambda r:r['emitted_at']):
        signal=record['signal']
        if signal['system'] not in mapping: continue
        system,target=mapping[signal['system']]
        period=signal['target_period']
        if target=='icsa' and '-W' in period:
            year,week=period.split('-W');period=date.fromisocalendar(int(year),int(week),6).isoformat()
        rows.append({'system':system,'target':target,'target_period':period,
                     'forecast_date':signal['date'],'model':'daily_nowcaster',
                     'forecast':signal['point_estimate'],'ci_lower':signal['ci_lower'], 'ci_upper':signal['ci_upper'],
                     'provenance':record['provenance'], 'emitted_at':record['emitted_at'], 'archive_record_id':record.get('record_id')})
    if not rows: return pd.DataFrame()
    # Earliest recorded run of each day; reruns stay in the source archive.
    return pd.DataFrame(rows).drop_duplicates(['system','target','target_period','forecast_date','model','provenance'],keep='first')


def verify_trajectory_manifest(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = path.with_suffix(".manifest.json")
    if not manifest.exists():
        return {"status": "missing_manifest", "sha256": digest}
    data = json.loads(manifest.read_text())
    expected = data.get("trajectory_sha256")
    if expected is None:
        return {"status": "unverified_manifest_schema", "sha256": digest}
    if expected != digest:
        raise ValueError("Trajectory checksum disagrees with its source manifest")
    return {"status": "verified", "sha256": digest,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}


def build(gdp_path, labor_outcomes, labor_forecasts, output, archive_root=None, gdp_outcomes=None):
    gdp_outcomes = Path(gdp_outcomes or BACKTEST_DIR/'release_scorecards/gdp_outcomes.csv')
    inputs = [Path(gdp_path), gdp_outcomes, Path(labor_outcomes), *map(Path,labor_forecasts)]
    source_hashes = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    trajectory_check = verify_trajectory_manifest(gdp_path)
    outcomes = pd.concat([pd.read_csv(gdp_outcomes),pd.read_csv(labor_outcomes)],ignore_index=True)
    forecast_parts = [gdp_forecasts(pd.read_csv(gdp_path)),*[pd.read_csv(p) for p in labor_forecasts]]
    archive_records = []
    if archive_root is not None:
        from shared.forecast_archive import iter_records
        archive_records=list(iter_records(archive_root))
        archived=archived_forecasts(archive_records)
        if not archived.empty: forecast_parts.append(archived)
    forecasts = pd.concat(forecast_parts,ignore_index=True)
    scored = attach_outcomes(forecasts,outcomes)
    covid = ((scored.target.eq('gdp') & scored.target_period.between('2020-01-01','2020-07-01')) |
             (~scored.target.eq('gdp') & scored.target_period.between('2020-03-01','2020-06-30')))
    samples = {'all':scored, 'ex_covid':scored[~covid], 'since_2023':scored[scored.target_period >= pd.Timestamp('2023-01-01')]}
    summary = pd.concat([summarize(frame).assign(sample=name) for name,frame in samples.items()],ignore_index=True)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    outcomes.to_csv(output/'outcomes.csv',index=False)
    scored.to_csv(output/'forecast_scores.csv',index=False)
    summary.to_csv(output/'scorecard.csv',index=False)
    manifest={'schema':'release-scorecards-v1','sources':source_hashes, 'trajectory_verification':trajectory_check,
              'outputs':{name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in ('outcomes.csv','forecast_scores.csv','scorecard.csv')},
              'archive_record_ids':[r['record_id'] for r in archive_records],
              'forecast_rows':len(forecasts),'pre_release_rows':int(scored.eligible.sum()),
              'finite_first_release_scores':int((scored.eligible & np.isfinite(scored.forecast) & np.isfinite(scored.actual_first)).sum()),
              'archive_policy':'earliest recorded run per day, model and provenance; same-day release excluded',
              'timing_counts':scored.timing_status.value_counts().to_dict(),
              'provenance_counts':scored.provenance.value_counts().to_dict()}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    lines=['# GDP and labor release scorecards','',
           'First releases and latest cached revisions are scored separately. Errors are forecast minus actual.',
           'Provenance groups are separate experiments; publication-lag replay uses revised inputs, not historical vintages.',
           'Release-day forecasts without verified intraday timing, post-release forecasts, and unknown forecast dates are excluded from predictive metrics.',
           'Repeated dates within a target period are correlated; period-balanced MAE gives each period equal weight within a horizon.','',
           '| Sample | Target | Model | Provenance | Horizon | Outcome | Dates / periods | MAE | RMSE | Bias |',
           '| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for r in summary[summary.n_scored>0].itertuples():
        lines.append(f'| {r.sample} | {r.target} | {r.model} | {r.provenance} | {r.horizon} | {r.outcome} | {r.n_scored} / {r.n_periods} | {r.mae:.3f} | {r.rmse:.3f} | {r.bias:+.3f} |')
    lines += ['', 'Missing forecasts/outcomes, excluded timing groups, interval coverage and widths are retained in `scorecard.csv`.',
              'Units: GDP and unemployment percentage points; payroll thousands of jobs; claims people.']
    (output/'scorecard.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(manifest,indent=2))
    return scored,summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gdp-trajectory',type=Path,default=BACKTEST_DIR/'release_scorecards/gdp_scored.csv')
    ap.add_argument('--gdp-outcomes',type=Path,default=BACKTEST_DIR/'release_scorecards/gdp_outcomes.csv')
    ap.add_argument('--labor-outcomes',type=Path,default=BACKTEST_DIR/'labor_release_vintages/outcomes.csv')
    ap.add_argument('--labor-forecasts',type=Path,nargs='+',default=[BACKTEST_DIR/'labor_release_vintages/forecasts.csv', BACKTEST_DIR/'labor_release_vintages/model_forecasts.csv'])
    ap.add_argument('--output',type=Path,default=BACKTEST_DIR/'release_scorecards')
    ap.add_argument('--archive-root',type=Path,default=ROOT/'forecast_archive')
    args=ap.parse_args()
    build(args.gdp_trajectory,args.labor_outcomes,args.labor_forecasts,args.output,args.archive_root,args.gdp_outcomes)


if __name__=='__main__':main()
