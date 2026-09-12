"""Offline cadence comparisons and explicitly reconstructed interval diagnostics."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT
from shared.signal import _json_safe
from shared.cadence_intervals import reconstruct,summarize
from gdp.backtest.vintage_replay import score_comparison

OUTPUT=ROOT/'results/backtest/cadence'


def run(output=OUTPUT):
    output=Path(output)
    labor_path=output/'labor/predictions.csv'
    gdp_path=output/'gdp/predictions.csv'
    base_path=ROOT/'results/backtest/gdp_vintages/predictions.csv'
    labor=pd.read_csv(labor_path).rename(columns={'model':'policy','ci90_lower':'ci_lower','ci90_upper':'ci_upper'})
    panels=[labor]
    gdp=pd.read_csv(gdp_path);baseline=pd.read_csv(base_path)
    gdp_scores=score_comparison(baseline,gdp)
    for score in gdp_scores.values():
        score['input_change_refit']=score.pop('revised_lag_baseline')
        score['production_gate_refit']=score.pop('input_vintage')
    for name,frame in [('cadence',gdp),('every_input_change',baseline)]:
        d=frame.copy();d['target']='gdp';d['policy']=name
        d['target_period']=pd.PeriodIndex(d.quarter.str.replace('-',''),freq='Q').start_time
        d['forecast_date']=pd.to_datetime(d.ref_date)
        d['release_date']=d.forecast_date+pd.to_timedelta(d.days_to_release,unit='D')
        d['forecast']=d.nowcast;d['actual_first']=d.actual_advance
        d['production_target_match']=d.forecast_date.dt.to_period('Q')==d.target_period.dt.to_period('Q')
        d['calibration_refresh_date']=(d.fit_receipt.map(lambda s:json.loads(s)['fit_date']) if name=='cadence' else d.forecast_date)
        panels.append(d)
    data=pd.concat(panels,ignore_index=True)
    for c in ['target_period','forecast_date','release_date','calibration_refresh_date']:
        data[c]=pd.to_datetime(data[c])
    data['scheduled_daily_run']=data.forecast_date.dt.dayofweek<5
    data['production_comparable']=data.production_target_match&data.scheduled_daily_run
    # Comparator refits/calibrates at its own forecast cutoff. Cadence rows use
    # the successful simulated bundle/calibrator refresh supplied by the replay.
    direct=data.policy.isin(['every_cutoff','every_input_change'])
    data.loc[direct,'calibration_refresh_date']=data.loc[direct,'forecast_date']
    rows=reconstruct(data)
    rows.to_csv(output/'interval_predictions.csv',index=False)
    summarize(rows).to_csv(output/'interval_summary.csv',index=False)
    summaries=[]
    for target,frame in data.groupby('target'):
        keys=['target_period','forecast_date'];pivot=frame.pivot(index=keys,columns='policy',values='forecast')
        valid=pivot.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
        eligible=frame.set_index(keys).index.isin(pivot.index[valid]);frame=frame.loc[eligible]
        for window,mask in {'all':frame.days_to_release>0,'since_2023':(frame.days_to_release>0)&(frame.target_period>='2023-01-01'),
                            'since_2025':(frame.days_to_release>0)&(frame.target_period>='2025-01-01')}.items():
            for scope,subset in [('fixed_grid',frame.loc[mask]),('production_comparable',frame.loc[mask&frame.production_comparable])]:
                for policy,g in subset.groupby('policy'):
                    e=g.forecast-g.actual_first
                    summaries.append({'target':target,'window':window,'scope':scope,'policy':policy,'n':len(g),
                                      'periods':g.target_period.nunique(),'mae':abs(e).mean(),'rmse':np.sqrt((e**2).mean()),'bias':e.mean()})
    pd.DataFrame(summaries).to_csv(output/'point_summary.csv',index=False)
    fields=['target','policy','target_period','forecast_date','release_date','fit_date','calibration_refresh_date',
            'production_target_match','scheduled_daily_run','production_comparable']
    data.reindex(columns=fields).to_csv(output/'target_schedule_audit.csv',index=False)
    paths=[labor_path,gdp_path,base_path,ROOT/'src/shared/cadence_intervals.py',Path(__file__)]
    report={'purpose':'Coefficient-cadence comparison and production interval-method reconstruction, not historical email reproduction.',
        'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'gdp_point_comparison':gdp_scores,
        'cohorts':data.groupby(['target','policy']).agg(rows=('forecast','size'),target_match=('production_target_match','sum'),
                target_and_weekday_match=('production_comparable','sum')).reset_index().to_dict('records'),
        'limitations':['Strict prior-date vintages delay same-day releases relative to successful live after-release fetches.',
            'Historical workflow failures, manual runs, cache eviction, runtime changes and queue ordering are not reconstructed.',
            'Fixed horizon/weekly grid is not the complete production daily emission grid; comparable subset requires target and weekday match.',
            'Reconstructed error pools use one final intended production-comparable receipt per target period, excluding COVID; historical store versions are unavailable.',
            'No current legacy error store was used inside historical folds; production currently does not auto-ingest these simulated errors.',
            'GDP prior conditional EWMA state and historical conditional parameters unavailable; fallback diagnostic retains raw bootstrap.',
            'GDP raw bootstrap retains200draw comparison setting versus live2000; interval-method scores are not exact emailed bands.',
            'GDP coefficient comparison retains item12 ensemble weighting; frozenweight sensitivity is separately labeled point-only.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report),indent=2,allow_nan=False))
    print(pd.DataFrame(summaries).query('window == "since_2023"').to_string(index=False))
    return report


if __name__=='__main__':run()
