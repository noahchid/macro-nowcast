"""Offline weekday/current-target coverage audit and GDP fitting reconstruction.

Saved fixed-horizon panels cannot fill missing daily predictions. Date-only
releases produce explicit ambiguous claims targets on release day.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT
from shared.signal import _json_safe
from shared.calibration_state import atomic_json


def emission_grid(outcomes, start, end):
    rows=[];o=outcomes.copy()
    o['release_date']=pd.to_datetime(o.release_date)
    o['target_period']=pd.to_datetime(o.target_period)
    claims=o[o.target=='icsa']
    for day in pd.bdate_range(start,end):
        for target in ('gdp','nfp','unemployment','icsa'):
            status='scheduled_current_target'
            if target=='gdp': period=day.to_period('Q').start_time
            elif target!='icsa': period=day.to_period('M').start_time
            else:
                released=claims[claims.release_date<day]
                period=released.target_period.max()+pd.Timedelta(days=7) if len(released) else pd.NaT
                if (claims.release_date==day).any(): status='release_day_target_ambiguous_without_timestamp'
                elif pd.isna(period): status='missing_prior_claims_release'
            rows.append({'target':target,'forecast_date':day,'target_period':period,
                         'scheduled_at':day.strftime('%Y-%m-%d')+'T14:45:00Z','grid_status':status})
    return pd.DataFrame(rows)


def grid_coverage(grid, panels):
    """Keep every scheduled row; flag holes and ambiguous release-day ordering."""
    keys=['target','forecast_date','target_period']
    p=panels.copy()
    for col in keys[1:]:p[col]=pd.to_datetime(p[col])
    # Multiple model policies do not count as multiple covered emission slots.
    coverage=p.groupby(keys,dropna=False).forecast.agg(lambda v:bool(np.isfinite(v).any())).rename('saved_finite_prediction').reset_index()
    result=grid.merge(coverage,on=keys,how='left',validate='one_to_one')
    result['saved_finite_prediction']=result.saved_finite_prediction.eq(True)
    result['unambiguous_saved_prediction']=result.saved_finite_prediction & result.grid_status.eq('scheduled_current_target')
    result['observed_email_validated']=False
    return result


def weights(history):
    from gdp.models.ensemble import EnsembleCombiner
    a=history.actual_advance.to_numpy();mses={}
    for col in ('bridge','factor','kalman'):
        err=history[col].to_numpy()-a;err=err[np.isfinite(err)]
        if len(err)>=8: mses[col]=float(np.mean(err**2))
    ensemble=EnsembleCombiner();ensemble.set_weights_skill(mses,power=1)
    return np.array([ensemble.bridge_weight,ensemble.factor_weight,ensemble.kalman_weight])


def combine(frame,w):
    from gdp.models.ensemble import EnsembleCombiner
    return np.array([EnsembleCombiner._combine_points(values,w)
                     for values in frame[['bridge','factor','kalman']].to_numpy(float)])


def reconstruct_gdp(frame):
    """Frozen full-sample fit vs strictly released-history fit on identical rows.

    This reconstructs fitting mechanics from a saved revised-input trajectory;
    neither policy represents an observed emitted-error calibration history.
    """
    from gdp.nowcast.calibration import fit_conditional_scale, conditional_band
    d=frame.copy();d['ref_date']=pd.to_datetime(d.ref_date)
    d['release_date']=d.ref_date+pd.to_timedelta(d.days_to_release,unit='D')
    d['period']=d.quarter.map(lambda q:pd.Period(q.replace('-Q','Q')).start_time)
    if d.duplicated(['quarter','ref_date']).any():raise ValueError('Duplicate trajectory rows')
    d['disagreement']=d[['bridge','factor','kalman']].max(axis=1)-d[['bridge','factor','kalman']].min(axis=1)
    d.loc[d[['bridge','factor','kalman']].notna().sum(axis=1)<2,'disagreement']=np.nan
    train=d[~d.quarter.isin(['2020-Q1','2020-Q2','2020-Q3'])]
    full_w=weights(train)
    # Production quarterly caller fits scale on trajectory nowcast errors,
    # not on the point predictions from its newly selected global weights.
    full_scale=fit_conditional_scale(abs(train.nowcast-train.actual_advance),train.disagreement)
    selected=d[(d.ref_date.dt.dayofweek<5)&(d.period==d.ref_date.dt.to_period('Q').dt.start_time)&(d.days_to_release>0)]
    rows=[]
    for _,r in selected.iterrows():
        hist=train[train.release_date<r.ref_date]
        for policy,w,scale in [('retrospective_full_sample',full_w,full_scale),
                               ('released_history_reconstruction',weights(hist),None)]:
            if policy=='released_history_reconstruction' and hist.quarter.nunique()>=8:
                point_hist=combine(hist,w)
                scale=fit_conditional_scale(abs(point_hist-hist.actual_advance),hist.disagreement)
            point=float(combine(pd.DataFrame([r]),w)[0]);band=conditional_band(r.disagreement,scale)
            error=point-r.actual_advance
            rows.append({'quarter':r.quarter,'forecast_date':r.ref_date,'policy':policy,
                         'actual_first':r.actual_advance,'forecast':point,'error':error,
                         'width':2*band,'covered':float(abs(error)<=band) if np.isfinite(band) else np.nan,
                         'interval_score':2*band+20*max(abs(error)-band,0) if np.isfinite(band) else np.nan,
                         'history_quarters':hist.quarter.nunique() if policy.startswith('released') else train.quarter.nunique(),
                         'bridge_weight':w[0],'factor_weight':w[1],'kalman_weight':w[2]})
    predictions=pd.DataFrame(rows);summary=[]
    for window,mask in {'all':pd.Series(True,index=predictions.index),
                        'since_2023':predictions.forecast_date>=pd.Timestamp('2023-01-01'),
                        'stress_2020':predictions.quarter.str.startswith('2020')}.items():
        group=predictions[mask]
        finite=group[np.isfinite(group[['error','width']]).all(axis=1)]
        common=finite.groupby(['quarter','forecast_date']).policy.nunique()
        keys=set(common[common==2].index)
        for policy,g in group.groupby('policy'):
            paired=g[[tuple(x) in keys for x in g[['quarter','forecast_date']].to_numpy()]]
            e=g.error.dropna()
            summary.append({'window':window,'policy':policy,'rows':len(g),'quarters':g.quarter.nunique(),
                            'mae':e.abs().mean(),'rmse':np.sqrt((e**2).mean()),'bias':e.mean(),
                            'paired_interval_rows':len(paired),'coverage':paired.covered.mean(),
                            'width':paired.width.mean(),'interval_score':paired.interval_score.mean()})
    return predictions,pd.DataFrame(summary)


def run(output, root=ROOT):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);root=Path(root)
    inputs={'labor_predictions':root/'results/backtest/cadence/labor/predictions.csv',
            'labor_outcomes':root/'results/backtest/cadence/labor/outcomes.csv',
            'gdp_trajectory':root/'results/backtest/gdp_nowcast_trajectory.csv'}
    labor=pd.read_csv(inputs['labor_predictions']);outcomes=pd.read_csv(inputs['labor_outcomes'])
    gdp=pd.read_csv(inputs['gdp_trajectory'])
    gdp_panel=pd.DataFrame({'target':'gdp','forecast_date':gdp.ref_date,
                           'target_period':gdp.quarter.map(lambda q:pd.Period(q.replace('-Q','Q')).start_time),'forecast':gdp.nowcast})
    panels=pd.concat([labor[['target','forecast_date','target_period','forecast']],gdp_panel],ignore_index=True)
    grid=emission_grid(outcomes,'2019-01-01','2026-08-31');coverage=grid_coverage(grid,panels)
    coverage.to_csv(output/'weekday_grid.csv',index=False)
    predictions,summary=reconstruct_gdp(gdp)
    predictions.to_csv(output/'gdp_reconstruction.csv',index=False);summary.to_csv(output/'gdp_summary.csv',index=False)
    from shared.forecast_archive import iter_records
    records=list(iter_records(root/'forecast_archive'))
    report={'schema':'emission-calibration-audit/1',
            'inputs':{k:{'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in inputs.items()},
            'grid':coverage.groupby('target').agg(scheduled=('target','size'),saved_finite=('saved_finite_prediction','sum'),unambiguous_saved=('unambiguous_saved_prediction','sum')).to_dict('index'),
            'ambiguous_claims_release_days':int((coverage.grid_status=='release_day_target_ambiguous_without_timestamp').sum()),
            'observed_receipts':len(records),'versioned_observed_receipts':sum(r.get('provenance')=='observed_run' and r.get('calibration_contract',{}).get('status')=='versioned' for r in records),
            'gdp_metrics':summary.to_dict('records'),
            'decision':'No calibration promotion. Missing daily forecasts and dated state history prevent historical daily-email validation.',
            'limitations':['Weekday grid is current schedule, not reconstructed historical workflow uptime.',
                           'Claims release-day target ordering is ambiguous with date-only outcomes; no 08:30 timestamp is invented.',
                           'Saved GDP trajectory uses revised inputs and repeated quarters; released-history fitting is a timing counterfactual, not observed errors.',
                           'Retrospective GDP scale reproduces raw-disagreement fitting; live smoothed-state coverage is not established.',
                           'No missing grid predictions are interpolated or fabricated; no legacy state is backdated.']}
    atomic_json(output/'report.json',_json_safe(report));return report


if __name__=='__main__':
    print(json.dumps(_json_safe(run(ROOT/'results/backtest/versioned_calibration')),indent=2))
