"""Research reconstruction of production interval methods on dated replay errors.

Never loads a production error store. Historical store versions and daily EWMA
state were not archived, so these are method diagnostics, not past email bands.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from shared.calibration import OOSCalibrator as LaborCalibrator, MIN_PER_BUCKET
from gdp.nowcast.error_store import OOSCalibrator as GDPCalibrator


def _valid(bounds):
    return bool(np.isfinite(bounds).all() and bounds[0] <= bounds[1])


def interval_history(panel, row):
    """One intended final production-target receipt per released target period.

    Select the final receipt before dropping failed forecasts: a failed last
    receipt must not be silently replaced by an easier earlier forecast.
    """
    cutoff = row.calibration_refresh_date
    known = panel[(panel.policy == row.policy) & (panel.target == row.target) &
                  (panel.release_date < cutoff) & (panel.forecast_date < panel.release_date) &
                  (panel.target_period < row.target_period) & panel.get('production_comparable', panel.production_target_match)].copy()
    known = known.sort_values('forecast_date').groupby('target_period').tail(1)
    known = known[np.isfinite(known[['forecast','actual_first']]).all(axis=1)]
    if row.target == 'gdp':
        known = known[~known.target_period.isin(pd.to_datetime(['2020-01-01','2020-04-01','2020-07-01']))]
    else:
        known = known[~known.target_period.between('2020-03-01','2020-06-30')]
    return known.sort_values(['release_date','target_period'])


def reconstruct(panel):
    """Input rows require target,policy,dates,actual,forecast,raw90 bounds.

    calibration_refresh_date is a simulated bundle/calibrator refresh, not the
    target's reference date. Source-policy fingerprints stay fixed within replay.
    Claims keeps its version-gated bootstrap policy; monthly/GDP OOS methods use
    strictly released matched-cadence residuals reconstructed at refresh time.
    """
    frame=panel.copy()
    if 'production_comparable' not in frame:
        frame['production_comparable']=frame.production_target_match
    for col in ['target_period','forecast_date','release_date','calibration_refresh_date']:
        frame[col]=pd.to_datetime(frame[col])
        if frame[col].isna().any():raise ValueError(f'Missing {col}')
    if (frame.calibration_refresh_date>frame.forecast_date).any():raise ValueError('Future calibration refresh')
    keys=['policy','target','target_period','forecast_date']
    if frame.duplicated(keys).any():raise ValueError('Duplicate forecast receipt')
    for _,group in frame.groupby(['target','target_period']):
        if group.release_date.nunique()!=1 or group.actual_first.nunique(dropna=False)!=1:
            raise ValueError('Inconsistent first-release outcome')
    frame=frame.sort_values(['forecast_date','target','policy','target_period'])
    rows=[]
    for row in frame.itertuples():
        raw=(row.ci_lower,row.ci_upper)
        bounds=raw; source='residual_bootstrap'; n=0; last=None
        if row.target!='icsa' and np.isfinite(row.forecast):
            known=interval_history(frame,row);n=len(known)
            last=known.release_date.max() if n else None
            errors=(known.actual_first-known.forecast).to_numpy()
            # Match callers: labor build_calibrator guards at30; GDP's actual
            # pooled calibrator accepts any nonempty pool (including narrow bands).
            eligible=n>0 if row.target=='gdp' else n>=MIN_PER_BUCKET
            if eligible:
                cal=GDPCalibrator().fit(errors) if row.target=='gdp' else LaborCalibrator(errors)
                candidate=cal.interval(row.forecast,level=.9)
                if _valid(candidate):bounds=candidate;source='reconstructed_pooled_oos'
        base={key:getattr(row,key) for key in keys}
        base.update(release_date=row.release_date,calibration_refresh_date=row.calibration_refresh_date,
                    actual_first=row.actual_first,forecast=row.forecast,production_target_match=row.production_target_match,
                    production_comparable=row.production_comparable,
                    days_to_release=(row.release_date-row.forecast_date).days,n_errors=n,history_last_release=last)
        for method,band in [('raw_bootstrap',raw),('production_method_reconstruction',bounds)]:
            ok=_valid(band) and np.isfinite(row.actual_first) and np.isfinite(row.forecast)
            lo,hi=band
            rows.append(dict(base,method=method,interval_source='residual_bootstrap' if method=='raw_bootstrap' else source,
                             lower=lo,upper=hi,covered=float(lo<=row.actual_first<=hi) if ok else np.nan,
                             width=hi-lo if ok else np.nan,
                             interval_score=hi-lo+20*max(lo-row.actual_first,0)+20*max(row.actual_first-hi,0) if ok else np.nan))
    return pd.DataFrame(rows)


def summarize(rows):
    output=[]
    for window,mask in {'all_prerelease':rows.days_to_release>0,
                        'since_2023':(rows.days_to_release>0)&(rows.target_period>=pd.Timestamp('2023-01-01')),
                        'since_2025':(rows.days_to_release>0)&(rows.target_period>=pd.Timestamp('2025-01-01'))}.items():
        for scope,scope_mask in [('fixed_grid',mask),('production_comparable',mask&rows.production_comparable)]:
            selected=rows.loc[scope_mask].copy()
            common_keys=['target','target_period','forecast_date']
            selected['valid']=np.isfinite(selected[['covered','width','interval_score']]).all(axis=1)
            expected=rows.groupby('target').apply(lambda g: len(g[['policy','method']].drop_duplicates()),include_groups=False)
            selected['common']=(selected.groupby(common_keys).valid.transform('all') &
                                (selected.groupby(common_keys).valid.transform('size')==selected.target.map(expected)))
            for (target,policy,method),group in selected.groupby(['target','policy','method']):
                paired=group[group.common]
                output.append({'window':window,'scope':scope,'target':target,'policy':policy,'method':method,
                               'attempted':len(group),'paired_dates':len(paired),'target_periods':paired.target_period.nunique(),
                               'coverage90':paired.covered.mean(),'mean_width':paired.width.mean(),'mean_interval_score':paired.interval_score.mean(),
                               'oos_selected':int((group.interval_source=='reconstructed_pooled_oos').sum())})
    return pd.DataFrame(output)
