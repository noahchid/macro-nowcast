"""Small payroll change baselines from strictly available PAYEMS level vintages.

Research helpers only: no fitting of runtime models, network access or cache
writes. Inputs are monthly payroll levels in thousands; outputs are monthly job
changes in thousands. Missing release events remain missing, never backfilled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MODELS=('last_change','mean3','median3','mean6','lineartrend6','dampedtrend')


def _day(value):
    day=pd.Timestamp(value)
    if pd.isna(day):raise ValueError('Missing target/cutoff date')
    if day.tzinfo is not None:day=day.tz_convert('America/New_York').tz_localize(None)
    return day.normalize()


def payroll_baselines(frame, target_period, cutoff):
    """Return (forecast dictionary, audit) on one released monthly calendar.

    Only reference months before the target and releases strictly before cutoff
    enter. The latest selected reference month anchors all windows; an explicit
    missing latest value is not replaced with an older finite observation. Each
    change is the difference of two calendar-adjacent levels selected in the same
    as-of information set. Mean/median forecasts are constant monthly-change
    projections for either supported horizon; lineartrend6 is a six-level slope.
    """
    target=_day(target_period).to_period('M').start_time
    cutoff=_day(cutoff)
    forecasts={name:np.nan for name in MODELS}
    audit={'target_period':str(target.date()),'cutoff':str(cutoff.date()),
           'last_reference':None,'latest_release_used':None,'steps':None,'nvalid':0,
           'units':'thousands of jobs per month','status':'no_available_history',
           'models':{name:'no_available_history' for name in MODELS},
           'policy':'strict_release_before_cutoff_reference_before_target_calendar_no_fill_max2steps'}
    required={'date','realtime_start','value'}
    if not required.issubset(frame):raise ValueError('PAYEMS vintage frame requires date, realtime_start, value')
    data=frame[list(required)].copy()
    for col in ('date','realtime_start'):
        data[col]=pd.to_datetime(data[col],errors='raise')
        if data[col].isna().any():raise ValueError('Missing vintage dates')
        if data[col].dt.tz is not None:data[col]=data[col].dt.tz_convert('America/New_York').dt.tz_localize(None)
        data[col]=data[col].dt.normalize()
    if not data.date.dt.is_month_start.all():raise ValueError('PAYEMS reference dates must be monthly starts')
    data['value']=pd.to_numeric(data.value,errors='coerce').replace([np.inf,-np.inf],np.nan)
    duplicates=data.duplicated(['date','realtime_start'],keep=False)
    if duplicates.any():
        counts=data[duplicates].groupby(['date','realtime_start']).value.nunique(dropna=False)
        if (counts>1).any():raise ValueError('Conflicting duplicate PAYEMS observation/release values')
    data=data.drop_duplicates(['date','realtime_start']).sort_values(['date','realtime_start'])
    eligible=data[(data.realtime_start<cutoff)&(data.date<target)&(data.date<cutoff)]
    selected=eligible.drop_duplicates('date',keep='last').set_index('date')
    if selected.empty:return forecasts,audit
    forecasts, kernel_audit=baselines_from_levels(selected.value,target)
    audit.update(kernel_audit)
    audit['cutoff']=str(cutoff.date())
    audit['latest_release_used']=str(selected.realtime_start.max().date())
    audit['policy']='strict_release_before_cutoff_reference_before_target_calendar_no_fill_max2steps'
    return forecasts,audit


def baselines_from_levels(series, target_period):
    """Pure calendar kernel for retrieved levels; does not assert release vintages.

    Callers own source availability. The kernel withholds the target month,
    preserves explicit missing values and enforces the same two-month horizon.
    """
    target=_day(target_period).to_period('M').start_time
    forecasts={name:np.nan for name in MODELS}
    audit={'target_period':str(target.date()),'last_reference':None,
           'latest_release_used':None,'steps':None,'nvalid':0,
           'units':'thousands of jobs per month','status':'no_available_history',
           'models':{name:'no_available_history' for name in MODELS},
           'policy':'caller_supplied_levels_reference_before_target_calendar_no_fill_max2steps'}
    levels=pd.Series(series).copy()
    levels.index=pd.to_datetime(levels.index,errors='raise')
    if levels.index.tz is not None:
        levels.index=levels.index.tz_convert('America/New_York').tz_localize(None)
    levels.index=levels.index.normalize()
    if levels.index.isna().any() or not levels.index.is_month_start.all():
        raise ValueError('PAYEMS reference dates must be monthly starts')
    if levels.index.duplicated().any():raise ValueError('Duplicate PAYEMS reference months')
    levels=pd.to_numeric(levels,errors='coerce').replace([np.inf,-np.inf],np.nan).sort_index()
    levels=levels[levels.index<target]
    if levels.empty:return forecasts,audit
    last=levels.index.max();steps=target.to_period('M').ordinal-last.to_period('M').ordinal
    levels=levels.asfreq('MS');changes=levels.diff()
    audit.update(last_reference=str(last.date()),steps=steps,
                 nvalid=int(np.isfinite(changes).sum()),nvalid_levels=int(np.isfinite(levels).sum()),
                 latest_level_missing=bool(pd.isna(levels.iloc[-1])))
    if not 1<=steps<=2:
        audit.update(status='unsupported_horizon',models={name:'unsupported_horizon' for name in MODELS})
        return forecasts,audit
    def complete(series,n):
        values=series.tail(n).to_numpy(dtype=float)
        return values if len(values)==n and np.isfinite(values).all() else None
    one=complete(changes,1);three=complete(changes,3);six=complete(changes,6);sixlevels=complete(levels,6)
    if one is not None:forecasts['last_change']=float(one[-1])
    if three is not None:
        forecasts['mean3']=float(np.mean(three));forecasts['median3']=float(np.median(three))
    if six is not None:
        forecasts['mean6']=float(np.mean(six))
        recent,prior=np.mean(six[-3:]),np.mean(six[:3])
        forecasts['dampedtrend']=float(recent+0.5*(recent-prior))
    if sixlevels is not None:
        # Center levels first to avoid precision loss from their large absolute scale.
        x=np.arange(6,dtype=float);x-=x.mean()
        forecasts['lineartrend6']=float(x@(sixlevels-sixlevels.mean())/(x@x))
    audit['models']={name:'ok' if np.isfinite(value) else 'insufficient_contiguous_history' for name,value in forecasts.items()}
    audit['status']='ok' if all(np.isfinite(v) for v in forecasts.values()) else 'partial' if any(np.isfinite(v) for v in forecasts.values()) else 'missing_contiguous_history'
    return forecasts,audit
