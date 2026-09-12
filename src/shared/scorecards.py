"""Release-aware scorecards; never mix original runs, vintage replays and restatements."""
from __future__ import annotations
import numpy as np
import pandas as pd

FORECAST_KEYS = ['system', 'target', 'target_period', 'forecast_date', 'model', 'provenance']
OUTCOME_KEYS = ['target', 'target_period']


def period_start(value, target):
    if pd.isna(value):
        return pd.NaT
    if target == 'gdp':
        return pd.Period(str(value).replace('-Q', 'Q'), freq='Q').start_time
    if target in ('nfp', 'unemployment'):
        return pd.Timestamp(value).to_period('M').start_time
    return pd.Timestamp(value).normalize()


def _horizon(days):
    if pd.isna(days): return 'unknown'
    if days < 0: return 'post_release'
    if days == 0: return 'release_day_unverified'
    if days <= 7: return '1-7d'
    if days <= 21: return '8-21d'
    if days <= 45: return '22-45d'
    if days <= 75: return '46-75d'
    return '>75d'


def attach_outcomes(forecasts: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Keep missing data and timing exclusions visible; output one row per forecast."""
    f, o = forecasts.copy(), outcomes.copy()
    for name in FORECAST_KEYS + ['forecast']:
        if name not in f: raise ValueError(f'Missing forecast field: {name}')
    for name in OUTCOME_KEYS + ['release_date', 'actual_first', 'actual_revised']:
        if name not in o: raise ValueError(f'Missing outcome field: {name}')
    for frame in (f, o):
        frame['target_period'] = [period_start(p, t) for p, t in zip(frame.target_period, frame.target)]
    f['forecast_date'] = pd.to_datetime(f.forecast_date).dt.normalize()
    o['release_date'] = pd.to_datetime(o.release_date).dt.normalize()
    if o[OUTCOME_KEYS].isna().any().any(): raise ValueError('Missing outcome identity')
    if o.duplicated(OUTCOME_KEYS).any(): raise ValueError('Duplicate outcome periods')
    # Different intraday runs belong in the immutable archive. Score one chosen run
    # per model/date; never accidentally overweight reruns.
    if f.duplicated(FORECAST_KEYS).any(): raise ValueError('Duplicate forecast identity; select a daily run first')
    joined = f.merge(o, on=OUTCOME_KEYS, how='left', validate='many_to_one')
    for column in ['forecast', 'actual_first', 'actual_revised']:
        joined[column] = pd.to_numeric(joined[column], errors='coerce')
    joined['days_to_release'] = (joined.release_date - joined.forecast_date).dt.days
    joined['horizon'] = joined.days_to_release.map(_horizon)
    joined['timing_status'] = np.select(
        [joined.target_period.isna(), joined.forecast_date.isna(), joined.release_date.isna(), joined.days_to_release < 0, joined.days_to_release == 0],
        ['unknown_target_period', 'unknown_forecast_date', 'unknown_release_date', 'post_release', 'same_day_unverified'], default='pre_release')
    joined['eligible'] = joined.timing_status == 'pre_release'
    joined['revision'] = joined.actual_revised - joined.actual_first
    for kind in ('first', 'revised'):
        joined[f'error_{kind}'] = joined.forecast - joined[f'actual_{kind}']
    return joined


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """Report timing exclusions, outcome coverage and distinct economic periods."""
    group_keys = ['system', 'target', 'model', 'provenance', 'horizon', 'timing_status']
    rows = []
    for key, group in scored.groupby(group_keys, dropna=False, sort=True):
        for kind in ('first', 'revised'):
            actual = pd.to_numeric(group[f'actual_{kind}'], errors='coerce')
            forecast = pd.to_numeric(group.forecast, errors='coerce')
            valid = group.eligible & np.isfinite(actual) & np.isfinite(forecast)
            errors = forecast[valid] - actual[valid]
            row = dict(zip(group_keys, key))
            row.update(outcome=kind, n_forecasts=len(group), n_scored=int(valid.sum()),
                       n_periods=int(group.loc[valid, 'target_period'].nunique()),
                       n_missing_forecast=int((~np.isfinite(forecast)).sum()),
                       n_missing_outcome=int((~np.isfinite(actual)).sum()),
                       mae=float(errors.abs().mean()), rmse=float(np.sqrt((errors**2).mean())), bias=float(errors.mean()))
            if {'ci_lower', 'ci_upper'} <= set(group):
                lo, hi = pd.to_numeric(group.ci_lower, errors='coerce'), pd.to_numeric(group.ci_upper, errors='coerce')
                interval_ok = valid & np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
                row.update(n_intervals=int(interval_ok.sum()),
                           coverage=float(((actual[interval_ok] >= lo[interval_ok]) & (actual[interval_ok] <= hi[interval_ok])).mean()),
                           mean_width=float((hi[interval_ok] - lo[interval_ok]).mean()))
            # Equal-period MAE prevents long release delays from dominating a bucket.
            per_period = pd.DataFrame({'period': group.loc[valid, 'target_period'], 'error': errors.abs()}).groupby('period').error.mean()
            row['period_balanced_mae'] = float(per_period.mean())
            rows.append(row)
    return pd.DataFrame(rows)
