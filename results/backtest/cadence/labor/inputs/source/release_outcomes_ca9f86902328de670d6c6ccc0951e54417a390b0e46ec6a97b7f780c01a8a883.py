"""Cached ALFRED labor outcomes. Vintage dates are availability dates, not timestamps.

Payroll changes use both payroll levels from the same release vintage. Revised
means latest available as of the explicit cutoff, never an immutable final value.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT

SERIES = {'nfp': ('PAYEMS', 'thousands of jobs'),
          'unemployment': ('UNRATE', 'percent'), 'icsa': ('ICSA', 'claims')}
COLUMNS = ['target', 'target_period', 'release_date', 'actual_first',
           'actual_revised', 'revised_as_of', 'units', 'source']


def release_table(vintages: pd.DataFrame, target: str, as_of: str,
                  start: str = '2019-01-01') -> pd.DataFrame:
    """Derive first and latest outcomes from complete change-event history.

    The input must retain the complete vintage history for each observation;
    truncating realtime_start can misidentify revisions as initial releases.
    """
    sid, units = SERIES[target]
    frame = vintages.copy()
    for col in ('date', 'realtime_start'):
        frame[col] = pd.to_datetime(frame[col])
    frame['value'] = pd.to_numeric(frame.value, errors='coerce')
    frame = frame[np.isfinite(frame.value) & (frame.realtime_start <= pd.Timestamp(as_of))]
    frame = frame.sort_values(['date', 'realtime_start'])
    if frame.duplicated(['date', 'realtime_start']).any():
        raise ValueError('Duplicate observation/vintage pairs')
    groups = {day: group for day, group in frame.groupby('date')}
    rows = []
    for period, group in groups.items():
        if period < pd.Timestamp(start):
            continue
        first = group.iloc[0]
        initial, revised = float(first.value), float(group.iloc[-1].value)
        if target == 'nfp':
            previous = groups.get(period - pd.DateOffset(months=1))
            if previous is None:
                continue
            previous_initial = previous[previous.realtime_start <= first.realtime_start]
            if previous_initial.empty:
                continue
            initial -= float(previous_initial.iloc[-1].value)
            revised -= float(previous.iloc[-1].value)
        rows.append(dict(target=target, target_period=period.date().isoformat(),
                         release_date=first.realtime_start.date().isoformat(),
                         actual_first=initial, actual_revised=revised,
                         revised_as_of=str(pd.Timestamp(as_of).date()), units=units,
                         source=f'ALFRED {sid}; https://fred.stlouisfed.org/series/{sid}'))
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_vintages(series_id: str, observation_start: str, as_of: str,
                   cache: Path, refresh: bool = False) -> pd.DataFrame:
    """Reuse a bounded, dated cache; paginate ALFRED rather than truncate silently."""
    path = cache / f'{series_id}_{observation_start}_{as_of}.csv'
    if path.exists() and not refresh:
        return pd.read_csv(path)
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    key = os.getenv('FRED_API_KEY')
    if not key:
        raise RuntimeError('FRED_API_KEY required to populate labor vintage cache')
    rows, offset = [], 0
    while True:
        from fed.data import _fred_request
        response = _fred_request(
            params=dict(series_id=series_id, api_key=key, file_type='json',
                        observation_start=observation_start, realtime_start='1776-07-04',
                        realtime_end=as_of, limit=100000, offset=offset), timeout=90)
        # Do not expose response URLs, which include credentials, in error messages.
        if response.status_code != 200:
            raise RuntimeError(f'ALFRED {series_id} request failed (HTTP {response.status_code})')
        payload = response.json()
        batch = payload.get('observations', [])
        rows.extend(batch)
        offset += len(batch)
        if offset >= int(payload['count']):
            break
        if not batch:
            raise RuntimeError(f'ALFRED {series_id} returned incomplete pagination')
    result = pd.DataFrame(rows)
    cache.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    return result


def build_outcomes(output: Path, as_of: str, start: str = '2019-01-01',
                   refresh: bool = False,
                   vintage_frames: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    frames = []
    output.mkdir(parents=True, exist_ok=True)
    for target, (sid, _) in SERIES.items():
        # One prior observation is needed for first monthly payroll growth.
        obs_start = str((pd.Timestamp(start) - pd.DateOffset(months=1)).date())
        shared_cache = ROOT / 'data/processed/fed_vintages' / f'{sid}.parquet'
        if vintage_frames is not None:
            vintages = vintage_frames[sid]
        elif shared_cache.exists() and not refresh:
            vintages = pd.read_parquet(shared_cache)
        else:
            vintages = fetch_vintages(sid, obs_start, as_of, output / 'vintages', refresh)
        # Existing Fed caches may have been pulled before the requested cutoff.
        # Report that real cache boundary rather than implying a fresh pull.
        cache_cutoff = as_of
        if 'realtime_end' in vintages and not vintages.empty:
            cache_cutoff = min(as_of, str(vintages.realtime_end.max())[:10])
        frames.append(release_table(vintages, target, cache_cutoff, start))
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(output / 'outcomes.csv', index=False)
    (output / 'outcomes_manifest.json').write_text(json.dumps({
        'as_of': as_of, 'start': start, 'source': 'ALFRED complete observation vintage history',
        'release_date_precision': 'date only; no intraday ordering implied',
        'revision_policy': 'latest available at as_of, not final',
        'coverage': result.groupby('target').size().to_dict()}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', required=True)
    parser.add_argument('--start', default='2019-01-01')
    parser.add_argument('--output', type=Path, default=ROOT/'results/backtest/labor_release_vintages')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    print(build_outcomes(args.output, args.as_of, args.start, args.refresh).groupby('target').size())
