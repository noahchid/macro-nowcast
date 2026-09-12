"""Durable ALFRED release cache; never silently substitute stale network results."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from shared.paths import ROOT


def load_releases(series_id: str, cache_dir: Path | None = None, *, refresh=False,
                  fred=None) -> pd.DataFrame:
    cache_dir = Path(cache_dir or ROOT / 'data/processed/gdp_vintages')
    path = cache_dir / f'{series_id}.csv'
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=['date', 'realtime_start'])
    if fred is None:
        from dotenv import load_dotenv
        from fredapi import Fred
        load_dotenv(ROOT / '.env')
        fred = Fred(api_key=os.getenv('FRED_API_KEY'))
    frame = fred.get_series_all_releases(series_id).copy()
    for column in ('date', 'realtime_start'):
        frame[column] = pd.to_datetime(frame[column])
    frame['value'] = pd.to_numeric(frame['value'], errors='coerce')
    frame = frame.dropna(subset=['date', 'realtime_start', 'value'])
    frame = frame.sort_values(['date', 'realtime_start']).drop_duplicates(['date', 'realtime_start'], keep='last')
    if frame.empty:
        raise ValueError(f'No valid ALFRED releases for {series_id}; cache was not changed')
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    path.with_suffix('.manifest.json').write_text(json.dumps({
        'series_id': series_id, 'source': 'ALFRED via fredapi get_series_all_releases',
        'fetched_at': pd.Timestamp.now(tz='UTC').isoformat(), 'rows': len(frame),
        'latest_release': frame.realtime_start.max().isoformat(),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }, indent=2))
    return frame
