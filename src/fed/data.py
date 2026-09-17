"""Release-vintage training data; daily inference reuses production caches."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import unescape
import json
import os
from pathlib import Path
import re

import pandas as pd
import requests
from dotenv import load_dotenv
from shared.paths import ROOT, DATA_PROC

# Vintage rows record when each value became available, not just its period.
SERIES = {'pce': 'PCEPILFE', 'cpi': 'CPILFESL', 'unemployment': 'UNRATE',
          'payrolls': 'PAYEMS', 'claims': 'ICSA', 'gdp': 'GDPC1',
          'rate': 'DFEDTARU', 'rate_old': 'DFEDTAR', 'tips': 'T5YIE',
          'yield2': 'DGS2', 'credit': 'BAA10Y'}


def _fred_request(**kwargs):
    try:
        return requests.get('https://api.stlouisfed.org/fred/series/observations', **kwargs)
    except requests.RequestException:
        raise RuntimeError('FRED vintage request failed; connection or timeout error') from None


def fetch_vintages(series_id, path, end, refresh=False):
    from shared.vintage import PaginatedALFRED, read_cache, write_cache
    path = Path(path)
    if path.exists() and not refresh:
        return read_cache(path, series_id, '2002-01-01', end)
    client = PaginatedALFRED(observation_start='2002-01-01', realtime_start='2002-01-01', end=end)
    if not client.api_key:
        raise RuntimeError('FRED_API_KEY required to build Fed vintage dataset')
    frame = client.get_series_all_releases(series_id)
    return write_cache(frame, path, series_id, client.last_audit)


def asof_series(frame, cutoff):
    """Strictly preceding release day avoids unknown intraday release times."""
    cutoff = pd.Timestamp(cutoff).normalize()
    known = frame[(frame.realtime_start < cutoff) & (frame.date < cutoff)]
    known = known.sort_values(['date', 'realtime_start']).drop_duplicates('date', keep='last')
    return known.set_index('date')['value'].sort_index()


def parse_calendar(html, year):
    out = []
    headings = re.findall(r'<h[345][^>]*>(.*?)</h[345]>', html, re.S)
    for heading in headings:
        heading = unescape(re.sub('<[^>]+>', '', heading)).strip()
        heading = re.sub(r'[A-Za-z]+/([A-Za-z]+)', r'\1', heading)
        match = re.fullmatch(r'([A-Za-z]+) (\d+)(?:-(\d+))? Meeting - (\d{4})', heading)
        if match and int(match[4]) == year:
            out.append(pd.to_datetime(f'{match[1]} {match[3] or match[2]} {year}').date().isoformat())
        else:
            match = re.fullmatch(r'([A-Za-z]+) (\d+)-([A-Za-z]+) (\d+) Meeting - (\d{4})', heading)
            if match and int(match[5]) == year:
                out.append(pd.to_datetime(f'{match[3]} {match[4]} {year}').date().isoformat())
    return sorted(set(out))


def calendar(path, refresh=False):
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    dates = []
    for year in range(2004, 2021):
        r = requests.get(f'https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm', timeout=30)
        r.raise_for_status()
        found = parse_calendar(r.text, year)
        if not (7 <= len(found) <= 8):
            raise ValueError(f'Calendar parse needs review: {year}, {found}')
        dates.extend(found)
    # Official current calendar, archived at fomccalendars.htm (2021–2025).
    for year, days in {
        2021: '01-27 03-17 04-28 06-16 07-28 09-22 11-03 12-15',
        2022: '01-26 03-16 05-04 06-15 07-27 09-21 11-02 12-14',
        2023: '02-01 03-22 05-03 06-14 07-26 09-20 11-01 12-13',
        2024: '01-31 03-20 05-01 06-12 07-31 09-18 11-07 12-18',
        2025: '01-29 03-19 05-07 06-18 07-30 09-17 10-29 12-10',
    }.items():
        dates.extend(f'{year}-{d}' for d in days.split())
    from fed.monitor import MEETINGS
    dates.extend(d.isoformat() for d in MEETINGS)
    dates = sorted(set(dates))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dates, indent=2))
    return dates


def prepare(data_dir=DATA_PROC, end=None, refresh=False):
    end = end or date.today().isoformat()
    folder = data_dir / 'fed_vintages'
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {name: pool.submit(fetch_vintages, sid, folder / f'{sid}.parquet', end, refresh)
                for name, sid in SERIES.items()}
        frames = {name: job.result() for name, job in jobs.items()}
    meetings = calendar(data_dir / 'fed_meetings.json')
    return frames, meetings


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--refresh', action='store_true')
    p.add_argument('--end')
    a = p.parse_args()
    prepare(end=a.end, refresh=a.refresh)
