"""Shared ALFRED pagination, missing-release preservation and cache receipts."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings
import numpy as np
import pandas as pd
from shared.paths import ROOT

def normalize_releases(frame):
    frame = frame[['date', 'realtime_start', 'value']].copy()
    for c in ('date', 'realtime_start'):
        frame[c] = pd.to_datetime(frame[c], errors='raise').dt.normalize()
    frame['value'] = pd.to_numeric(frame.value, errors='coerce').replace([np.inf, -np.inf], np.nan)
    if frame[['date', 'realtime_start']].isna().any().any():
        raise ValueError('Missing observation/release dates')
    duplicates = frame.duplicated(['date', 'realtime_start'], keep=False)
    if duplicates.any():
        counts = frame[duplicates].groupby(['date', 'realtime_start']).value.nunique(dropna=False)
        if (counts > 1).any():
            raise ValueError('Conflicting duplicate ALFRED observation/release keys')
    return frame.drop_duplicates(['date', 'realtime_start']).sort_values(['date', 'realtime_start']).reset_index(drop=True)


class PaginatedALFRED:
    """Bounded requests with pagination and vintage-limit range splitting.

    FRED documents a 100,000 observation page limit and a 2,000-vintage
    JSON limit. fredapi's all-release method does not paginate either one.
    """
    def __init__(self, observation_start='2004-01-01', session=None, api_key=None,
                 realtime_start='2000-01-01', end=None):
        from dotenv import load_dotenv
        import requests
        load_dotenv(ROOT/'.env')
        self.api_key = api_key or os.getenv('FRED_API_KEY')
        self.session = session or requests.Session()
        self.observation_start = observation_start
        self.realtime_start = realtime_start
        self.end = end
        self.last_frame = None
        self.last_audit = {}

    def get_series_all_releases(self, series_id):
        end = pd.Timestamp(self.end).normalize() if self.end else pd.Timestamp.now().normalize()
        self.last_frame = None
        self.last_audit = {}
        pages = 0
        unavailable_ranges = []
        def fetch_range(start, finish):
            nonlocal pages
            records, offset, expected = [], 0, None
            while True:
                response = self._request('https://api.stlouisfed.org/fred/series/observations',
                    params={'series_id': series_id, 'api_key': self.api_key, 'file_type': 'json',
                            'realtime_start': str(start.date()), 'realtime_end': str(finish.date()),
                            'observation_start': self.observation_start, 'limit': 100000, 'offset': offset}, timeout=90)
                try:
                    body = response.json()
                except Exception:
                    raise ValueError('ALFRED invalid JSON response') from None
                if response.status_code == 400 and 'does not exist in ALFRED' in body.get('error_message', ''):
                    unavailable_ranges.append([str(start.date()), str(finish.date())])
                    return []
                if response.status_code == 400 and 'vintage dates' in body.get('error_message', ''):
                    if (finish-start).days < 2:
                        raise ValueError('ALFRED vintage limit cannot be split further')
                    middle = start + pd.Timedelta(days=(finish-start).days//2)
                    return fetch_range(start, middle) + fetch_range(middle+pd.Timedelta(days=1), finish)
                if response.status_code != 200:
                    raise ValueError(f'ALFRED HTTP {response.status_code}')
                pages += 1
                count = int(body['count'])
                if expected is not None and count != expected:
                    raise ValueError('ALFRED observation count changed during pagination')
                expected = count
                page = body['observations']
                if not page and offset < count:
                    raise ValueError('ALFRED pagination ended before declared count')
                records.extend(page)
                offset += len(page)
                if offset > count:
                    raise ValueError('ALFRED pagination exceeds declared count')
                if offset >= count:
                    return records
        records = fetch_range(pd.Timestamp(self.realtime_start), end)
        if not records:
            raise ValueError('No ALFRED releases in requested interval')
        self.last_frame = normalize_releases(pd.DataFrame(records))
        self.last_audit = {'api_pages': pages, 'raw_api_rows': len(records),
                           'observation_start': self.observation_start,
                           'realtime_start': self.realtime_start, 'realtime_end': str(end.date()),
                           'unavailable_realtime_ranges': unavailable_ranges,
                           'pagination_complete': True}
        return self.last_frame

    def _request(self, *args, **kwargs):
        try:
            return self.session.get(*args, **kwargs)
        except Exception:
            raise RuntimeError('ALFRED connection failure') from None


def cache_receipt(path, series_id=None, observation_start=None, end=None):
    path=Path(path);manifest=path.with_suffix('.manifest.json')
    if not manifest.exists():return {'status':'legacy_unverified','pagination_complete':False,'missing_values_preserved':False}
    receipt=json.loads(manifest.read_text())
    if receipt.get('sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Vintage cache hash mismatch')
    if series_id is not None and receipt.get('series_id') != series_id:
        raise ValueError('Vintage cache series identity mismatch')
    receipt=dict(receipt)
    receipt['status']='verified' if receipt.get('pagination_complete') and receipt.get('missing_values_preserved') else 'legacy_unverified'
    if observation_start and receipt.get('observation_start','9999') > observation_start:
        receipt['status']='insufficient_range'
    if end and receipt.get('realtime_end','0000') < end:
        receipt['status']='insufficient_range'
    return receipt


def read_cache(path, series_id=None, observation_start=None, end=None):
    path=Path(path)
    receipt=cache_receipt(path,series_id,observation_start,end)
    frame=pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path)
    frame=normalize_releases(frame)
    frame.attrs['vintage_receipt']=receipt
    if receipt['status']!='verified':
        warnings.warn(f'Vintage cache {path.name}: {receipt["status"]}; historical completeness is not established',RuntimeWarning,stacklevel=2)
    return frame


def asof_series(frame, cutoff):
    """Values that were publicly available strictly before `cutoff`.

    ALFRED stamps each vintage with the release date only, so a value stamped
    on `cutoff` itself may have become available intraday after the forecast
    was produced. Requiring both the release day and the observation month to
    precede the cutoff is the conservative choice used by the versioned
    calibration contracts.
    """
    cutoff = pd.Timestamp(cutoff).normalize()
    known = frame[(frame.realtime_start < cutoff) & (frame.date < cutoff)]
    known = known.sort_values(['date', 'realtime_start']).drop_duplicates('date', keep='last')
    return known.set_index('date')['value'].sort_index()


def write_cache(frame,path,series_id,audit=None):
    """Validate before replacement; hash-bound receipt makes torn pairs detectable."""
    path=Path(path);frame=normalize_releases(frame)
    if frame.empty:raise ValueError('No valid ALFRED releases; cache was not changed')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.stem+'-',suffix=path.suffix,dir=path.parent)
    os.close(fd);temporary=Path(name);manifest_tmp=temporary.with_suffix('.manifest.json')
    try:
        if path.suffix=='.parquet':frame.to_parquet(temporary,index=False)
        else:frame.to_csv(temporary,index=False)
        receipt=dict(audit or {})
        receipt.update(series_id=series_id,source='ALFRED release-event archive',rows=len(frame),
                       fetched_at=pd.Timestamp.now(tz='UTC').isoformat(),
                       missing_values_preserved=True,sha256=hashlib.sha256(temporary.read_bytes()).hexdigest())
        receipt.setdefault('pagination_complete',False)
        manifest_tmp.write_text(json.dumps(receipt,indent=2))
        os.replace(temporary,path);os.replace(manifest_tmp,path.with_suffix('.manifest.json'))
    finally:
        temporary.unlink(missing_ok=True);manifest_tmp.unlink(missing_ok=True)
    frame.attrs['vintage_receipt']=cache_receipt(path,series_id)
    return frame
