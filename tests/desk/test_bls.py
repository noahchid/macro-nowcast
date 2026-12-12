import json
import os
import time
from pathlib import Path

import pandas as pd
import pytest

from desk import bls
from desk.bls import BLSError, fetch_series, is_core, load_catalog, load_weights

FIX = Path(__file__).parent / 'fixtures'
SAMPLE = (FIX / 'bls_api_sample.json').read_text()
CU = (FIX / 'cu_item_sample.tsv').read_text()
RI = (FIX / 'ri_sample.html').read_text()


def echo(payload, messages=()):
    """A BLS response with one entry per requested id: the sample's series where it has one, else empty."""
    sample = {s['seriesID']: s for s in json.loads(SAMPLE)['Results']['series']}
    return {'status': 'REQUEST_SUCCEEDED', 'message': list(messages), 'Results': {'series': [
        sample.get(sid, {'seriesID': sid, 'data': []}) for sid in payload['seriesid']]}}


def text_get(url):
    if url == bls.CATALOG_URL:
        return CU
    if url == bls.RI_URL.format(year=2026):
        raise BLSError('404')
    if url == bls.RI_URL.format(year=2025):
        return RI
    raise AssertionError(url)


def test_fetch_series_chunks_and_parses(tmp_path, monkeypatch):
    monkeypatch.setenv('BLS_API_KEY', 'k')
    calls = []

    def get(url, payload):
        calls.append(payload)
        return echo(payload)

    out = fetch_series(['CUSR0000SA0'] + [f'CUSR0000S{i:03d}' for i in range(119)], start_year=2021, end_year=2026, get=get, cache_dir=tmp_path)
    assert [len(c['seriesid']) for c in calls] == [50, 50, 20]
    s = out['CUSR0000SA0']
    assert s.index[-1] == pd.Timestamp('2026-10-01')
    assert pd.Timestamp('2025-12-01') in s.index and len(s) == 3  # M13 dropped
    assert 'CUUR0000SEEE04' not in out  # empty series dropped


def test_fetch_series_splits_wide_year_range(tmp_path):
    years = []

    def get(url, payload):
        years.append((payload['startyear'], payload['endyear']))
        return json.loads(SAMPLE)

    fetch_series(['CUSR0000SA0'], start_year=2000, end_year=2026, get=get, cache_dir=tmp_path)
    assert years == [('2000', '2019'), ('2020', '2026')]


def test_registration_key_optional(tmp_path, monkeypatch):
    seen = []
    get = lambda u, p: seen.append(p) or echo(p)
    monkeypatch.delenv('BLS_API_KEY', raising=False)
    fetch_series(['A'], start_year=2025, end_year=2026, get=get, cache_dir=tmp_path / 'a')
    monkeypatch.setenv('BLS_API_KEY', 'k')
    fetch_series(['A'], start_year=2025, end_year=2026, get=get, cache_dir=tmp_path / 'b')
    assert 'registrationkey' not in seen[0] and seen[1]['registrationkey'] == 'k'


def test_fetch_series_uses_fresh_cache_and_expires(tmp_path):
    n = []
    get = lambda u, p: n.append(1) or json.loads(SAMPLE)
    kw = dict(start_year=2025, end_year=2026, get=get, cache_dir=tmp_path)
    fetch_series(['CUSR0000SA0'], **kw)
    out = fetch_series(['CUSR0000SA0'], **kw)
    assert len(n) == 1 and len(out['CUSR0000SA0']) == 3
    old = time.time() - 7 * 3600
    for p in tmp_path.glob('*.json'):
        os.utime(p, (old, old))
    fetch_series(['CUSR0000SA0'], **kw)
    assert len(n) == 2


def test_fetch_series_raises_on_not_processed(tmp_path):
    get = lambda u, p: {'status': 'REQUEST_NOT_PROCESSED', 'message': ['daily threshold'], 'Results': {}}
    with pytest.raises(BLSError, match='daily threshold'):
        fetch_series(['A'], start_year=2025, end_year=2026, get=get, cache_dir=tmp_path)


def test_catalog_parents_leaves_and_weights(tmp_path):
    cat = load_catalog(get=text_get, cache_dir=tmp_path, year=2026)
    by = {c['code']: c for c in cat}
    assert set(by) == {'SA0', 'SAF', 'SAF11', 'SEFJ01', 'SA0E', 'SETB01', 'SS47014', 'SAE', 'SEEE04'}
    assert by['SAF11']['parent'] == 'SAF' and by['SA0E']['parent'] == 'SA0'
    assert by['SS47014']['ancestors'] == ['SETB01', 'SA0E', 'SA0']
    assert by['SS47014']['is_leaf'] and not by['SAF']['is_leaf']
    assert by['SETB01']['weight'] == 3.2 and by['SAE']['weight'] == 5.5  # fell back to 2025
    assert by['SEEE04']['weight'] is None


def test_load_weights_falls_back_and_raises(tmp_path):
    w = load_weights(2026, get=text_get, cache_dir=tmp_path)
    assert w['food at home'] == 8.0 and 'footnote' not in w
    with pytest.raises(BLSError):
        load_weights(2026, get=lambda u: (_ for _ in ()).throw(BLSError('x')), cache_dir=tmp_path / 'z')


def test_is_core_excludes_food_energy_descendants(tmp_path):
    by = {c['code']: c for c in load_catalog(get=text_get, cache_dir=tmp_path, year=2026)}
    assert not is_core(by['SS47014'])   # gasoline under SETB01
    assert not is_core(by['SEFJ01'])    # under SAF
    assert not is_core(by['SETB01'])
    assert is_core(by['SEEE04'])


def test_user_agent_comes_from_env(monkeypatch):
    monkeypatch.delenv('BLS_CONTACT_EMAIL', raising=False)
    assert '@' not in bls.default_user_agent()
    monkeypatch.setenv('BLS_CONTACT_EMAIL', 'x@example.com')
    assert 'x@example.com' in bls.default_user_agent()


def test_catalog_degrades_when_weights_unavailable(tmp_path):
    def get(url):
        if url == bls.CATALOG_URL:
            return CU
        raise BLSError('down')

    cat = load_catalog(get=get, cache_dir=tmp_path, year=2026)
    assert len(cat) == 9 and all(c['weight'] is None for c in cat)


def test_rejected_key_retries_unauthenticated(tmp_path, monkeypatch):
    monkeypatch.setenv('BLS_API_KEY', 'bad')
    seen = []

    def get(url, payload):
        seen.append('registrationkey' in payload)
        if 'registrationkey' in payload:
            return {'status': 'REQUEST_NOT_PROCESSED', 'message': ['The key provided by the User is invalid.'], 'Results': {}}
        return json.loads(SAMPLE)

    out = fetch_series(['CUSR0000SA0'], start_year=2025, end_year=2026, get=get, cache_dir=tmp_path)
    assert seen == [True, False] and 'CUSR0000SA0' in out


def test_garbage_catalog_and_empty_ri_not_cached(tmp_path):
    with pytest.raises(BLSError):
        load_catalog(get=lambda u: '<html>Service unavailable</html>', cache_dir=tmp_path, year=2026)
    assert not (tmp_path / 'cu_item.tsv').exists()
    with pytest.raises(BLSError):
        load_weights(2026, get=lambda u: '<html><body>not yet</body></html>', cache_dir=tmp_path)
    assert not list(tmp_path.glob('ri_*.html'))


def test_max_age_zero_always_refetches(tmp_path):
    from datetime import timedelta
    n = []
    get = lambda u, p: n.append(1) or json.loads(SAMPLE)
    kw = dict(start_year=2025, end_year=2026, get=get, cache_dir=tmp_path, max_age=timedelta(0))
    fetch_series(['CUSR0000SA0'], **kw)
    fetch_series(['CUSR0000SA0'], **kw)
    assert len(n) == 2


def test_unauthenticated_requests_use_the_25_series_limit(tmp_path, monkeypatch):
    monkeypatch.delenv('BLS_API_KEY', raising=False)
    sizes = []
    get = lambda u, p: sizes.append(len(p['seriesid'])) or echo(p)
    fetch_series([f'CUSR0000S{i:03d}' for i in range(60)], start_year=2025, end_year=2026, get=get,
                 cache_dir=tmp_path)
    assert sizes == [25, 25, 10]


def test_rejected_key_resplits_the_chunk_for_the_unauthenticated_retry(tmp_path, monkeypatch):
    monkeypatch.setenv('BLS_API_KEY', 'bad')
    seen = []

    def get(url, payload):
        seen.append(('registrationkey' in payload, len(payload['seriesid'])))
        if 'registrationkey' in payload:
            return {'status': 'REQUEST_NOT_PROCESSED', 'message': ['The key provided by the User is invalid.'],
                    'Results': {}}
        return echo(payload)

    fetch_series([f'CUSR0000S{i:03d}' for i in range(60)], start_year=2025, end_year=2026, get=get,
                 cache_dir=tmp_path)
    assert seen == [(True, 50), (False, 25), (False, 25), (False, 10)]


@pytest.mark.parametrize('message', [
    'Requested Series list has been reduced to the system-allowed limit of 25 series.',
    'Year range has been reduced to the system-allowed limit of 10 years.',
    'You have reached the daily threshold for unregistered users.'])
def test_truncation_or_threshold_message_is_an_error_even_when_succeeded(tmp_path, monkeypatch, message):
    monkeypatch.delenv('BLS_API_KEY', raising=False)
    get = lambda u, p: echo({'seriesid': p['seriesid'][:1]}, [message])
    with pytest.raises(BLSError):
        fetch_series(['CUSR0000SA0', 'CUSR0000SAF'], start_year=2025, end_year=2026, get=get, cache_dir=tmp_path)
    assert not list(tmp_path.glob('*.json'))


def test_missing_series_is_an_error_unless_bls_reports_it_not_found(tmp_path, monkeypatch):
    monkeypatch.delenv('BLS_API_KEY', raising=False)
    ids = ['CUSR0000SA0', 'CUSR0000SXYZ']
    with pytest.raises(BLSError):
        fetch_series(ids, start_year=2025, end_year=2026, get=lambda u, p: echo({'seriesid': ['CUSR0000SA0']}),
                     cache_dir=tmp_path / 'a')
    get = lambda u, p: echo({'seriesid': ['CUSR0000SA0']}, ['Series does not exist for Series CUSR0000SXYZ'])
    out = fetch_series(ids, start_year=2025, end_year=2026, get=get, cache_dir=tmp_path / 'b')
    assert 'CUSR0000SA0' in out and 'CUSR0000SXYZ' not in out
    get = lambda u, p: echo({'seriesid': ['CUSR0000SA0']}, ['No Data Available for Series CUSR0000SXYZ Year: 2025'])
    assert 'CUSR0000SA0' in fetch_series(ids, start_year=2025, end_year=2026, get=get, cache_dir=tmp_path / 'c')
    # a not-found message for a longer id that merely starts with the missing one does not excuse it
    get = lambda u, p: echo({'seriesid': ['CUSR0000SXYZ']}, ['Series does not exist for Series CUSR0000SA0L1E'])
    with pytest.raises(BLSError):
        fetch_series(ids, start_year=2025, end_year=2026, get=get, cache_dir=tmp_path / 'd')
