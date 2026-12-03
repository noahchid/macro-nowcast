import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import requests

from shared.release_calendar.nasdaq import fetch_week, load_release_list, match_rows, parse_value

# Synthetic pages: real Nasdaq layout and event names, made-up numbers.
FIXTURES = Path(__file__).parent/'fixtures'/'calendar'/'synthetic_nasdaq'
LIST = load_release_list()
NOON = pd.Timestamp('2026-11-14 12:00', tz='America/New_York')


class Resp:
    def __init__(self, payload=None, status=200):
        self.payload, self.status_code = payload, status
    def raise_for_status(self):
        if self.status_code >= 400: raise requests.HTTPError(f'HTTP {self.status_code}', response=self)
    def json(self):
        if isinstance(self.payload, Exception): raise self.payload
        return self.payload


def recorder(asked, status=200):
    def get(url, timeout=None, headers=None):
        asked.append(url.rsplit('date=', 1)[1])
        recorder.headers = headers
        return Resp({'data': {'rows': [{'gmt': '08:30', 'country': 'United States', 'eventName': 'CPI',
                                        'actual': ' ', 'consensus': '0.3%', 'previous': '0.6%'}]}}, status)
    return get


def test_week_fetch_queries_shifted_dates(tmp_path):
    asked = []
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder(asked), asof=NOON)
    assert asked == ['2026-11-10', '2026-11-11', '2026-11-12', '2026-11-13', '2026-11-14']
    assert error is None
    assert sorted(r['et_date'] for r in rows) == ['2026-11-09', '2026-11-10', '2026-11-11', '2026-11-12', '2026-11-13']
    assert recorder.headers['Accept'] == 'application/json'
    assert recorder.headers['User-Agent'] == 'macro-nowcast-calendar/1.0'


def test_cpi_listed_under_next_day_maps_to_release_day():
    rows, _ = fetch_week(date(2026, 11, 9), fetch=False, cache_dir=FIXTURES)
    cpi = match_rows(rows, LIST)['cpi']
    assert cpi['et_date'] == '2026-11-10' and cpi['time'] == '08:30'
    assert (cpi['actual'], cpi['consensus'], cpi['previous']) == ('0.5%', '0.2%', '0.4%')
    assert match_rows(rows, LIST)['claims']['et_date'] == '2026-11-12'


def test_next_week_fixture_has_consensus_and_blank_actual():
    rows, _ = fetch_week(date(2026, 11, 16), fetch=False, cache_dir=FIXTURES)
    retail = match_rows(rows, LIST)['retail_sales']
    assert retail['et_date'] == '2026-11-17'
    assert retail['actual'] is None and retail['consensus'] == '0.3%' and retail['previous'] == '0.6%'


def test_exact_names_only():
    release_list = load_release_list()
    rows = [{'name': n, 'et_date': '2026-11-10', 'time': '08:30', 'actual': '0.1%', 'consensus': None, 'previous': None}
            for n in ('Cleveland CPI', 'Core CPI Index', 'CPI Index, s.a', 'Core CPI')]
    matched = match_rows(rows, release_list)
    assert 'cpi' not in matched
    assert matched['core_cpi']['name'] == 'Core CPI'


def test_duplicate_names_pick_the_row_in_the_entry_format():
    rows = [{'name': 'Housing Starts', 'et_date': '2026-11-18', 'time': '08:30', 'actual': None, 'consensus': None, 'previous': '-5.2%'},
            {'name': 'Housing Starts', 'et_date': '2026-11-18', 'time': '08:30', 'actual': None, 'consensus': '1.250M', 'previous': '1.221M'}]
    assert match_rows(rows, LIST)['housing_starts']['previous'] == '1.221M'


def test_parse_value_units():
    assert parse_value('0.4%') == 0.4
    assert parse_value('1,697K') == 1697
    assert parse_value('3.75M') == 3.75
    assert parse_value('-404.0B') == -404.0
    assert parse_value('2.895T') == 2.895
    assert parse_value(' ') is None and parse_value('&nbsp;') is None and parse_value(None) is None
    assert parse_value('n/a') is None


def test_blank_strings_become_none():
    rows, _ = fetch_week(date(2026, 11, 16), fetch=False, cache_dir=FIXTURES)
    assert all(r['actual'] is None for r in rows if r['name'] == 'Retail Sales')


def test_release_list_shape():
    ids = [e['id'] for e in LIST]
    assert len(ids) == len(set(ids))
    for e in LIST:
        assert e['format'] in {'pct', 'k', 'm', 'index', 'rate_range'}
        assert e['date_source'] in {'official', 'nasdaq'}
        assert e['nowcast'] in {None, 'inflation_headline', 'inflation_core', 'labor_payrolls', 'labor_unemployment',
                                'labor_claims', 'gdp', 'fed'}
        assert isinstance(e['nasdaq_names'], list) and e['nasdaq_names']
        assert (e['official'] is None) == (e['date_source'] == 'nasdaq')
    by = {e['id']: e for e in LIST}
    assert by['cpi']['label'] == 'CPI, m/m' and by['cpi']['nowcast'] == 'inflation_headline'
    assert by['core_cpi']['label'] == 'Core CPI, m/m' and by['core_cpi']['official'] == 'cpi'
    assert by['payrolls']['official'] == by['unemployment']['official'] == 'empsit'


def test_nasdaq_403_returns_error_not_raise(tmp_path):
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder([], status=403), asof=NOON)
    assert rows == [] and '403' in error


def test_bad_json_and_exceptions_return_error(tmp_path):
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, asof=NOON,
                             get=lambda *a, **k: Resp(ValueError('bad json')))
    assert rows == [] and error
    def boom(*a, **k): raise requests.ConnectionError('down')
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=boom, asof=NOON)
    assert rows == [] and 'down' in error
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, asof=NOON, get=lambda *a, **k: Resp({'nope': 1}))
    assert rows == [] and error


def test_partial_failure_keeps_rows_so_far(tmp_path):
    n = []
    def get(url, timeout=None, headers=None):
        n.append(url)
        return recorder([])(url) if len(n) <= 2 else Resp(status=500)
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=get, asof=NOON)
    assert len(rows) == 2 and '500' in error


def test_cache_throttles_to_once_per_et_day(tmp_path):
    asked = []
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder(asked), asof=NOON)
    assert len(asked) == 5
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder(asked), asof=NOON + pd.Timedelta(hours=5))
    assert len(asked) == 5
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder(asked), asof=NOON + pd.Timedelta(hours=25))
    assert len(asked) == 10


def test_earlier_start_than_yesterday_still_fetches_today(tmp_path):
    # CI start times drift (14:19-18:33 ET): a run that starts earlier than yesterday's must
    # still fetch, or the same-day actuals never appear.
    asked = []
    yesterday = pd.Timestamp('2026-11-16 18:33', tz='America/New_York')
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder(asked), asof=yesterday)
    assert len(asked) == 5
    asked.clear()
    today = pd.Timestamp('2026-11-17 14:19', tz='America/New_York')
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder(asked), asof=today)
    assert asked == ['2026-11-17', '2026-11-18', '2026-11-19', '2026-11-20', '2026-11-21']
    asked.clear()
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder(asked), asof=today + pd.Timedelta(hours=4))
    assert asked == []                                  # second run the same ET day: no refetch


def test_past_query_dates_never_refetched_once_final(tmp_path):
    asked = []
    asof = pd.Timestamp('2026-11-13 10:00', tz='America/New_York')
    fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder(asked), asof=asof)
    assert len(asked) == 5
    asked.clear()
    later = asof + pd.Timedelta(days=3)
    fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder(asked), asof=later)
    assert asked == ['2026-11-14']   # only the query date after the cache was written is stale


def test_past_cache_written_before_the_event_day_is_refetched(tmp_path):
    asked = []
    early = pd.Timestamp('2026-11-09 10:00', tz='America/New_York')   # query 11-12 holds the 11-11 event
    fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder(asked), asof=early)
    asked.clear()
    later = pd.Timestamp('2026-11-20 10:00', tz='America/New_York')
    fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder(asked), asof=later)
    assert asked == ['2026-11-10', '2026-11-11', '2026-11-12', '2026-11-13', '2026-11-14']


def test_no_fetch_makes_no_requests_and_writes_nothing(tmp_path):
    def get(*a, **k): raise AssertionError('network used')
    rows, error = fetch_week(date(2026, 11, 9), fetch=False, cache_dir=tmp_path, get=get)
    assert rows == [] and error is None and list(tmp_path.iterdir()) == []


def test_corrupt_cache_file_is_refetched(tmp_path):
    (tmp_path/'nasdaq_2026-11-10.json').write_text('{not json')
    asked = []
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder(asked), asof=NOON)
    assert error is None and '2026-11-10' in asked


def test_parse_value_dollar_prefix():
    assert parse_value('$-59.6B') == -59.6 and parse_value('-$59.6B') == -59.6 and parse_value('$1.5B') == 1.5


def test_failed_fetch_keeps_stale_cache_and_stops_requests(tmp_path):
    old = pd.Timestamp('2026-11-12 09:00', tz='America/New_York')   # not final, older than 24h at NOON
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder([]), asof=old - pd.Timedelta(days=5))
    asked = []
    def get(url, timeout=None, headers=None):
        asked.append(url.rsplit('date=', 1)[1])
        return Resp(status=403)
    now = pd.Timestamp('2026-11-16 12:00', tz='America/New_York')
    rows, error = fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=get, asof=now)
    assert asked == ['2026-11-17'] and '403' in error
    assert sorted(r['et_date'] for r in rows) == ['2026-11-16', '2026-11-17', '2026-11-18', '2026-11-19', '2026-11-20']


def test_failure_on_second_date_keeps_all_five_cached_dates(tmp_path):
    fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=recorder([]), asof=pd.Timestamp('2026-11-08 09:00', tz='America/New_York'))
    asked = []
    def get(url, timeout=None, headers=None):
        asked.append(url.rsplit('date=', 1)[1])
        return recorder([])(url) if len(asked) == 1 else Resp(status=403)
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=get, asof=NOON)
    assert asked == ['2026-11-10', '2026-11-11'] and '403' in error
    assert len(rows) == 5


def test_pct_duplicate_pick_does_not_depend_on_order():
    rows, _ = fetch_week(date(2026, 11, 16), fetch=False, cache_dir=FIXTURES)
    for ordered in (rows, rows[::-1]):
        matched = match_rows(ordered, LIST)
        assert matched['retail_sales']['consensus'] == '0.3%' and matched['retail_sales']['previous'] == '0.6%'
        assert matched['indpro']['consensus'] == '0.2%' and matched['indpro']['previous'] == '0.5%'


def test_parse_value_double_sign_is_none():
    assert parse_value('--5') is None and parse_value('-$-5') is None and parse_value('-5%') == -5.0


NO_RECORD = {'data': None, 'message': None,
             'status': {'rCode': 200, 'bCodeMessage': [
                 {'code': 1002, 'errorMessage': 'Economic Events Calendar: No record found.'}]}}


def test_no_record_day_is_an_empty_day_not_a_failure(tmp_path):
    """Live 2026-11-16: Nasdaq answered 'No record found' (HTTP 200, data null) for Tue-Fri.
    That day is skipped, the rest of the week is still fetched, and the notice names the gap."""
    asked = []
    def get(url, timeout=None, headers=None):
        day = url.rsplit('date=', 1)[1]
        return Resp(NO_RECORD) if day == '2026-11-11' else recorder(asked)(url)
    rows, error = fetch_week(date(2026, 11, 9), cache_dir=tmp_path, get=get, asof=NOON)
    assert asked == ['2026-11-10', '2026-11-12', '2026-11-13', '2026-11-14']     # no stop after the gap
    assert len(rows) == 4
    assert error == 'Nasdaq had no listings for Tue Nov 10' and 'unavailable' not in error
    assert not (tmp_path/'nasdaq_2026-11-11.json').exists()                        # not cached: retried next run


def test_no_record_keeps_an_earlier_cached_listing_and_is_retried(tmp_path):
    early = pd.Timestamp('2026-11-15 12:00', tz='America/New_York')
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=recorder([]), asof=early)
    asked = []
    def get(url, timeout=None, headers=None):
        asked.append(url.rsplit('date=', 1)[1])
        return Resp(NO_RECORD)
    rows, error = fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=get, asof=NOON + pd.Timedelta(days=2))
    assert len(asked) == 5 and len(rows) == 5 and error is None                    # cached listings still shown
    asked.clear()
    fetch_week(date(2026, 11, 16), cache_dir=tmp_path, get=get, asof=NOON + pd.Timedelta(days=2, hours=3))
    assert len(asked) == 5                                                          # cache untouched, so retried


def test_several_no_record_days_listed_in_one_notice(tmp_path):
    rows, error = fetch_week(date(2026, 11, 16), cache_dir=tmp_path, asof=NOON,
                             get=lambda *a, **k: Resp(NO_RECORD))
    assert rows == [] and error == 'Nasdaq had no listings for Mon Nov 16 to Fri Nov 20'
