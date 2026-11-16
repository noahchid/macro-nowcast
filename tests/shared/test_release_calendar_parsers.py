from pathlib import Path

import pytest

from shared.release_calendar.parsers import (
    REGISTRY, parse_bea, parse_bls, parse_census, parse_fomc, parse_g17)

FX = Path(__file__).parent/'fixtures'/'calendar'


def fx(name): return (FX/name).read_text()


def triples(events): return {(e['release_id'], e['reference'], e['at']) for e in events}


def test_bea_next_year_january_pio_uses_header_year():
    events = parse_bea(fx('bea_next_year.html'))
    assert ('pio', '2026-12', '2027-01-28T08:30:00-05:00') in triples(events)
    assert ('gdp_advance', '2026Q4', '2027-01-28T08:30:00-05:00') in triples(events)
    assert ('gdp_second', '2026Q4', '2027-02-25T08:30:00-05:00') in triples(events)


def test_bea_next_year_ignores_non_header_year_strings():
    # Titles such as "4th Quarter and Year 2026" and "December and Annual 2026" are not headers.
    events = parse_bea(fx('bea_next_year.html'))
    assert all(e['at'].startswith('2027-') for e in events)
    assert ('trade', '2026-12', '2027-02-04T08:30:00-05:00') in triples(events)


def test_bea_current_page_release_ids():
    got = triples(parse_bea(fx('bea_current.html')))
    assert ('pio', '2026-10', '2026-11-25T08:30:00-05:00') in got
    assert ('gdp_second', '2026Q3', '2026-11-25T08:30:00-05:00') in got
    assert ('gdp_third', '2026Q3', '2026-12-23T08:30:00-05:00') in got
    assert ('trade', '2026-10', '2026-12-08T08:30:00-05:00') in got


def test_census_code_gives_timestamp():
    assert ('retail_sales', '2026-10', '2026-11-17T08:30:00-05:00') in triples(parse_census(fx('census_2026.html')))


def test_census_next_page_january_release_in_est():
    got = triples(parse_census(fx('census_next.html')))
    assert ('retail_sales', '2026-12', '2027-01-15T08:30:00-05:00') in got
    assert {r for r, _, _ in got} == {'retail_sales', 'durables', 'housing_starts'}


def test_g17_double_dates_and_na():
    events = parse_g17(fx('g17.html'))
    days = [e['at'][:10] for e in events]
    assert '2025-12-03' in days and '2025-12-23' in days      # double date yields both
    assert not any(d.startswith(('2025-10', '2025-11')) for d in days)   # NA skipped
    assert ('indpro', '2026-10', '2026-11-17T09:15:00-05:00') in triples(events)
    assert len({(e['release_id'], e['reference']) for e in events}) == len(events)


def test_fomc_decision_days_exclude_strategy_meeting():
    events = parse_fomc(fx('fomc.html'))
    days = [e['at'][:10] for e in events]
    assert '2026-12-09' in days and all('Strategy' not in e['reference'] for e in events)
    assert '2027-10-27' not in days and days[-1] == '2027-11-17'
    assert ('fomc', '2026-12', '2026-12-09T14:00:00-05:00') in triples(events)


def test_bls_empsit_rows():
    events = parse_bls(fx('bls_empsit.html'), 'empsit')
    assert ('empsit', '2026-10', '2026-12-04T08:30:00-05:00') in triples(events)
    assert ('empsit', '2026-09', '2026-11-06T08:30:00-05:00') in triples(events)
    assert {e['source'] for e in events} == {'bls_empsit'}


def test_bls_rejects_unknown_release_id():
    with pytest.raises(ValueError): parse_bls(fx('bls_empsit.html'), 'cpi')


PARSERS = [lambda h: parse_bls(h, 'empsit'), parse_bea, parse_census, parse_g17, parse_fomc]


@pytest.mark.parametrize('parser', PARSERS)
@pytest.mark.parametrize('html', ['', '<html>Access denied</html>'])
def test_parsers_reject_empty_or_access_denied(parser, html):
    with pytest.raises(ValueError): parser(html)


def test_g17_date_outside_listed_month_rejected():
    with pytest.raises(ValueError):
        parse_g17('December 2026  16-November-2026')


def test_census_visible_text_beats_wrong_a_code():
    events = parse_census(fx('census_2026.html'))
    assert ('durables', '2026-02', '2026-04-07T08:30:00-04:00') in triples(events)
    assert events.skipped == []


def test_census_text_disagreeing_with_sort_key_is_skipped_and_reported():
    html = fx('census_2026.html').replace('sorttable_customkey="202601140830">January 14, 2026',
                                          'sorttable_customkey="202601140830">January 15, 2026', 1)
    events = parse_census(html)
    assert ('retail_sales', '2025-11', '2026-01-14T08:30:00-05:00') not in triples(events)
    assert [(s['name'][:7], s['date'], s['reason']) for s in events.skipped] == [
        ('Advance', 'January 15, 2026', 'text disagrees with sort key')]


def test_census_suspended_row_is_skipped_not_fatal():
    html = fx('census_2026.html').replace('November 17, 2026', 'Suspended', 1)
    events = parse_census(html)
    assert not any(e['release_id'] == 'retail_sales' and e['reference'] == '2026-10' for e in events)
    assert len(events) > 30
    assert [(s['name'][:20], s['date']) for s in events.skipped] == [('Advance Monthly Sale', 'Suspended')]


def test_registry_wrappers_accept_second_argument():
    assert REGISTRY['parse_g17'](fx('g17.html'), 'g17') == parse_g17(fx('g17.html'))
    assert REGISTRY['parse_bls'](fx('bls_empsit.html'), 'empsit')
