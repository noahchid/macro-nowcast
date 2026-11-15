"""Agency schedule parsers: each returns ``list[Event]`` or raises ``ValueError``.

Public parsers keep their natural signatures. ``REGISTRY`` wraps them for
``refresh_store``, which always calls ``parser(html, release_id_or_key)``.
"""
from datetime import datetime
from html.parser import HTMLParser
import re

import pandas as pd

from inflation.data.release_calendar import TableRows, eastern, parse_schedule


def _event(release_id, reference, stamp, source):
    return {'release_id': release_id, 'reference': reference,
            'at': eastern(stamp).isoformat(), 'source': source}


def _month(text):
    return pd.Timestamp(datetime.strptime(text, '%B %Y')).strftime('%Y-%m')


def _nonempty(events, what):
    if not events: raise ValueError(f'No {what} events parsed')
    return events


def parse_bls(html, release_id):
    """BLS release pages share the CPI layout: reference month, date, time."""
    if release_id not in {'ppi', 'empsit', 'jolts'}: raise ValueError('Unknown BLS release')
    events = parse_schedule(html, 'cpi')
    return [_event(release_id, month, stamp, f'bls_{release_id}') for month, stamp in sorted(events.items())]


_BEA_TITLES = [
    (r'GDP \(Advance Estimate\).*?(\d)(?:st|nd|rd|th) Quarter(?: and Year)? (\d{4})', 'gdp_advance', 'q'),
    (r'GDP \(Second Estimate\).*?(\d)(?:st|nd|rd|th) Quarter(?: and Year)? (\d{4})', 'gdp_second', 'q'),
    (r'GDP \(Third Estimate\).*?(\d)(?:st|nd|rd|th) Quarter(?: and Year)? (\d{4})', 'gdp_third', 'q'),
    (r'Personal Income and Outlays, ([A-Za-z]+ \d{4})', 'pio', 'm'),
    (r'U\.S\. International Trade in Goods and Services, ([A-Za-z]+)(?: and Annual)? (\d{4})', 'trade', 'm2'),
]


def parse_bea(html):
    """Rows under a 'Year YYYY' header; the year comes from the header only."""
    table = TableRows(); table.feed(html)
    year, events = None, {}
    for cells in table.rows:
        if cells and re.fullmatch(r'Year \d{4}', cells[0]): year = int(cells[0][-4:]); continue
        if len(cells) < 3: continue
        title = cells[2]
        for pattern, release_id, kind in _BEA_TITLES:
            match = re.fullmatch(pattern, title)
            if not match: continue
            if year is None: raise ValueError('BEA schedule year missing')
            if kind == 'q': reference = f'{match[2]}Q{match[1]}'
            elif kind == 'm': reference = _month(match[1])
            else: reference = _month(f'{match[1]} {match[2]}')
            stamp = pd.Timestamp(datetime.strptime(f'{year} {cells[0]}', '%Y %B %d %I:%M %p'))
            if stamp.year != year: raise ValueError('BEA date outside its year header')
            events[(release_id, reference)] = _event(release_id, reference, stamp, 'bea')
            break
    return _nonempty(sorted(events.values(), key=lambda e: e['at']), 'BEA')


_CENSUS = [('Advance Monthly Sales for Retail and Food Services', 'retail_sales'),
           ('Advance Report on Durable Goods', 'durables'),
           ('New Residential Construction', 'housing_starts')]


class Events(list):
    """A list of events that also carries rows a parser skipped (``.skipped``)."""
    skipped: list


class _KeyedRows(TableRows):
    """TableRows that also records each row's ``sorttable_customkey`` (``keys``, parallel to rows)."""
    def __init__(self):
        super().__init__(); self.keys = []; self._key = None
    def handle_starttag(self, tag, attrs):
        if tag == 'tr': self._key = None
        if tag == 'td' and self._key is None: self._key = dict(attrs).get('sorttable_customkey')
        super().handle_starttag(tag, attrs)
    def handle_endtag(self, tag):
        count = len(self.rows)
        super().handle_endtag(tag)
        if len(self.rows) > count: self.keys.append(self._key)


def parse_census(html):
    """Name, date, time, period covered, then hidden A<yyyymmddhhmm> and A<yyyymm> cells.

    The visible date and time are authoritative and must agree with the row's
    ``sorttable_customkey``; the A-code is only a cross-check (it is wrong on at
    least one live row). Rows whose date does not parse (e.g. "Suspended") or whose
    text disagrees with the sort key are skipped and listed in ``.skipped``.
    """
    table = _KeyedRows(); table.feed(html)
    events, skipped = {}, []
    for cells, sort_key in zip(table.rows, table.keys):
        if len(cells) < 4: continue
        release_id = next((rid for prefix, rid in _CENSUS if cells[0].startswith(prefix)), None)
        if release_id is None: continue
        row = {'name': cells[0], 'date': cells[1], 'time': cells[2], 'period': cells[3]}
        try:
            stamp = pd.Timestamp(datetime.strptime(f'{cells[1]} {cells[2]}', '%B %d, %Y %I:%M %p'))
            reference = _month(cells[3])
        except ValueError:
            skipped.append({**row, 'reason': 'date, time or period not parseable'}); continue
        if sort_key and sort_key != stamp.strftime('%Y%m%d%H%M'):
            skipped.append({**row, 'reason': 'text disagrees with sort key'}); continue
        events[(release_id, reference)] = _event(release_id, reference, stamp, 'census')
    result = Events(_nonempty(sorted(events.values(), key=lambda e: e['at']), 'Census'))
    result.skipped = skipped
    return result


def parse_g17(html):
    """'<Month YYYY>  DD-Month-YYYY[ and DD-Month-YYYY]' lines at 09:15 ET; NA is skipped.

    The listed month is the release month; the reference is the prior month. A
    month with two dates references each by its full release date instead.
    """
    events = []
    for label, rest in re.findall(r'^([A-Z][a-z]+ \d{4})[ \t]+(\S.*)$', html, flags=re.M):
        if rest.strip() == 'NA': continue
        dates = re.findall(r'\d{2}-[A-Za-z]+-\d{4}', rest)
        if not dates: continue
        for text in dates:
            day = pd.Timestamp(datetime.strptime(text, '%d-%B-%Y'))
            if day.strftime('%Y-%m') != _month(label): raise ValueError('G.17 date outside its listed month')
            reference = (day - pd.DateOffset(months=1)).strftime('%Y-%m') if len(dates) == 1 else day.strftime('%Y-%m-%d')
            events.append(_event('indpro', reference, day + pd.Timedelta(hours=9, minutes=15), 'g17'))
    return _nonempty(sorted(events, key=lambda e: e['at']), 'G.17')


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(); self.parts = []
    def handle_data(self, data): self.parts.append(data)


def _text(fragment):
    parser = _Text(); parser.feed(fragment)
    return ' '.join(' '.join(parser.parts).split())


def parse_fomc(html):
    """Decision day = last day of each regular meeting, 14:00 ET; strategy meetings excluded."""
    events, year = [], None
    pieces = re.split(r'(<h4><a id="\d+">\d{4} FOMC Meetings</a>|<div class="[^"]*fomc-meeting__month)', html)
    for piece in pieces:
        header = re.search(r'(\d{4}) FOMC Meetings', piece)
        if header and piece.startswith('<h4>'): year = int(header[1]); continue
        month = re.search(r'<strong>([A-Za-z/]+)</strong>', piece)
        date = re.search(r'fomc-meeting__date[^>]*>\s*([^<]*?)\s*<', piece)
        if not month or not date or year is None: continue
        minutes = re.search(r'fomc-meeting__minutes">(.*?)</div>', piece, flags=re.S)
        if 'Strategy Meeting' in _text(minutes[1] if minutes else ''): continue
        days = re.fullmatch(r'(\d{1,2})(?:-(\d{1,2}))?\*?', date[1])
        if not days: continue                      # e.g. '22 (notation vote)'
        names = month[1].split('/'); end_month = names[-1]
        end = int(days[2] or days[1])
        short = {m[:3]: m for m in ['January', 'February', 'March', 'April', 'May', 'June', 'July',
                                    'August', 'September', 'October', 'November', 'December']}
        end_month = short.get(end_month[:3])
        if end_month is None: raise ValueError('FOMC month unrecognised')
        day = pd.Timestamp(datetime.strptime(f'{year} {end_month} {end}', '%Y %B %d'))
        if day.year != year: raise ValueError('FOMC date outside its year header')
        events.append(_event('fomc', day.strftime('%Y-%m'), day + pd.Timedelta(hours=14), 'fomc'))
    return _nonempty(sorted(events, key=lambda e: e['at']), 'FOMC')


REGISTRY = {
    'parse_bls': parse_bls,
    'parse_bea': lambda html, _key=None: parse_bea(html),
    'parse_census': lambda html, _key=None: parse_census(html),
    'parse_g17': lambda html, _key=None: parse_g17(html),
    'parse_fomc': lambda html, _key=None: parse_fomc(html),
}
