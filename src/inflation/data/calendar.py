"""Calendar-month features and a single verified CPI release schedule.

Schedule: https://www.bls.gov/schedule/news_release/cpi.htm (checked 2026-09-17).
Unknown release dates stay unknown; this is not a historical vintage database.
"""
import numpy as np
import pandas as pd

CALENDAR_POLICY = 'calendar_paths_v1'
CPI_RELEASES = {}
PCE_RELEASES = {}
RELEASE_TIMES = {}


def install_calendar_state(state):
    """Update shared dictionaries in place so report/recap imports stay current."""
    for kind, dates in [('cpi', CPI_RELEASES), ('pce', PCE_RELEASES)]:
        events=state['sources'][kind]['events']
        dates.clear()
        dates.update({month:eastern(stamp).strftime('%Y-%m-%d') for month,stamp in events.items()})
        RELEASE_TIMES[kind]=events.copy()



def month_start(value):
    value = pd.Timestamp(value)
    if value.tzinfo is not None:
        value = value.tz_convert('America/New_York').tz_localize(None)
    return value.to_period('M').to_timestamp()


def eastern(value):
    value = pd.Timestamp(value)
    return value.tz_localize('America/New_York') if value.tzinfo is None else value.tz_convert('America/New_York')


def release_at(month):
    day = CPI_RELEASES.get(month_start(month).strftime('%Y-%m'))
    if not day:
        return None
    stamp = RELEASE_TIMES.get('cpi', {}).get(month_start(month).strftime('%Y-%m'))
    if stamp and eastern(stamp).strftime('%Y-%m-%d') == day:
        return eastern(stamp)
    return eastern(day) + pd.Timedelta(hours=8, minutes=30)


def next_release_month(asof):
    candidates = [(release_at(m), month_start(m)) for m in CPI_RELEASES if release_at(m) > eastern(asof)]
    if not candidates:
        return None
    month = min(candidates)[1]
    current = month_start(asof)
    return month if current-pd.offsets.MonthBegin(1) <= month <= current else None


def monthly_frame(frame):
    if frame.empty:
        return frame.copy()
    result = frame.copy()
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_convert('America/New_York').tz_localize(None)
    result.index = index.to_period('M').to_timestamp()
    result.index.name = frame.index.name
    if not result.index.is_unique:
        raise ValueError('Multiple observations for the same calendar month')
    return result.sort_index().asfreq('MS')


def lookup(frame, column, required_month, history=None, carry=False, max_months=None):
    """Exact AR lookup; exogenous carries can only move backward in time.

    With `max_months`, a carried value older than that many months is rejected
    (status 'stale', value missing); provenance records the carry age either way.
    """
    required = month_start(required_month)
    provenance = dict(required_month=required.strftime('%Y-%m'), source_month=None, status='missing')
    if column in frame and required in frame.index and pd.notna(frame.loc[required,column]):
        provenance.update(source_month=required.strftime('%Y-%m'), status='observed')
        return float(frame.loc[required,column]), provenance
    if history is not None and required in history and pd.notna(history[required]):
        provenance.update(source_month=required.strftime('%Y-%m'), status='recursive')
        return float(history[required]), provenance
    if carry and column in frame:
        values = frame.loc[frame.index <= required,column].dropna()
        if not values.empty:
            age = (required.to_period('M') - values.index[-1].to_period('M')).n
            provenance.update(source_month=values.index[-1].strftime('%Y-%m'), carry_months=age)
            if max_months is not None and age > max_months:
                provenance['status'] = 'stale'
                return np.nan, provenance
            provenance['status'] = 'carried'
            return float(values.iloc[-1]), provenance
    return np.nan, provenance


def available_cpi(frame, columns, asof):
    """Mask known unreleased CPI months even if a later cache contains them.

    Unknown historical release dates are not invented. Other predictors still
    require archived retrieval vintages for a certified as-of replay (#28).
    """
    frame = monthly_frame(frame)
    if frame.empty:
        return frame
    current = month_start(asof)
    frame = frame.loc[:current].copy()
    for month in frame.index:
        publication = release_at(month)
        if month >= current or (publication is not None and publication > eastern(asof)):
            frame.loc[month, [c for c in columns if c in frame]] = np.nan
    return frame


from inflation.data.release_calendar import load_state
install_calendar_state(load_state())
