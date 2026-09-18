"""Calendar-month features and a single verified CPI release schedule.

Schedule: https://www.bls.gov/schedule/news_release/cpi.htm (checked 2026-09-17).
Unknown release dates stay unknown; this is not a historical vintage database.
"""
import numpy as np
import pandas as pd

CALENDAR_POLICY = 'calendar_paths_v1'
CPI_RELEASES = {
    '2025-11':'2025-12-18', '2025-12':'2026-01-13', '2026-01':'2026-02-13',
    '2026-02':'2026-03-11', '2026-03':'2026-04-10', '2026-04':'2026-05-12',
    '2026-05':'2026-06-10', '2026-06':'2026-07-14', '2026-07':'2026-08-12',
    '2026-08':'2026-09-11', '2026-09':'2026-10-14', '2026-10':'2026-11-10',
    '2026-11':'2026-12-10',
}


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
    return eastern(day) + pd.Timedelta(hours=8, minutes=30) if day else None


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


def lookup(frame, column, required_month, history=None, carry=False):
    """Exact AR lookup; exogenous carries can only move backward in time."""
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
            provenance.update(source_month=values.index[-1].strftime('%Y-%m'), status='carried')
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
