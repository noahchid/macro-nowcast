"""Independent next-meeting benchmark from CME fed-funds settlements.

Transport reuses cme-fedwatch; calculations use the actual target/EFFR and
only the next meeting, with the new rate effective after decision day.
"""
from __future__ import annotations
import argparse
import calendar
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import subprocess
import sys


def parse_settlements(raw):
    if raw.get('empty'):
        raise ValueError('Empty CME settlement response')
    trade_date = datetime.strptime(raw['tradeDate'], '%m/%d/%Y').date()
    settlements = {}
    for row in raw.get('settlements', []):
        try:
            price = float(row['settle'])
            month = datetime.strptime(row['month'], '%b %y').strftime('%Y-%m')
            if math.isfinite(price) and 70 < price < 105:
                settlements[month] = price
        except (KeyError, TypeError, ValueError):
            continue
    if not settlements:
        raise ValueError('No usable CME settlements')
    return trade_date, settlements


def refresh(data_dir, day):
    """Bound external provider runtime; preserve dated last-good cache on failure."""
    try:
        proc = subprocess.run([sys.executable, '-m', 'fed.market', '--fetch-only',
                               '--data-dir', str(data_dir), '--date', day.isoformat()],
                              capture_output=True, text=True, timeout=45)
        return None if proc.returncode == 0 else 'Fed market refresh failed; checking dated cached settlements.'
    except subprocess.TimeoutExpired:
        return 'Fed market refresh timed out; checking dated cached settlements.'


def benchmark(data_dir, day, meeting, series):
    base = {'available': False, 'label': 'Market pricing', 'method': 'CME futures-implied estimate', 'inputs': {}}
    candidates = []
    for path in (data_dir / 'fed_market_quotes').glob('*.json'):
        try:
            raw = json.loads(path.read_text())
            trade_day, prices = parse_settlements(raw)
            if trade_day < day and (day - trade_day).days <= 5:
                candidates.append((trade_day, prices))
        except (ValueError, KeyError, TypeError):
            continue
    if not candidates:
        return dict(base, reason='No fresh, dated CME settlement data.')
    trade_day, prices = max(candidates, key=lambda x: x[0])
    from fed.monitor import decision_days
    if any(trade_day <= d < day for d in decision_days()):
        return dict(base, reason='A Fed decision occurred since these settlements; awaiting a new quote and rate baseline.')
    if meeting < day:
        return dict(base, reason='Meeting has already passed.')
    rates = series.get('effr')
    target = series.get('rate')
    if rates is None or target is None:
        return dict(base, reason='Daily EFFR and target rate required.')
    full_target = target.dropna()
    rates = rates.loc[:str(trade_day)].dropna()
    target = target.loc[:str(trade_day)].dropna()
    if rates.empty or target.empty or any((trade_day - s.index[-1].date()).days > 7 for s in (rates, target)):
        return dict(base, reason='Daily EFFR or target rate is missing/stale at the settlement date.')
    if not full_target.empty and float(full_target.iloc[-1]) != float(target.iloc[-1]):
        return dict(base, reason='Target rate changed after the quote; awaiting fresh settlements.')
    month = meeting.strftime('%Y-%m')
    days = calendar.monthrange(meeting.year, meeting.month)[1]
    n_post = days - meeting.day
    # Near month end, use the following meeting-free contract. Otherwise the
    # tiny post-meeting slice can magnify a one-tick settlement difference.
    from fed.monitor import decision_days
    following = (meeting.replace(day=1) + timedelta(days=32)).replace(day=1)
    next_month = following.strftime('%Y-%m')
    if n_post <= 3 and next_month in prices and not any(m.strftime('%Y-%m') == next_month for m in decision_days()):
        post_rate = 100 - prices[next_month]
        contract = next_month
    elif month in prices and n_post > 0:
        # Pre-decision days use the current EFFR, assuming no intermeeting
        # move. Refuse current-month calculations if a rate change occurred.
        within = target.loc[meeting.replace(day=1).isoformat():]
        if within.nunique() > 1:
            return dict(base, reason='Intermeeting rate change requires a realized daily-rate calculation.')
        post_rate = ((100 - prices[month]) * days - float(rates.iloc[-1]) * meeting.day) / n_post
        contract = month
    else:
        return dict(base, reason='Required meeting-month futures contract unavailable.')
    move = (post_rate - float(rates.iloc[-1])) * 100
    if not math.isfinite(move) or abs(move) > 200:
        return dict(base, reason='Futures-implied move outside supported range.')
    lower = math.floor(move / 25) * 25
    upper = lower + 25
    p_upper = (move - lower) / 25
    probs = {'cut': 0., 'hold': 0., 'hike': 0.}
    for bps, weight in ((lower, 1 - p_upper), (upper, p_upper)):
        probs['cut' if bps < 0 else 'hike' if bps > 0 else 'hold'] += weight
    return dict(base, available=True, probabilities=probs,
                market_as_of=trade_day.isoformat(), expected_bps=round(move, 2),
                contract=contract, source='CME 30-Day Federal Funds futures settlement',
                inputs={'futures_implied_bps': {'value': round(move, 2), 'period': trade_day.isoformat(), 'kind': 'market', 'unit': 'bp'}},
                note='Adjacent 25bp outcomes; assumes stable EFFR/target spread and no intermeeting move. Not an official FedWatch quote.')


def fetch_only(data_dir, day):
    from cme_fedwatch.api import fetch_settlements
    raw = fetch_settlements(day - timedelta(days=1))
    trade_day, _ = parse_settlements(raw)
    if trade_day >= day or (day - trade_day).days > 5:
        raise ValueError('CME settlement response is stale or future-dated')
    folder = data_dir / 'fed_market_quotes'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{trade_day.isoformat()}.json').write_text(json.dumps(raw, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fetch-only', action='store_true')
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--date', required=True)
    a = p.parse_args()
    fetch_only(a.data_dir, date.fromisoformat(a.date))
