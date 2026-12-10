"""FOMC release kind: pure preview and review sections from already-fetched inputs.

Fetching and saving happen in the desk build (Task 8); rendering in the renderer (Task 7).
Tables and numbers only. Probabilities stay raw 0-1 floats here.

Input shapes
------------
- ``history``: records of ``data/processed/fed_decision_history.json`` (schema 2). Each has
  ``generated_at`` (ISO, tz-aware), ``meeting_date`` (the meeting the record forecasts),
  ``eligible_for_review`` and ``views.{observed,nowcast,market}.{label,probabilities,call,available}``.
  A record's ``postmortem`` scores the *previous* meeting (its own ``meeting_date``), so review
  matches on ``postmortem['meeting_date']``, not the record's.
- ``current_upper``: upper bound of the target range (``fed.live.load_series(...)[0]['rate']``).
- ``nasdaq_decision``: ``actual`` of Nasdaq's "Fed Interest Rate Decision" row, e.g. ``"3.75%"``.
"""
from __future__ import annotations

from datetime import date, datetime, time

from desk.records import ET

KIND = 'fomc'
VIEWS = ('observed', 'nowcast', 'market')
FREEZE = time(14, 0)


def event_id(meeting: date) -> str:
    return f'fomc-{meeting.isoformat()}'


def title(meeting: date) -> str:
    return f"FOMC · {meeting.strftime('%B %Y')}"


def release_at(meeting: date) -> datetime:
    return datetime.combine(meeting, FREEZE, tzinfo=ET)


def _when(iso: str) -> datetime:
    at = datetime.fromisoformat(iso)
    return at if at.tzinfo else at.replace(tzinfo=ET)


def _current_range(upper) -> str | None:
    try:
        upper = float(upper)
    except (TypeError, ValueError):
        return None
    return f'{upper - 0.25:.2f}–{upper:.2f}%' if upper == upper else None


def _view(raw) -> dict:
    raw = raw or {}
    ok = raw.get('available', True) and raw.get('probabilities')
    return {'label': raw.get('label'), 'call': raw.get('call') if ok else None,
            'probabilities': dict(raw['probabilities']) if ok else None}


def build_preview(meeting: date, history: list[dict], current_upper: float | None) -> dict | None:
    """The frozen preview: latest eligible record for ``meeting`` generated before 14:00 ET that day."""
    cutoff = release_at(meeting)
    best = None
    for rec in history:
        try:
            if (rec.get('meeting_date') != meeting.isoformat() or not rec.get('eligible_for_review')):
                continue
            at = _when(rec['generated_at'])
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if at >= cutoff:
            continue
        if best is None or at >= best[0]:
            best = (at, rec)
    if best is None:
        return None
    rec = best[1]
    return {'generated_at': rec['generated_at'],
            'current_range': _current_range(current_upper),
            'views': {name: _view((rec.get('views') or {}).get(name)) for name in VIEWS}}


def _postmortem(meeting: date, history: list[dict]) -> dict | None:
    best = None
    for rec in history:
        pm = rec.get('postmortem') if isinstance(rec, dict) else None
        if not isinstance(pm, dict) or pm.get('meeting_date') != meeting.isoformat():
            continue
        try:
            at = _when(rec['generated_at'])
        except (KeyError, TypeError, ValueError):
            continue
        if best is None or at >= best[0]:
            best = (at, pm)
    return best[1] if best else None


def build_review(meeting: date, history: list[dict], nasdaq_decision: str | None) -> dict:
    """``{'decision', 'postmortem', 'pending'}``; the decision is Nasdaq's string, else the postmortem's bp move."""
    pm = _postmortem(meeting, history)
    decision = nasdaq_decision or None
    bps = pm.get('actual_bps') if pm else None
    if decision is None and isinstance(bps, (int, float)) and not isinstance(bps, bool):
        decision = f'{bps:+.0f} bp'
    pending = []
    if decision is None:
        pending.append('decision')
    elif not pm or pm.get('status') != 'scored':
        pending.append('scores')
    return {'decision': decision, 'postmortem': pm, 'pending': pending}
