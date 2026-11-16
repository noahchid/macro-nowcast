"""Score only genuine saved forecasts, using one common cutoff per meeting."""
from datetime import date, datetime, time, timedelta
import json
import pandas as pd
from fed.model import CLASSES, metrics


def evaluate(history, rates, day):
    from fed.monitor import ET, decision_days, postmortem
    scored = []
    unpaired = []
    for meeting in decision_days(today=day):
        if meeting >= day:
            continue
        # Build the outcome at a bounded post-meeting horizon, even when this
        # evaluator runs months later. The email's seven-day display is separate.
        review = postmortem(min(day, meeting+timedelta(days=7)), history, rates)
        if not review or review.get('meeting_date') != meeting.isoformat() or 'actual' not in review:
            continue
        candidates = [r for r in history if r.get('schema_version') == 2
                      and r.get('meeting_date') == meeting.isoformat() and r.get('eligible_for_review')
                      and datetime.fromisoformat(r['generated_at']).astimezone(ET) < datetime.combine(meeting, time(14), ET)
                      and all(r.get('views', {}).get(k, {}).get('available') for k in ('observed', 'nowcast', 'market'))]
        if not candidates:
            unpaired.append(meeting.isoformat())
            continue
        record = max(candidates, key=lambda r: r['generated_at'])
        for name, view in record['views'].items():
            scored.append({'meeting_date': meeting.isoformat(), 'forecast_as_of': record['generated_at'],
                           'model': name, 'actual': review['actual'],
                           **{f'p_{c}': view['probabilities'][c] for c in CLASSES}})
    frame = pd.DataFrame(scored)
    return {'paired_meetings': int(frame.meeting_date.nunique()) if len(frame) else 0,
            'unpaired_meetings': unpaired,
            'metrics': {name: metrics(rows) for name, rows in frame.groupby('model')} if len(frame) else {},
            'forecasts': scored,
            'note': 'Only actual recorded forecasts at an identical pre-decision timestamp are compared; no backfilled nowcasts.'}
