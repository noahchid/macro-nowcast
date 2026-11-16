"""Three-way next-meeting monitor with genuine pre-decision forecast history."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
# Decision days, verified against the official calendar on 2026-09-07.
# https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
MEETINGS = tuple(date.fromisoformat(d) for d in (
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09",
    "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08",
    "2028-01-26",
))


def finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


_STORE_CACHE: dict | None = None


def reset_store_cache():
    """Drop the per-process release-calendar cache (used by tests)."""
    global _STORE_CACHE
    _STORE_CACHE = None


def _loaded_store() -> dict:
    global _STORE_CACHE
    if _STORE_CACHE is None:
        try:
            from shared.release_calendar.store import load_store
            _STORE_CACHE = load_store()
        except Exception:
            _STORE_CACHE = {}
    return _STORE_CACHE


def decision_days(store: dict | None = None, today: date | None = None) -> tuple[date, ...]:
    """FOMC decision days: official dates, with the MEETINGS seed filling the gaps.

    Past: official dates, plus seed dates only in calendar years the official store has
    no events for (a seed date the official page dropped must not reappear once it
    passes). Future: official if any, else seed. Never raises.
    """
    today = today or date.today()
    try:
        official = set()
        sources = (store if store is not None else _loaded_store()).get('sources', {})
        for event in sources['fomc']['events']:
            official.add(date.fromisoformat(str(event['at'])[:10]))
    except Exception:
        official = set()
    future = {d for d in official if d >= today}
    seed_future = set() if future else {d for d in MEETINGS if d >= today}
    covered = {d.year for d in official}
    past = {d for d in MEETINGS if d < today and d.year not in covered} | {d for d in official if d < today}
    return tuple(sorted(past | future | seed_future))


def next_meeting(day: date):
    return next((d for d in decision_days(today=day) if d >= day), None)


def _read_frame(path):
    if not path.exists():
        return pd.DataFrame()
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _series(frame, column, day):
    if column not in frame:
        return pd.Series(dtype=float)
    s = pd.to_numeric(frame[column], errors="coerce").dropna().sort_index()
    s.index = pd.to_datetime(s.index)
    return s[s.index <= pd.Timestamp(day)]


def score_from_probs(probs):
    if set(probs) != {"cut", "hold", "hike"} or any(
        not finite(p) or p < 0 for p in probs.values()
    ) or not math.isclose(sum(probs.values()), 1., abs_tol=1e-6):
        raise ValueError("Expected normalized cut/hold/hike probabilities")
    return round(100 * (probs["hike"] + .5 * probs["hold"]), 1)


def commentary(current, previous):
    if previous is None or previous.get("schema_version") != 2:
        return ["First three-way comparison; daily changes start with the next run."]
    if current["meeting_date"] != previous["meeting_date"]:
        return [f"Rolled forward to the {current['meeting_date']} meeting; probabilities are not daily revisions."]
    lines = []
    labels = {"core_pce_yoy": "Core PCE YoY", "core_cpi_yoy": "Core CPI YoY",
              "unemployment_change": "Three-month unemployment change", "payrolls_3m": "Three-month payroll growth",
              "claims_change": "Claims trend", "gdp_saar": "GDP growth", "tips_5y": "5Y TIPS breakeven",
              "tips_change": "Breakeven trend", "yield2_gap": "2Y yield vs policy rate",
              "real_policy": "Policy rate less core PCE", "credit": "Baa credit spread",
              "policy_momentum": "Recent policy-rate change", "futures_implied_bps": "Futures-implied move"}
    for key, view in current['views'].items():
        old = previous.get('views', {}).get(key, {})
        if not view.get('available'):
            lines.append(f"{view['label']}: {view.get('reason', 'unavailable')}")
            continue
        if not old.get('available'):
            p = view['probabilities']
            lines.append(f"{view['label']}: first available — {view['call'].capitalize()} {p[view['call']]:.0%}.")
            continue
        changes = [f"{k.capitalize()} {old['probabilities'][k]:.0%} → {view['probabilities'][k]:.0%}"
                   for k in ('cut', 'hold', 'hike')
                   if round(100 * view['probabilities'][k]) != round(100 * old['probabilities'][k])]
        lines.append(f"{view['label']}: " + (', '.join(changes) if changes else 'unchanged') +
                     f" since {previous['as_of']}.")
        if view.get('training_hash') != old.get('training_hash'):
            lines.append(f"{view['label']}: model refitted; movement includes changed model parameters.")
    # Describe observed changes once. These are associations, not surprise claims.
    current_inputs = current['views'].get('observed', {}).get('inputs', {})
    old_inputs = previous.get('views', {}).get('observed', {}).get('inputs', {})
    for key in ('core_pce_yoy', 'core_cpi_yoy', 'unemployment_change', 'payrolls_3m', 'gdp_saar', 'tips_5y', 'yield2_gap', 'credit'):
        item, old = current_inputs.get(key), old_inputs.get(key)
        if item and old and abs(item['value'] - old['value']) >= .01:
            lines.append(f"{labels[key]}: {old['value']:.2f} → {item['value']:.2f} {item.get('unit', '')}.")
    nc = current['views'].get('nowcast', {})
    for key in nc.get('nowcast_features', []):
        item = nc['inputs'].get(key)
        old = previous.get('views', {}).get('nowcast', {}).get('inputs', {}).get(key)
        if item and old and item['period'] != old['period']:
            lines.append(f"{labels.get(key, key)} nowcast rolled to {item['period']}.")
        elif item and old and abs(item['value'] - old['value']) >= .01:
            lines.append(f"{labels.get(key, key)} nowcast: {old['value']:.2f} → {item['value']:.2f} {item.get('unit', '')}.")
    return lines


def postmortem(day, history, rates):
    meeting = next((d for d in reversed(decision_days(today=day)) if d < day), None)
    if meeting is None or (day - meeting).days > 7:
        return None
    out = {"meeting_date": meeting.isoformat(), "status": "pending",
           "text": "Awaiting a post-decision daily Fed target observation.", "views": {}}
    before = rates[(rates.index < pd.Timestamp(meeting)) &
                   (rates.index >= pd.Timestamp(meeting - timedelta(days=7)))]
    after = rates[(rates.index > pd.Timestamp(meeting)) &
                  (rates.index <= pd.Timestamp(min(day, meeting + timedelta(days=4))))]
    if before.empty or after.empty:
        return out
    move = round((float(after.iloc[0]) - float(before.iloc[-1])) * 100)
    actual = "cut" if move < 0 else "hike" if move > 0 else "hold"
    out.update(status='unscored', actual=actual, actual_bps=move,
               actual_date=after.index[0].date().isoformat(), text=f"Fed {actual} ({move:+d}bp).")
    for key, label in (('observed', 'Observed data'), ('nowcast', 'With nowcasts'), ('market', 'Market pricing')):
        eligible = [r for r in history if r.get('schema_version') == 2
                    and r.get('meeting_date') == meeting.isoformat() and r.get('eligible_for_review')
                    and r.get('views', {}).get(key, {}).get('available')
                    and datetime.fromisoformat(r['generated_at']).astimezone(ET) < datetime.combine(meeting, time(14), ET)]
        if not eligible:
            out['views'][key] = {'label': label, 'status': 'unscored', 'text': 'No recorded pre-decision forecast.'}
            continue
        prior = max(eligible, key=lambda r: r['generated_at'])
        view = prior['views'][key]
        p = view['probabilities'][actual]
        correct = view['call'] == actual
        out['status'] = 'scored'
        out['views'][key] = dict(label=label, status='scored', forecast=view['call'],
            forecast_score=view['score'], forecast_as_of=prior['generated_at'],
            probability_of_actual=p, correct=correct,
            brier=sum((view['probabilities'][k] - int(k == actual)) ** 2 for k in ('cut', 'hold', 'hike')),
            text=f"{view['call'].upper()} {view['probabilities'][view['call']]:.0%} — {'matched' if correct else 'missed'} direction; "
                 f"{p:.0%} assigned to actual. Saved {prior['generated_at']}.")
    return out


def _save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def build_monitor(results, data_dir: Path, report_dir: Path, run_date=None, now=None):
    now = (now or datetime.now(ET)).astimezone(ET)
    day = date.fromisoformat(str(run_date)[:10]) if run_date else now.date()
    meeting = next_meeting(day)
    history_path = data_dir / "fed_decision_history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    prior_runs = [r for r in history if r['as_of'] < day.isoformat()]
    previous = max(prior_runs, key=lambda r: r['generated_at']) if prior_runs else None
    base = {'schema_version': 2, 'as_of': day.isoformat(), 'generated_at': now.isoformat(),
            'meeting_date': meeting.isoformat() if meeting else None, 'postmortem': None,
            'warnings': [], 'available': False, 'views': {},
            'method': 'Observed-data model · nowcast comparison · independent futures benchmark'}
    if meeting is None:
        base['commentary'] = ['FOMC calendar needs updating.']
        return _write_outputs(base, report_dir)
    from fed.live import views
    if day == meeting and (day != now.date() or now.time() >= time(14)):
        frozen = [r for r in history if r.get('schema_version') == 2 and r.get('meeting_date') == meeting.isoformat()
                  and r.get('eligible_for_review')]
        if frozen:
            last = max(frozen, key=lambda r: r['generated_at'])
            record = dict(last, as_of=day.isoformat(),
                          commentary=[f"Decision day: frozen pre-announcement comparison from {last['generated_at']}."])
            return _write_outputs(record, report_dir)
        base['commentary'] = ['Decision day: no pre-announcement forecast recorded; no retrospective forecast created.']
        return _write_outputs(base, report_dir)
    comparisons, rates, warnings = views(data_dir, day, meeting, results)
    for view in comparisons.values():
        if view.get('available'):
            view['score'] = score_from_probs(view['probabilities'])
            view['call'] = max(view['probabilities'], key=view['probabilities'].get)
    record = dict(base, views=comparisons, warnings=warnings,
                  available=any(v.get('available') for v in comparisons.values()),
                  days_away=(meeting-day).days,
                  eligible_for_review=day == now.date() and (day < meeting or now.time() < time(14)),
                  postmortem=postmortem(day, history, rates))
    record['commentary'] = commentary(record, previous)
    if day != now.date():
        record['warnings'].append('Fed historical rerun excluded from live forecast history.')
    if record['eligible_for_review']:
        history = [r for r in history if r['as_of'] != day.isoformat()]
        history.append(record)
        _save(history_path, history)
        from fed.evaluate import evaluate
        _save(data_dir / 'fed_live_validation.json', evaluate(history, rates, day))
    return _write_outputs(record, report_dir)


def _write_outputs(record, report_dir):
    from fed.render import render_comparison
    report_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{record['as_of']}_fed_gauge.png"
    render_comparison(record, report_dir / filename)
    record['gauge_file'] = filename
    _save(report_dir / f"{record['as_of']}_fed_monitor.json", record)
    return record
