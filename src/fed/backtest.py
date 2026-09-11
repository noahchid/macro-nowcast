"""Expanding-window, release-vintage Fed validation. Run: python -m fed.backtest."""
from __future__ import annotations
import argparse
from datetime import date
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fed.data import asof_series, prepare
from fed.model import CLASSES, FEATURES, VERSION, features, fit, metrics, predict
from shared.paths import DATA_PROC, BACKTEST_DIR, ROOT


def dataset(frames, meetings, end):
    # Actual outcomes use the latest target history, only for labels.
    def final(frame):
        return frame.sort_values(['date', 'realtime_start']).drop_duplicates('date', keep='last').set_index('date').value
    rates = final(frames['rate']).combine_first(final(frames['rate_old'])).sort_index()
    rows = []
    for i, meeting in enumerate(meetings):
        d = pd.Timestamp(meeting)
        if d + pd.Timedelta(days=4) > pd.Timestamp(end):
            continue
        pre = rates.loc[d-pd.Timedelta(days=7):d-pd.Timedelta(days=1)]
        post = rates.loc[d+pd.Timedelta(days=1):d+pd.Timedelta(days=4)]
        if pre.empty or post.empty:
            continue
        bps = round((float(post.iloc[0]) - float(pre.iloc[-1])) * 100)
        actual = 'cut' if bps < 0 else 'hike' if bps > 0 else 'hold'
        # Allow changes effective on decision day or following day; target data
        # remains daily, never the monthly effective-rate average.
        for lead in (1, 7, 30):
            cutoff = d - pd.Timedelta(days=lead)
            if i and cutoff <= pd.Timestamp(meetings[i-1]):
                continue  # At this lead it would not yet be the next meeting.
            ss = {name: asof_series(frame, cutoff) for name, frame in frames.items()}
            # Policy settings are dated by their effective day, not by the
            # later date FRED first archived this historical series.
            ss['rate'] = rates.loc[:cutoff-pd.Timedelta(days=1)]
            ss['gdp'] = (ss['gdp'].pct_change(fill_method=None).add(1).pow(4)-1)*100
            x = features(ss, lead)
            if not all(np.isfinite(x[k]) for k in ('core_pce_yoy', 'core_cpi_yoy', 'real_policy', 'unemployment_change')):
                continue
            rows.append(dict(meeting_date=meeting, forecast_date=cutoff.date().isoformat(),
                             label_known_date=post.index[0].date().isoformat(), actual=actual, actual_bps=bps, **x))
    return pd.DataFrame(rows)


def walk_forward(panel, min_meetings=60, preprocessing="robust", class_weight=None, test_leads=(1, 7, 30)):
    out = []
    for _, row in panel[panel.days_to_meeting.isin(test_leads)].sort_values(['forecast_date', 'meeting_date']).iterrows():
        train = panel[(panel.label_known_date < row.forecast_date) & (panel.meeting_date < row.meeting_date)]
        if train.meeting_date.nunique() < min_meetings or train.actual.nunique() < 2:
            continue
        artifact = fit(train, preprocessing=preprocessing, class_weight=class_weight)
        forecasts = {'observed': predict(artifact, row),
                     'prior': dict(zip(CLASSES, artifact['prior'])),
                     'always_hold': {'cut': .001, 'hold': .998, 'hike': .001}}
        for name, p in forecasts.items():
            out.append({'meeting_date': row.meeting_date, 'forecast_date': row.forecast_date,
                        'days_to_meeting': int(row.days_to_meeting), 'actual': row.actual,
                        'actual_bps': row.actual_bps, 'model': name,
                        'trained_through': artifact['trained_through'],
                        **{f'p_{c}': p[c] for c in CLASSES}})
    return pd.DataFrame(out)


def run(refresh=False, end=None):
    end = end or date.today().isoformat()
    frames, meetings = prepare(end=end, refresh=refresh)
    panel = dataset(frames, meetings, end)
    if panel.empty or panel.meeting_date.nunique() < 60:
        raise ValueError('Insufficient meeting history to fit a Fed model')
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(DATA_PROC / 'fed_training_panel.csv', index=False)
    tested = walk_forward(panel)
    tested.to_csv(BACKTEST_DIR / 'fed_walkforward.csv', index=False)
    summary = {f'{name}_d{int(lead)}': metrics(rows) for (name, lead), rows in tested.groupby(['model', 'days_to_meeting'])}
    artifact = fit(panel)
    artifact.update(built_as_of=end, validation=summary, status='research',
                    vintage_policy='release date strictly before forecast date',
                    nowcast_validation='prospective only; same model with nowcast substitutions')
    (DATA_PROC / 'fed_model.json').write_text(json.dumps(artifact, indent=2, allow_nan=False))
    (BACKTEST_DIR / 'fed_validation.json').write_text(json.dumps(summary, indent=2))
    lines = ['# Fed model initial validation', '',
             f'Model: {VERSION}. {panel.meeting_date.nunique()} training meetings; through {artifact["trained_through"]}.',
             'Expanding-window tests start after 60 meetings. Fixed C=0.1; chronological training only. V3 preprocessing was chosen after historical diagnostics; this is development evidence, not an untouched holdout.',
             'Every training label precedes the forecast cutoff. Macro release vintages strictly precede the forecast date; policy settings use effective-dated target history.',
             'Scheduled meetings only; emergency and cancelled meetings excluded. Probabilities are not separately calibrated.', '',
             '| Model / lead | Meetings | Accuracy | Brier ↓ | Log loss ↓ |',
             '|---|---:|---:|---:|---:|']
    for name, m in summary.items():
        lines.append(f'| {name} | {m["n"]} | {m["accuracy"]:.1%} | {m["brier"]:.3f} | {m["log_loss"]:.3f} |')
    lines += ['', 'One-day observed-model recall by outcome: ' + ', '.join(f'{c}: {summary["observed_d1"]["recall"][c]:.1%} (n={summary["observed_d1"]["support"][c]})' for c in CLASSES if summary["observed_d1"]["recall"][c] is not None), '', 'Nowcast-enhanced and market: no comparable historical score reported. Their actual saved pre-decision forecasts will be evaluated prospectively.',
              'Daily nowcast CSVs lack immutable generation timestamps; they are not retroactively treated as live Fed forecasts.',
              'A single decision has three lead-time tests; do not pool these as independent meetings.',
              'Initial validation is a research diagnostic, not proof of reliability across future policy regimes.']
    report = '\n'.join(lines) + '\n'
    (BACKTEST_DIR / 'fed_validation.md').write_text(report)
    print(report)
    return artifact


def seed_model(data_dir=DATA_PROC, seed_path=ROOT / 'artifacts' / 'fed_model.json'):
    """Recover the tested release artifact on a cold/old cache; retain newer fits."""
    if not seed_path.exists():
        return
    seed = json.loads(seed_path.read_text())
    if seed.get('version') != VERSION:
        raise ValueError('Release Fed seed version mismatch')
    path = data_dir / 'fed_model.json'
    try:
        current = json.loads(path.read_text())
    except (OSError, ValueError):
        current = {}
    if current.get('version') != VERSION or current.get('trained_through', '') < seed['trained_through']:
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(seed, indent=2, allow_nan=False))
        print('Seeded tested Fed release model; refresh remains cadence-gated.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--refresh', action='store_true')
    p.add_argument('--end')
    p.add_argument('--if-needed', action='store_true')
    a = p.parse_args()
    if a.if_needed:
        seed_model()
    due = True
    if a.if_needed and (DATA_PROC / 'fed_model.json').exists():
        from fed.monitor import MEETINGS
        artifact = json.loads((DATA_PROC / 'fed_model.json').read_text())
        end_day = pd.Timestamp(a.end or date.today().isoformat())
        due = (artifact.get('version') != VERSION or
               (end_day-pd.Timestamp(artifact['built_as_of'])).days >= 31 or
               any(pd.Timestamp(artifact['trained_through']) < pd.Timestamp(d) <= end_day-pd.Timedelta(days=4) for d in MEETINGS))
    if due:
        run(a.refresh or a.if_needed, a.end)
    else:
        print('Fed model is current; retaining fitted artifact.')
