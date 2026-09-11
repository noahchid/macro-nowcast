"""Frozen-model diagnostics; never refits or tunes on the evaluation sample.

Run: python -m fed.robustness. Each lead is evaluated separately. Paired
moving-block bootstrap intervals retain runs of neighboring policy meetings.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from fed.model import CLASSES, metrics
from shared.paths import BACKTEST_DIR


def brier(rows):
    p = rows[[f'p_{c}' for c in CLASSES]].to_numpy(float)
    y = np.array([[a == c for c in CLASSES] for a in rows.actual], dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError('Invalid forecast probabilities')
    return ((p-y)**2).sum(axis=1)


def paired_brier(rows, block=8, draws=10000, seed=42):
    """Observed minus historical-prior Brier; negative favors the model.

    Non-circular moving blocks of eight meetings (roughly one year). This is
    a sensitivity diagnostic, not a guarantee under future regime shifts.
    """
    keys = ['meeting_date', 'forecast_date']
    observed = rows.loc[rows.model == 'observed'].sort_values(keys)
    prior = rows.loc[rows.model == 'prior'].sort_values(keys)
    if rows.days_to_meeting.nunique() != 1:
        raise ValueError('Evaluate each lead separately')
    if observed.duplicated(keys).any() or prior.duplicated(keys).any():
        raise ValueError('Duplicate paired forecasts')
    if observed.empty or not observed[keys + ['actual']].reset_index(drop=True).equals(prior[keys + ['actual']].reset_index(drop=True)):
        raise ValueError('Forecasts must have identical meeting/outcome coverage')
    delta = brier(observed) - brier(prior)
    n = len(delta)
    block = min(block, n)
    if block < 1 or draws < 1:
        raise ValueError('Positive block length and draw count required')
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n-block+1, size=(draws, int(np.ceil(n/block))))
    indices = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :n]
    samples = delta[indices].mean(axis=1)
    lo, hi = np.quantile(samples, [.025, .975])
    return {'n': n, 'delta_brier': float(delta.mean()), 'interval_95': [float(lo), float(hi)],
            'block_meetings': block, 'draws': draws, 'seed': seed}


def run():
    rows = pd.read_csv(BACKTEST_DIR / 'fed_walkforward.csv')
    if not (pd.to_datetime(rows.trained_through) < pd.to_datetime(rows.forecast_date)).all():
        raise ValueError('Training cutoff overlaps forecast date')
    observed = rows.loc[(rows.model == 'observed') & (rows.days_to_meeting == 1)].copy()
    observed['year'] = pd.to_datetime(observed.meeting_date).dt.year
    summary = {'paired_brier': {}, 'annual_d1': {}, 'outcome_d1': {}}
    for lead, group in rows.groupby('days_to_meeting'):
        summary['paired_brier'][str(lead)] = {str(b): paired_brier(group, block=b) for b in (4, 8, 16)}
    for year, group in observed.groupby('year'):
        summary['annual_d1'][str(year)] = metrics(group)
    for actual, group in observed.groupby('actual'):
        summary['outcome_d1'][actual] = metrics(group)
    lines = ['# Fed robustness checks', '',
             'Fixed existing model and saved walk-forward predictions; no tuning or refitting.',
             'Probability score is multiclass Brier (lower is better). Negative paired differences favor the observed-data model.',
             'Each lead uses unique meetings; leads are never pooled. Moving blocks preserve local serial dependence.', '',
             '| Lead (days) | Block (meetings) | Meetings | Brier difference vs prior | 95% bootstrap interval |',
             '|---:|---:|---:|---:|---|']
    for lead, blocks in summary['paired_brier'].items():
        for block, result in blocks.items():
            lo, hi = result['interval_95']
            lines.append(f"| {lead} | {block} | {result['n']} | {result['delta_brier']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines += ['', '## Annual one-day performance', '',
              '| Year | Meetings | Accuracy | Brier | Cuts / holds / hikes |',
              '|---|---:|---:|---:|---|']
    for year, result in summary['annual_d1'].items():
        support = ' / '.join(str(result['support'][c]) for c in CLASSES)
        lines.append(f"| {year} | {result['n']} | {result['accuracy']:.1%} | {result['brier']:.3f} | {support} |")
    lines += ['', '## One-day outcome performance', '',
              '| Outcome | Meetings | Recall | Brier |', '|---|---:|---:|---:|']
    for actual, result in summary['outcome_d1'].items():
        lines.append(f"| {actual} | {result['n']} | {result['recall'][actual]:.1%} | {result['brier']:.3f} |")
    lines += ['', 'Intervals reflect this historical sample and block choice, not all possible regimes. Annual groups are small and descriptive; they are not tuning folds.',
              'Nowcast and futures comparisons still require genuine saved pre-decision forecasts. No historical three-way validation is fabricated.',
              'Research status retained: weak cut recall and regime sensitivity preclude treating the meter as a validated probability forecast.']
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    (BACKTEST_DIR/'fed_robustness.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    report = '\n'.join(lines)+'\n'
    (BACKTEST_DIR/'fed_robustness.md').write_text(report)
    print(report)
    return summary


if __name__ == '__main__':
    run()
