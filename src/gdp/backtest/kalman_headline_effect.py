"""#31: headline effect of swapping Kalman candidates into the production ensemble.

Pre-registered in docs/GDP_KALMAN_VALIDATION.md (item 31 section). Each arm
replaces the replay's Kalman forecast; headline moves by the Kalman ensemble
weight times the Kalman change. Ensemble weights are held fixed.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT

GRID = ROOT / 'results/backtest/gdp_vintages/predictions.csv'
KALMAN = ROOT / 'results/backtest/gdp_kalman_validation/predictions.csv'
OUTPUT = ROOT / 'results/backtest/gdp_kalman_validation/headline_effect'
CANDIDATES = {'default_refit': 'default', 'one_factor': 'one_factor', 'blend25': 'default_mean4_25'}
SHOCK = ('2020-Q1', '2020-Q2', '2020-Q3')


def headline_arms(grid, kalman):
    kalman = kalman.assign(q=pd.PeriodIndex(kalman.quarter, freq='Q').to_timestamp())
    merged = kalman.merge(grid[['quarter', 'ref_date', 'kalman', 'kalman_weight', 'nowcast']],
                          left_on=['q', 'ref_date'], right_on=['quarter', 'ref_date'],
                          how='inner', suffixes=('', '_grid'), validate='one_to_one')
    if len(merged) != len(kalman):
        raise ValueError('Every Kalman screen date must exist in the replay grid')
    weight = merged.kalman_weight.fillna(0.)
    out = merged[['quarter', 'ref_date', 'screen_horizon', 'actual_advance']].copy()
    out['current'] = merged.nowcast
    for arm, column in CANDIDATES.items():
        out[arm] = merged.nowcast + weight * (merged[column] - merged.kalman)
    return out


def summarize(arms):
    arms_list = ['current', *CANDIDATES]
    q = pd.PeriodIndex(arms.quarter, freq='Q')
    windows = {'all': np.ones(len(arms), bool), 'excluding_shock': ~arms.quarter.isin(SHOCK),
               'since2023': q >= pd.Period('2023Q1')}
    rows = []
    for window, mask in windows.items():
        for horizon in (45, 14):
            part = arms[mask & (arms.screen_horizon == horizon)]
            part = part[np.isfinite(part[arms_list + ['actual_advance']]).all(axis=1)]
            for arm in arms_list:
                err = part[arm] - part.actual_advance
                rows.append(dict(window=window, horizon=horizon, arm=arm, n=len(part), mae=float(err.abs().mean()),
                                 rmse=float(np.sqrt((err ** 2).mean())), bias=float(err.mean())))
    return pd.DataFrame(rows)


def decide(summary):
    t = summary.set_index(['window', 'horizon', 'arm']).mae
    better = all(t[(w, h, 'one_factor')] < t[(w, h, 'default_refit')]
                 for w in ('all', 'excluding_shock') for h in (45, 14))
    recent = all(t[('since2023', h, 'one_factor')] <= t[('since2023', h, 'default_refit')] for h in (45, 14))
    return {'beats_default_all_and_ex_shock': bool(better), 'not_worse_since_2023': bool(recent),
            'passes': bool(better and recent)}


def run(output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(GRID, parse_dates=['quarter', 'ref_date'])
    kalman = pd.read_csv(KALMAN, parse_dates=['ref_date'])
    arms = headline_arms(grid, kalman)
    summary = summarize(arms)
    arms.to_csv(output / 'arms.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    return summary, decide(summary)


if __name__ == '__main__':
    summary, decision = run()
    print(decision)
    print(summary.pivot_table(index=['window', 'horizon'], columns='arm', values='mae').round(3).to_string())
