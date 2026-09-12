"""Summarize the saved item-3 paired replay and refresh cached benchmark columns.

Run after generating gdp_bridge_validation/{baseline,repaired}.csv. All inputs
are local; cached GDPNow values are reused only on matching quarter/date keys.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np
import pandas as pd
from shared.paths import BACKTEST_DIR
from gdp.backtest.gdpnow_benchmark import score_cached_benchmarks

COVID = {'2020-Q1', '2020-Q2', '2020-Q3'}


def metrics(frame, column):
    error = frame[column] - frame.actual_advance
    valid = error[np.isfinite(error)]
    return {'n': len(valid), 'mae': float(valid.abs().mean()),
            'rmse': float(np.sqrt((valid**2).mean())), 'bias': float(valid.mean())}


def run():
    folder = BACKTEST_DIR / 'gdp_bridge_validation'
    paths = {name: folder / f'{name}.csv' for name in ('baseline', 'repaired', 'saved_trajectory', 'saved_scored')}
    data = {name: pd.read_csv(path, parse_dates=['ref_date']) for name, path in paths.items()}
    keys = ['quarter', 'ref_date']
    baseline, repaired = data['baseline'], data['repaired']
    common = baseline[keys].merge(repaired[keys], on=keys, validate='one_to_one')
    summary = {'data_policy': 'revised inputs; publication-lag approximation; advance targets; no prospective skill claim',
               'sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
               'availability': {}, 'paired_all': {}, 'paired_ex_covid': {}, 'paired_since_2023': {}}
    for name, frame in data.items():
        summary['availability'][name] = {'rows': len(frame), 'missing_bridge': int(frame.bridge.isna().sum())}
    summary['all_components_present'] = int((repaired.bridge_components_available == repaired.bridge_components_expected).sum())
    summary['missing_kalman'] = int(repaired.kalman.isna().sum())
    for name, frame in (('baseline', baseline), ('repaired', repaired)):
        paired = frame.merge(common, on=keys, validate='one_to_one')
        clean = paired[~paired.quarter.isin(COVID)]
        for title, part in (('paired_all', paired), ('paired_ex_covid', clean), ('paired_since_2023', clean[clean.quarter >= '2023-Q1'])):
            summary[title][name] = {model: metrics(part, model) for model in ('bridge', 'factor', 'kalman', 'nowcast')}
            for lower, upper, label in (('ci_lower', 'ci_upper', 'bootstrap'), ('ci_lower_cond', 'ci_upper_cond', 'conditional')):
                ok = part[[lower, upper, 'actual_advance']].dropna()
                summary[title][name][label] = {'n': len(ok), 'coverage': float(((ok.actual_advance >= ok[lower]) & (ok.actual_advance <= ok[upper])).mean()), 'mean_width': float((ok[upper]-ok[lower]).mean())}
    benchmark_grid = repaired.merge(data['saved_scored'][keys], on=keys, validate='one_to_one')
    scored = score_cached_benchmarks(benchmark_grid, data['saved_scored'])
    clean = scored[~scored.quarter.isin(COVID) & scored.gdpnow.notna()]
    summary['cached_benchmark_comparison'] = {m: metrics(clean, m) for m in ('nowcast', 'gdpnow', 'ar1')}
    summary['benchmark_unavailable_dates'] = len(repaired)-len(scored)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
