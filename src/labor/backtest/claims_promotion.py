"""Item 32 promotion check: production log/Huber intervals on the frozen release grid.

Compares the production in-sample log-residual bootstrap against the screen's
matching released-error log bands at the horizons production emits (1 and 7
days before release). Research only; writes nothing to production state.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT
from shared.signal import _json_safe
from shared.vintage import read_cache
from labor.backtest.claims_causal import weekly_snapshot
from labor.backtest.claims_stability import WINDOWS
from labor.models.claims_model import ClaimsModel
from labor.models.model_registry import build_target_configs

HORIZONS = (1, 7)
N_BOOT = 2000


def production_config():
    config = build_target_configs()['icsa']
    config.predictors = [p for p in config.predictors if p.get('source') != 'daily']
    return config


def bootstrap_row(panel, target, config, thresholds, rng):
    known = panel.icsa.dropna()
    model = ClaimsModel(config)
    if not model.fit(panel.loc[:known.index.max()], str(known.index.max().date())):
        return {}
    point = model.forecast_one(panel, target)
    samples = model.bootstrap_samples(point, n_boot=N_BOOT, rng=rng)
    if not np.isfinite(samples).all():
        return {'point': point}
    out = {'point': point, 'lower': float(np.percentile(samples, 5)), 'upper': float(np.percentile(samples, 95))}
    out.update({f'p_gt_{int(t)}': float((samples > t).mean()) for t in thresholds})
    return out


def score(rows, methods):
    records = []
    target = pd.to_datetime(rows.target_period)
    for window, rule in WINDOWS.items():
        for horizon in HORIZONS:
            part = rows[rule(target) & (rows.horizon_days == horizon)]
            cols = [f'{m}_{s}' for m in methods for s in ('lower', 'upper')]
            part = part[np.isfinite(part[cols + ['actual_first']]).all(axis=1)]
            for method in methods:
                lo, hi = part[f'{method}_lower'], part[f'{method}_upper']
                width = hi - lo
                penalty = 20 * (lo - part.actual_first).clip(lower=0) + 20 * (part.actual_first - hi).clip(lower=0)
                rec = dict(window=window, horizon=horizon, method=method, n=len(part),
                           coverage=part.actual_first.between(lo, hi).mean(), width=width.mean(),
                           interval_score=(width + penalty).mean())
                for column in [c for c in part.columns if c.startswith(f'{method}_p_gt_')]:
                    threshold = float(column.rsplit('_', 1)[1])
                    event = (part.actual_first > threshold).astype(float)
                    rec[f'brier_gt_{int(threshold)}'] = ((part[column] - event) ** 2).mean()
                    rec[f'events_gt_{int(threshold)}'] = int(event.sum())
                records.append(rec)
    return pd.DataFrame(records)


def run(output=ROOT / 'results/backtest/claims_stability'):
    output = Path(output)
    source = ROOT / 'results/backtest/claims_causal'
    manifest = json.loads((source / 'report.json').read_text())
    paths = {sid: Path(p) for sid, p in manifest['input_files'].items()}
    for sid, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['input_sha256'][sid]:
            raise ValueError('Original claims vintage input changed: ' + sid)
    frames = {sid: read_cache(path, sid) for sid, path in paths.items()}
    grid = pd.read_csv(output / 'predictions.csv.gz', parse_dates=['target_period', 'forecast_date', 'release_date'])
    grid = grid[grid.horizon_days.isin(HORIZONS)]
    screened = pd.read_csv(output / 'intervals.csv.gz', parse_dates=['target_period'])
    screened = screened[(screened.method == 'log') & (screened.policy == 'log_huber')]
    config = production_config()
    thresholds = [t['value'] for t in config.thresholds]
    rng = np.random.default_rng(42)
    rows = []
    for i, row in enumerate(grid.sort_values('forecast_date').itertuples(index=False)):
        panel = weekly_snapshot(frames, row.forecast_date)[['icsa', 'ccsa']]
        result = {'target_period': row.target_period, 'horizon_days': row.horizon_days,
                  'actual_first': row.actual_first, 'screened_point': row.log_huber}
        result.update({f'bootstrap_{k}': v for k, v in bootstrap_row(panel, row.target_period, config, thresholds, rng).items()})
        rows.append(result)
        if i % 200 == 0:
            print(f'Claims promotion {i}/{len(grid)}', flush=True)
    rows = pd.DataFrame(rows)
    bands = screened[['target_period', 'horizon_days', 'lower', 'upper']].rename(
        columns={'lower': 'matching_lower', 'upper': 'matching_upper'})
    rows = rows.merge(bands, on=['target_period', 'horizon_days'], how='left', validate='one_to_one')
    both = np.isfinite(rows[['bootstrap_point', 'screened_point']]).all(axis=1)
    point_gap = float((rows.bootstrap_point / rows.screened_point - 1)[both].abs().max())
    summary = score(rows, ['bootstrap', 'matching'])
    rows.to_csv(output / 'production_intervals.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    summary.to_csv(output / 'production_interval_summary.csv', index=False)
    report = {'rows': len(rows), 'max_relative_point_gap_vs_screen': point_gap, 'n_boot': N_BOOT, 'seed': 42,
              'metrics': summary.to_dict('records')}
    (output / 'production_interval_report.json').write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    report = run()
    print('max relative point gap vs screen:', report['max_relative_point_gap_vs_screen'])
