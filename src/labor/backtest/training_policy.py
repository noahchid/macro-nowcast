"""Compare production-style frozen, expanding and rolling labor fits.

One-observation-ahead, revised-cache diagnostic; not a release-vintage replay.
Features and equal NFP ensemble weights deliberately match current production.
Run with --monthly/--weekly to select immutable input snapshots.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labor.models.model_registry import build_target_configs
from labor.models.bridge_model import BridgeModel
from labor.models.claims_model import ClaimsModel
from labor.models.ensemble_model import EnsembleNFPModel
from shared.paths import DATA_PROC, BACKTEST_DIR


def model_for(key, config):
    return ClaimsModel(config) if key == 'icsa' else EnsembleNFPModel(config) if key == 'nfp' else BridgeModel(config)


def window(frame, cutoff, policy, frozen_end='2022-12-01'):
    end = min(pd.Timestamp(cutoff), pd.Timestamp(frozen_end)) if policy == 'frozen' else pd.Timestamp(cutoff)
    out = frame.loc[:end]
    if policy.startswith('rolling_'):
        out = out.loc[end-pd.DateOffset(years=int(policy.split('_')[1])):]
    return out, end


def metrics(group):
    e = group.forecast-group.actual
    return {'n': len(group), 'mae': float(e.abs().mean()), 'rmse': float(np.sqrt((e**2).mean())), 'bias': float(e.mean())}


def run(monthly_path, weekly_path, output, start='2023-01-01'):
    monthly = pd.read_csv(monthly_path, index_col=0, parse_dates=True).sort_index()
    weekly = pd.read_parquet(weekly_path).sort_index()
    from labor.data.weekly_fetcher import compute_weekly_transforms, load_weekly_config
    from labor.data.transforms import compute_monthly_avg
    weekly = compute_weekly_transforms(weekly, load_weekly_config())
    for column in ('icsa', 'ccsa'):
        if column in weekly:
            monthly[f'{column}_monthly_avg'] = compute_monthly_avg(weekly[column])
    rows = []
    policies = ('frozen', 'expanding', 'rolling_5', 'rolling_10')
    configs = build_target_configs()
    for key, cfg in configs.items():
        frame = weekly if key == 'icsa' else monthly
        dates = frame[key].dropna().index
        dates = dates[dates >= pd.Timestamp(start)]
        for day in dates:
            known = frame.loc[frame.index < day]
            if known.empty:
                continue
            for policy in policies:
                train, end = window(known, known.index.max(), policy, cfg.train_end)
                model = model_for(key, cfg)
                with contextlib.redirect_stdout(io.StringIO()):
                    ok = model.fit(train, train_end=str(end.date()))
                fc = model.forecast_one(known, day) if ok else np.nan
                rows.append(dict(target=key, date=day.date().isoformat(), policy=policy,
                                 train_end=end.date().isoformat(), forecast=fc, actual=float(frame.loc[day,key])))
            actuals = known[key].dropna()
            # Simple operational baseline: last unemployment / trailing four
            # weeks claims / trailing three payroll changes.
            count = 4 if key == 'icsa' else 3 if key == 'nfp' else 1
            rows.append(dict(target=key, date=day.date().isoformat(), policy='naive',
                             train_end=known.index.max().date().isoformat(), forecast=float(actuals.tail(count).mean()), actual=float(frame.loc[day,key])))
        print(f'{key}: compared {len(dates)} dates', flush=True)
    result = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output/'predictions.csv', index=False)
    summary = {}
    for target, group in result.groupby('target'):
        coverage = group.pivot(index='date', columns='policy', values='forecast')
        shared = coverage.dropna().index
        scored = group[group.date.isin(shared)]
        summary[target] = {'attempted_dates': len(coverage), 'common_dates': len(shared),
                           'overall': {}, 'since_2025': {}}
        for policy, part in scored.groupby('policy'):
            summary[target]['overall'][policy] = metrics(part)
            summary[target]['since_2025'][policy] = metrics(part[part.date >= '2025-01-01'])
    metadata = {'evaluation_start': start, 'data_policy': 'latest revised cached observations; one-step pseudo-out-of-sample',
                'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (monthly_path, weekly_path)}}
    (output/'summary.json').write_text(json.dumps({'metadata': metadata, 'targets': summary}, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))
    return result, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--monthly', type=Path, default=DATA_PROC/'labor_monthly.csv')
    parser.add_argument('--weekly', type=Path, default=DATA_PROC/'weekly_hf.parquet')
    parser.add_argument('--output', type=Path, default=BACKTEST_DIR/'labor_training_policy')
    args = parser.parse_args()
    run(args.monthly, args.weekly, args.output)
