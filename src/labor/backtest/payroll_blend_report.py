"""Payroll baseline/blend development screen on a shared release-vintage grid.

No model refits, network calls, production cache writes or calibration changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labor.backtest.payroll_baselines import payroll_baselines
from shared.paths import ROOT
from shared.signal import _json_safe

BASELINES = ['last_change', 'mean3', 'median3', 'mean6', 'lineartrend6', 'dampedtrend']
MODELS = ['cadence', 'every_cutoff']


def build_comparison(predictions, vintages):
    data = predictions[predictions.target == 'nfp'].copy()
    for col in ['forecast_date', 'target_period', 'release_date']:
        data[col] = pd.to_datetime(data[col])
    keys = ['target_period', 'forecast_date']
    if data.duplicated(keys+['model']).any():
        raise ValueError('Duplicate payroll forecast keys')
    if (data.forecast_date >= data.release_date).any():
        raise ValueError('Payroll screen requires strictly prerelease forecasts')
    metadata = ['release_date', 'actual_first', 'days_to_release', 'production_eligible']
    for column in metadata:
        if data.groupby(keys)[column].nunique(dropna=False).gt(1).any():
            raise ValueError('Mismatched paired payroll metadata: '+column)
    grid = data.groupby(keys)[metadata].first().reset_index()
    points = data.assign(usable=data.forecast.where(data.status == 'ok')).pivot(index=keys, columns='model', values='usable')
    grid = grid.set_index(keys).join(points.reindex(columns=MODELS)).reset_index()
    rows = []
    for current in grid.sort_values(['forecast_date', 'target_period']).itertuples():
        baselines, audit = payroll_baselines(vintages, current.target_period, current.forecast_date)
        row = current._asdict(); row.pop('Index', None)
        row.update(baselines)
        row['baseline_audit'] = json.dumps(_json_safe(audit), sort_keys=True, allow_nan=False)
        for model in MODELS:
            for weight in [.25, .5]:
                row[f'{model}_mean3_{int(weight*100)}'] = (1-weight)*row[model]+weight*row['mean3']
        rows.append(row)
    return pd.DataFrame(rows)


def apply_gate(panel, months=24, minimum_gain=.05):
    """Research-only 25% baseline blend gate from released, same-horizon errors."""
    out = panel.copy()
    out['cadence_gated25'] = out.cadence
    out['gate_weight'] = 0.
    out['gate_months'] = 0
    for i, current in out.iterrows():
        history = out[(out.target_period < current.target_period)
                      & (out.forecast_date < current.forecast_date)
                      & (out.release_date < current.forecast_date)
                      & (out.days_to_release == current.days_to_release)]
        history = history[np.isfinite(history[['cadence', 'cadence_mean3_25', 'actual_first']]).all(axis=1)]
        history = history.sort_values(['target_period', 'forecast_date']).drop_duplicates('target_period', keep='last').tail(months)
        out.loc[i, 'gate_months'] = len(history)
        if len(history) < months or not np.isfinite(current.cadence_mean3_25):
            continue
        base, candidate = history.cadence-history.actual_first, history.cadence_mean3_25-history.actual_first
        if candidate.abs().mean() < (1-minimum_gain)*base.abs().mean() and (candidate**2).mean() <= (base**2).mean():
            out.loc[i, ['cadence_gated25', 'gate_weight']] = [current.cadence_mean3_25, .25]
    return out


def summarize(panel):
    policies = MODELS+BASELINES+[f'{model}_mean3_{weight}' for model in MODELS for weight in [25,50]]+['cadence_gated25']
    # A single complete panel makes every policy/window comparison genuinely paired.
    common = panel[np.isfinite(panel[policies+['actual_first']]).all(axis=1)]
    windows = {'all': pd.Series(True,index=common.index),
               '2019': common.target_period.dt.year == 2019,
               '2020_shock': common.target_period.dt.year == 2020,
               '2021_2022_recovery': common.target_period.dt.year.between(2021,2022),
               'since2023': common.target_period.dt.year >= 2023,
               'production_eligible': common.production_eligible.astype(bool)}
    rows = []
    for window, mask in windows.items():
        for horizon in ['all', 28, 14, 7, 1]:
            sample = common[mask & (True if horizon == 'all' else common.days_to_release == horizon)]
            for policy in policies:
                error = sample[policy]-sample.actual_first
                gain = abs(sample.cadence-sample.actual_first)-abs(error)
                monthly_gain = gain.groupby(sample.target_period).mean().to_numpy()
                if len(monthly_gain):
                    rng = np.random.default_rng(42)
                    boot = rng.choice(monthly_gain, size=(1000, len(monthly_gain)), replace=True).mean(axis=1)
                    low, high = np.quantile(boot, [.025,.975])
                else:
                    low, high = np.nan, np.nan
                rows.append(dict(window=window, horizon=horizon, policy=policy,
                                 dates=len(sample), months=sample.target_period.nunique(),
                                 mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()), bias=error.mean(),
                                 monthly_balanced_mae_gain=monthly_gain.mean() if len(monthly_gain) else np.nan,
                                 gain_ci95_lower=low, gain_ci95_upper=high))
    return common, pd.DataFrame(rows)


def run(output=ROOT/'results/backtest/payroll_baselines_blends'):
    output = Path(output)
    predictions_path = ROOT/'results/backtest/cadence/labor/predictions.csv'
    source_manifest_path = predictions_path.with_name('manifest.json')
    source_manifest = json.loads(source_manifest_path.read_text())
    entry = source_manifest['inputs']['raw_vintages']['PAYEMS']
    vintage_path = predictions_path.parent/entry['snapshot_path']
    if hashlib.sha256(vintage_path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('PAYEMS snapshot does not match original cadence manifest')
    sources = [predictions_path, source_manifest_path, vintage_path, Path(__file__),
               ROOT/'src/labor/backtest/payroll_baselines.py']
    frozen = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    panel = apply_gate(build_comparison(pd.read_csv(predictions_path), pd.read_parquet(vintage_path)))
    common, summary = summarize(panel)
    if frozen != {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}:
        raise ValueError('Payroll screen inputs changed during evaluation')
    output.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output/'predictions.csv',index=False)
    summary.to_csv(output/'summary.csv',index=False)
    report = {'input_grid_dates': len(panel), 'paired_dates': len(common),
              'paired_months': common.target_period.nunique(),
              'availability': {p: int(np.isfinite(panel[p]).sum()) for p in MODELS+BASELINES},
              'gate_blended_dates': int((panel.gate_weight>0).sum()),
              'hashes': frozen, 'metrics': summary.to_dict('records'),
              'limitations': ['Reused development grid and simulated refit cadence, not emitted forecasts or untouched holdout.',
                              'Same archived payroll vintage snapshot as the model replay; releases strictly before each cutoff.',
                              'First-release actuals inherited from cadence replay; initial archive availability is not an independent BLS publication audit.',
                              'Metrics use one common finite panel; excluded dates and policy availability are reported separately.',
                              'Bootstrap resamples target months, not repeated horizon rows; serial dependence/regime persistence remain.',
                              '24-month gate is a development policy, evaluated causally but not prospectively validated.',
                              'No forecast interval or threshold probability transfer to blends; no production promotion.']}
    (output/'report.json').write_text(json.dumps(_json_safe(report),sort_keys=True,indent=2,allow_nan=False))
    print(summary[(summary.horizon=='all') & summary.policy.isin(['cadence','mean3','cadence_mean3_25','cadence_gated25'])].to_string(index=False))
    return panel, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/backtest/payroll_baselines_blends')
    run(parser.parse_args().output)
