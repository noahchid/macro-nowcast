"""GDP component diagnostic using revised actuals and approximate fixed shares.

This decomposes model accounting; it does not reconstruct BEA chain weights or
claim component first-release accuracy. Missing inputs remain missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gdp.models.bridge_model import ComponentConfig
from shared.paths import ROOT


def _mapping(value):
    if isinstance(value, dict):
        return value
    return json.loads(value) if isinstance(value, str) else {}


def _number(value):
    return float(value) if value is not None else np.nan


def component_attribution(trajectory: pd.DataFrame, quarterly: pd.DataFrame,
                          configs: dict[str, ComponentConfig]):
    """Return long component rows and a checked forecast-error accounting ledger.

    With complete data, bridge error equals base weighted component errors + HF
    contribution + fixed-share aggregation gap + revised-minus-advance gap +
    model aggregation adjustment. Ensemble blending is a separate adjustment.
    """
    keys = ['quarter', 'ref_date']
    if trajectory.duplicated(keys).any():
        raise ValueError('Duplicate quarter/reference-date keys')
    components, ledger = [], []
    for _, row in trajectory.iterrows():
        period = pd.Period(row['quarter'].replace('-Q', 'Q'), freq='Q').start_time
        post = _mapping(row.get('component_forecasts'))
        hf = _mapping(row.get('hf_adjustments'))
        revised = _number(quarterly.loc[period, 'gdp_growth']) if period in quarterly.index else np.nan
        actual = quarterly.loc[period] if period in quarterly.index else pd.Series(dtype=float)
        local = []
        for key, cfg in configs.items():
            coefficient = 1. if cfg.is_contribution else cfg.weight
            forecast = _number(post.get(key))
            adjustment = _number(hf.get(key, 0.))
            base = forecast - adjustment
            truth = _number(actual.get(f'{key}_growth'))
            item = dict(quarter=row['quarter'], ref_date=row['ref_date'],
                        days_to_release=row.get('days_to_release', np.nan), component=key,
                        coefficient=coefficient,
                        units='contribution_pp' if cfg.is_contribution else 'growth_qoq_saar',
                        base_forecast=base, hf_adjustment=adjustment, post_forecast=forecast,
                        actual_revised=truth, base_contribution=coefficient * base,
                        hf_contribution=coefficient * adjustment,
                        post_contribution=coefficient * forecast,
                        actual_contribution=coefficient * truth,
                        base_error=base-truth, post_error=forecast-truth,
                        base_weighted_error=coefficient * (base-truth),
                        post_weighted_error=coefficient * (forecast-truth),
                        forecast_available=np.isfinite(forecast), actual_available=np.isfinite(truth))
            components.append(item)
            local.append(item)
        panel = pd.DataFrame(local)
        def total(column):
            return panel[column].sum(min_count=len(configs)) if len(configs) else np.nan
        base_error, hf_total = total('base_weighted_error'), total('hf_contribution')
        aggregation_gap = total('actual_contribution') - revised
        revision_gap = revised - row['actual_advance']
        model_adjustment = row['bridge'] - total('post_contribution')
        reconstructed = base_error + hf_total + aggregation_gap + revision_gap + model_adjustment
        observed = row['bridge'] - row['actual_advance']
        blend = row['nowcast'] - row['bridge']
        identity_error = reconstructed - observed
        if np.isfinite(identity_error) and abs(identity_error) > 1e-8:
            raise ValueError('Component attribution identity does not reconcile')
        ledger.append(dict(quarter=row['quarter'], ref_date=row['ref_date'],
                           days_to_release=row.get('days_to_release', np.nan),
                           base_weighted_component_error=base_error,
                           hf_contribution=hf_total,
                           fixed_share_aggregation_gap=aggregation_gap,
                           revised_minus_advance=revision_gap,
                           model_aggregation_adjustment=model_adjustment,
                           bridge_error=observed, reconstructed_bridge_error=reconstructed,
                           ensemble_blend_adjustment=blend,
                           ensemble_error=row['nowcast']-row['actual_advance'],
                           identity_error=identity_error,
                           identity_available=bool(np.isfinite(identity_error)),
                           missing_forecasts=json.dumps(panel.loc[~panel.forecast_available, 'component'].tolist()),
                           missing_actuals=json.dumps(panel.loc[~panel.actual_available, 'component'].tolist())))
    return pd.DataFrame(components), pd.DataFrame(ledger)


def summarize(components: pd.DataFrame, ledger: pd.DataFrame) -> dict:
    report = {'policy': 'Revised component actuals, approximate fixed GDP shares; not BEA chainweight contributions or first-release component validation',
              'rows': len(ledger), 'quarters': int(ledger.quarter.nunique()),
              'identity_unavailable': int((~ledger.identity_available).sum()),
              'max_abs_identity_error': float(ledger.identity_error.abs().max()), 'samples': {}}
    covid = ['2020-Q1', '2020-Q2', '2020-Q3']
    for name, subset in [('all', components), ('ex_covid', components[~components.quarter.isin(covid)]),
                         ('since_2023', components[components.quarter >= '2023-Q1'])]:
        entries = []
        for component, group in subset.groupby('component'):
            final = group.sort_values('ref_date').groupby('quarter').tail(1)
            entries.append(dict(component=component, rows=len(group), quarters=int(group.quarter.nunique()),
                                finite_forecasts=int(group.forecast_available.sum()), finite_actuals=int(group.actual_available.sum()),
                                base_weighted_mae=float(group.base_weighted_error.abs().mean()),
                                post_weighted_mae=float(group.post_weighted_error.abs().mean()),
                                post_weighted_bias=float(group.post_weighted_error.mean()),
                                hf_mean_abs_contribution=float(group.hf_contribution.abs().mean()),
                                final_per_quarter_post_weighted_mae=float(final.post_weighted_error.abs().mean())))
        report['samples'][name] = sorted(entries, key=lambda x: -x['post_weighted_mae'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', type=Path, default=ROOT/'results/backtest/gdp_components/baseline.csv')
    parser.add_argument('--quarterly', type=Path, default=ROOT/'data/processed/gdp_quarterly.csv')
    parser.add_argument('--out-dir', type=Path, default=ROOT/'results/backtest/gdp_components')
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load((ROOT/'src/gdp/config/gdp_components.yaml').read_text())
    configs = {k: ComponentConfig.from_yaml(k, value) for k, value in config['components'].items()}
    trajectory = pd.read_csv(args.trajectory, parse_dates=['ref_date'])
    quarterly = pd.read_csv(args.quarterly, index_col='date', parse_dates=True)
    components, ledger = component_attribution(trajectory, quarterly, configs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    components.to_csv(args.out_dir/'component_errors.csv', index=False)
    ledger.to_csv(args.out_dir/'attribution_ledger.csv', index=False)
    summary = summarize(components, ledger)
    (args.out_dir/'component_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
