"""Reproduce HF component attribution and residential raw coefficient diagnostics.

Strict prerelease rows only. Revised component outcomes and approximate shares;
this holds fitted component forecasts fixed, not an ensemble-policy backtest.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.data.transforms import build_bridge_quarterly
from gdp.nowcast.hf_adjust import HFAdjuster, build_hf_quarterly, component_feature_map
from gdp.backtest.nowcast_trajectory import _mask_monthly, _mask_daily
from gdp.backtest.component_attribution import component_attribution
from shared.paths import ROOT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', type=Path, default=ROOT / 'docs/gdp-component-validation/selected.csv')
    parser.add_argument('--monthly', type=Path, default=ROOT / 'data/processed/gdp_monthly.csv')
    parser.add_argument('--quarterly', type=Path, default=ROOT / 'data/processed/gdp_quarterly.csv')
    parser.add_argument('--daily', type=Path, default=ROOT / 'data/processed/gdp_daily_hf.parquet')
    parser.add_argument('--components', type=Path, default=ROOT / 'src/gdp/config/gdp_components.yaml')
    parser.add_argument('--daily-config', type=Path, default=ROOT / 'src/gdp/config/daily_sources.yaml')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/backtest/gdp_hf/diagnosis')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    traj = pd.read_csv(args.trajectory, parse_dates=['ref_date', 'training_last_released_quarter'])
    traj = traj[traj.days_to_release > 0]
    macro = pd.read_csv(args.monthly, index_col='date', parse_dates=True)
    quarterly = pd.read_csv(args.quarterly, index_col='date', parse_dates=True)
    daily = pd.read_parquet(args.daily)
    config = yaml.safe_load(args.components.read_text())
    dailycfg = yaml.safe_load(args.daily_config.read_text())
    cfg = ComponentConfig.from_yaml('residential_investment', config['components']['residential_investment'])
    excluded = config['meta']['exclude_quarters']
    hf_full = build_hf_quarterly(daily, dailycfg)
    features = {'residential_investment': component_feature_map(dailycfg)['residential_investment']}
    cache = {}
    rows = []
    for _, r in traj.iterrows():
        Q = pd.Period(r.quarter.replace('-Q', 'Q'), freq='Q').start_time
        m = _mask_monthly(macro, r.ref_date)
        m = m.loc[m.index < Q + pd.offsets.QuarterBegin(startingMonth=1)]
        end = r.training_last_released_quarter
        key = (end, m.index.max())
        if key not in cache:
            panel = build_bridge_quarterly(m).join(quarterly, how='left')
            model = BridgeModel(cfg, exclude_quarters=excluded)
            model.fit(panel, train_end=str(end))
            adjuster = HFAdjuster(ridge_alpha=5.0, clip_pp=1.5).fit(hf_full, {'residential_investment': model.residuals_clean}, features, exclude_quarters=excluded, train_end=str(end))
            cache[key] = adjuster
        adjuster = cache[key]
        hfq = build_hf_quarterly(_mask_daily(daily, r.ref_date), dailycfg)
        vals = hfq.loc[Q]
        betas = adjuster.coefs.get('residential_investment', {})
        raw = 0.0
        d = {'quarter': r.quarter, 'ref_date': r.ref_date, 'days_to_release': r.days_to_release}
        for f, b in betas.items():
            z = (vals[f] - adjuster.component_means.get('residential_investment', adjuster.means)[f]) / adjuster.component_stds.get('residential_investment', adjuster.stds)[f]
            contribution = b * z
            raw += contribution
            d[f + '_beta'] = b
            d[f + '_z'] = z
            d[f + '_contribution'] = contribution
        d.update(raw_nudge=raw, clipped_nudge=np.clip(raw, -1.5, 1.5), saved_nudge=json.loads(r.hf_adjustments).get('residential_investment', 0))
        rows.append(d)
    result = pd.DataFrame(rows)
    result.to_csv(out / 'residential_raw.csv', index=False)
    # A static artifact makes persistent saturation visible without hiding raw sizes.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    recent = result[result.quarter >= '2023-Q1'].sort_values('ref_date')
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(recent.ref_date, recent.raw_nudge, label='Raw adjustment', color='#677f95')
    ax.plot(recent.ref_date, recent.clipped_nudge, label='Applied adjustment', color='#175b57')
    ax.axhline(-1.5, color='#af6652', linestyle='--', linewidth=1, label='Safety cap ±1.5')
    ax.axhline(1.5, color='#af6652', linestyle='--', linewidth=1)
    ax.axhline(0, color='#cccccc', linewidth=.7)
    ax.set(title='Residential HF adjustment: raw signal versus safety cap',
           ylabel='Residential growth percentage points', xlabel='Forecast date')
    ax.set_ylim(top=2.5)
    ax.legend(frameon=False, ncols=3, loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / 'residential_cap.png', dpi=160)
    plt.close(fig)
    configs = {k: ComponentConfig.from_yaml(k, value) for k, value in config['components'].items()}
    component_rows, ledger = component_attribution(traj, quarterly, configs)
    component_rows.to_csv(out / 'components.csv', index=False)
    ledger.to_csv(out / 'ledger.csv', index=False)
    diagnosis = summarize(component_rows)
    diagnosis['residential_reconstruction'] = {'rows': len(result), 'isolated_fits': len(cache), 'max_clipped_reproduction_gap': float((result.clipped_nudge - result.saved_nudge).abs().max()), 'note': 'Raw reconstruction uses current model code and explicit legacy alpha5/clip1.5; nonzero gap means it does not reproduce the source replay.'}
    paths = [args.trajectory, args.monthly, args.quarterly, args.daily, args.components, args.daily_config, Path(__file__), ROOT / 'src/gdp/nowcast/hf_adjust.py', ROOT / 'src/gdp/models/bridge_model.py']
    def _label(p):  # repo-relative, so receipts carry no local directory names
        return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    diagnosis['sha256_inputs_and_code'] = {_label(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out / 'diagnosis.json').write_text(json.dumps(diagnosis, indent=2))
    print(json.dumps(diagnosis['residential_reconstruction'], indent=2))

def summarize(components):
    components = components.copy()
    components['improvement'] = components.base_weighted_error.abs() - components.post_weighted_error.abs()
    components['at_cap'] = np.isclose(components.hf_adjustment.abs(), 1.5, atol=1e-10)
    components['active'] = components.hf_adjustment.abs() > 1e-12
    report = {'policy': 'Strict days_to_release > 0; revised component actuals and approximate GDP shares; fixed-forecast attribution, not refitted policy replay.', 'samples': {}}
    covid = ['2020-Q1', '2020-Q2', '2020-Q3']
    for name, subset in [('all', components), ('development_ex_covid', components[(components.quarter < '2023-Q1') & ~components.quarter.isin(covid)]), ('since_2023', components[components.quarter >= '2023-Q1'])]:
        entries = []
        for key, group in subset.groupby('component'):
            active = group[group.active]
            capped = group[group.at_cap]
            final = group.sort_values('ref_date').groupby('quarter').tail(1)
            entries.append(dict(component=key, rows=len(group), quarters=int(group.quarter.nunique()), active_rows=len(active), cap_rows=len(capped), cap_share_all=float(group.at_cap.mean()), cap_share_active=float(active.at_cap.mean()) if len(active) else None, base_weighted_mae=float(group.base_weighted_error.abs().mean()), post_weighted_mae=float(group.post_weighted_error.abs().mean()), mae_improvement=float(group.improvement.mean()), helpful_active_fraction=float((active.improvement > 1e-12).mean()) if len(active) else None, mean_hf_gdp_contribution=float(group.hf_contribution.mean()), mean_abs_hf_gdp_contribution=float(group.hf_contribution.abs().mean()), cap_row_mae_improvement=float(capped.improvement.mean()) if len(capped) else None, final_per_quarter_mae_improvement=float(final.improvement.mean()), final_per_quarter_cap_fraction=float(final.at_cap.mean())))
        report['samples'][name] = entries
    return report
if __name__ == '__main__':
    main()
