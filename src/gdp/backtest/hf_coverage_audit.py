"""Offline coverage and paired gate audit using existing research archives."""
import hashlib
import json

import pandas as pd

from shared.paths import ROOT


def run():
    base = ROOT/'results/backtest/gdp_hf_causal'
    panel_path = base/'panel.csv'
    archive = ROOT/'results/backtest/gdp_vintages/input_cache/BAMLC0A0CM.csv'
    panel, spread = pd.read_csv(panel_path), pd.read_csv(archive)
    keys = ['component', 'target_quarter', 'forecast_date']
    old_path, new_path = base/'comparison/predictions.csv', base/'shared_gate/predictions.csv'
    old, new = pd.read_csv(old_path), pd.read_csv(new_path)
    paired = old[keys+['gated']].merge(new[keys+['gated']], on=keys, how='outer',
                                       validate='one_to_one', indicator=True)
    if not paired['_merge'].eq('both').all():
        raise ValueError('Gate comparison forecast grids differ')
    missing = panel[panel.baseline.isna()]
    paths = [panel_path, archive, archive.with_suffix('.manifest.json'), old_path, new_path]
    report = {
        'source': 'cached completed ALFRED retrieval; no new download',
        'credit_spread': {'rows': len(spread), 'first_observation': spread.date.min(),
                          'first_archived_release': spread.realtime_start.min(),
                          'last_observation': spread.date.max()},
        'missing_baselines': missing.groupby(['component', 'horizon']).size().rename('rows').reset_index().to_dict('records'),
        'baseline_types': panel.groupby(['component', 'horizon', 'baseline_kind']).size().rename('rows').reset_index().to_dict('records'),
        'comparison': {'rows': len(paired),
                       'changed_gated_predictions': int((paired.gated_x != paired.gated_y).sum()),
                       'gated_adjustments': int(new.gate_selected.notna().sum())},
        'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (base/'coverage_audit.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')
    return report


if __name__ == '__main__':
    run()
