"""#26: headline effect of the causal HF candidate versus production's HF layer.

The vintage replay nowcasts already include production HF adjustments, while the
causal research baseline has none. Three arms on the same replay dates:
  current   — the replayed production nowcast;
  no_hf     — production HF adjustments removed;
  candidate — production HF adjustments replaced by the gated causal ones.
Ensemble weights are held fixed (bridge weight times the component change).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from shared.paths import ROOT

GRID = ROOT / 'results/backtest/gdp_vintages/predictions.csv'
CAUSAL = ROOT / 'results/backtest/gdp_hf_causal/shared_gate/predictions.csv'
OUTPUT = ROOT / 'results/backtest/gdp_hf_causal/headline_effect'
ARMS = ('current', 'no_hf', 'candidate')


def unit_weights(components):
    """Headline weight per component: expenditure share, or 1 for contribution units."""
    return {k: (1.0 if v.get('units') == 'contribution' else float(v['weight'])) for k, v in components.items()}


def headline_arms(grid, causal, units):
    causal = causal.assign(cand_adj=causal.gated - causal.baseline)
    cand = causal.pivot_table(index=['forecast_date', 'target_quarter'], columns='component',
                              values='cand_adj', aggfunc='first')
    rows = []
    for r in grid.itertuples():
        prod = json.loads(r.hf_adjustments) if isinstance(r.hf_adjustments, str) else {}
        key = (r.ref_date, r.quarter)
        adjustments = cand.loc[key].dropna().to_dict() if key in cand.index else {}
        weight = r.bridge_weight if np.isfinite(r.bridge_weight) else 0.
        d_prod = sum(units[k] * v for k, v in prod.items())
        d_cand = sum(units[k] * v for k, v in adjustments.items())
        rows.append(dict(quarter=r.quarter, ref_date=r.ref_date, actual=r.actual_advance, current=r.nowcast,
                         no_hf=r.nowcast - weight * d_prod, candidate=r.nowcast + weight * (d_cand - d_prod),
                         candidate_adjusts=abs(d_cand) > 1e-12))
    return pd.DataFrame(rows)


def summarize(arms):
    records = []
    for window, mask in (('all', arms.quarter.notna()), ('since2023', arms.quarter >= pd.Timestamp('2023-01-01')),
                         ('candidate_adjusts', arms.candidate_adjusts)):
        part = arms[mask & np.isfinite(arms.actual)]
        for arm in ARMS:
            err = part[arm] - part.actual
            records.append(dict(window=window, arm=arm, n=len(part), mae=float(err.abs().mean()),
                                rmse=float(np.sqrt((err ** 2).mean())), bias=float(err.mean())))
    return pd.DataFrame(records)


def run(output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    components = yaml.safe_load((ROOT / 'src/gdp/config/gdp_components.yaml').read_text())['components']
    grid = pd.read_csv(GRID, parse_dates=['quarter', 'ref_date'])
    causal = pd.read_csv(CAUSAL, parse_dates=['target_quarter', 'forecast_date'])
    arms = headline_arms(grid, causal, unit_weights(components))
    summary = summarize(arms)
    arms.to_csv(output / 'arms.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    return summary


if __name__ == '__main__':
    print(run().round(3).to_string(index=False))
