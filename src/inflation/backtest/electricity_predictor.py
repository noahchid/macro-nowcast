"""#30: CPI electricity index versus BLS average price as the energy predictor.

Pre-registered in docs/ELECTRICITY_PREDICTOR.md. Both arms use item 28's
release-causal replay; they differ only in the energy model's electricity input.
Research only: nothing here writes production state.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from inflation.backtest import release_causal_probability as rcp
from inflation.data.released_panel import first_release_series, first_release_targets
from inflation.data.vintage_fetch import OBSERVATION_START, load_cached
from inflation.models.model_registry import load_config
from shared.paths import BACKTEST_DIR, DATA_PROC, ROOT
from shared.signal import _json_safe
from shared.vintage import cache_receipt, read_cache

INDEX_SERIES = 'CUSR0000SEHF01'
INDEX_PATH = DATA_PROC / 'inflation_index_vintages' / f'{INDEX_SERIES}.parquet'
BASELINE, CANDIDATE = 'electricity_price_yoy', 'electricity_cpi_yoy'
KEYS = ['forecast_date', 'target_month', 'horizon']


def energy_spec_key(config):
    return 'energy_v2' if config.get('meta', {}).get('energy_model_version') == 'v2' else 'energy'


def variant_config(config):
    """Same config with the energy model's electricity predictor swapped to the CPI index."""
    out = copy.deepcopy(config)
    out.setdefault('additional_fred_series', {})['electricity_cpi'] = {'id': INDEX_SERIES, 'freq': 'monthly'}
    predictors = out['items'][energy_spec_key(out)]['model']['predictors']
    names = [p['name'] for p in predictors]
    if names.count(BASELINE) != 1:
        raise ValueError(f'Energy model must use {BASELINE} exactly once')
    for p in predictors:
        if p['name'] == BASELINE:
            p['name'] = CANDIDATE
    return out


def paired_scores(panel, base_rows, base_items, cand_rows, cand_items, targets):
    records = []
    for series in ('headline', 'core'):
        actual = targets[(targets.series == series) & targets.certified_first_release].set_index('target_month').first_release_yoy
        both = base_rows[KEYS + [f'{series}_fc']].merge(cand_rows[KEYS + [f'{series}_fc']], on=KEYS,
                                                         suffixes=('_base', '_cand'))
        both['actual'] = both.target_month.map(actual)
        both = both.dropna()
        for arm in ('base', 'cand'):
            err = both[f'{series}_fc_{arm}'] - both.actual
            records.append(dict(panel=panel, series=series, arm=arm, n=len(both), mae=float(err.abs().mean()),
                                bias=float(err.mean())))
    energy = base_items[base_items.item == 'energy'][KEYS + ['forecast', 'actual_first_release']].merge(
        cand_items[cand_items.item == 'energy'][KEYS + ['forecast']], on=KEYS, suffixes=('_base', '_cand')).dropna()
    for arm in ('base', 'cand'):
        err = energy[f'forecast_{arm}'] - energy.actual_first_release
        records.append(dict(panel=panel, series='energy', arm=arm, n=len(energy), mae=float(err.abs().mean()),
                            bias=float(err.mean())))
    return pd.DataFrame(records)


def decide(summary):
    t = summary.set_index(['panel', 'series', 'arm']).mae
    panels = summary.panel.unique()
    energy = all(t[(p, 'energy', 'cand')] < t[(p, 'energy', 'base')] for p in panels)
    headline = all(t[(p, 'headline', 'cand')] <= t[(p, 'headline', 'base')] for p in panels)
    return {'1_energy_mae_lower_both_panels': bool(energy), '2_headline_not_worse': bool(headline),
            'replace': bool(energy and headline)}


def run(output=BACKTEST_DIR / 'inflation_electricity_predictor', n_boot=200):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames, receipts = load_cached()
    frames[INDEX_SERIES] = read_cache(INDEX_PATH, INDEX_SERIES, OBSERVATION_START)
    if cache_receipt(INDEX_PATH, INDEX_SERIES).get('status') != 'verified':
        raise ValueError('CPI electricity index vintages are not verified')
    targets = first_release_targets(frames)
    item_targets = {'energy': first_release_series(frames['CPIENGSL'], 'energy')}
    base_config = load_config()
    cand_config = variant_config(base_config)
    summaries = []
    for name in ('production_frozen', 'causal_expanding'):
        panel = rcp.PANELS[name]
        base_rows, base_items, _ = rcp.run_panel(frames, panel, config=base_config, targets=targets,
                                                 item_targets=item_targets, n_boot=n_boot)
        cand_rows, cand_items, _ = rcp.run_panel(frames, panel, config=cand_config, targets=targets,
                                                 item_targets=item_targets, n_boot=n_boot)
        for label, frame in (('base_rows', base_rows), ('base_items', base_items),
                             ('cand_rows', cand_rows), ('cand_items', cand_items)):
            frame.to_csv(output / f'{name}_{label}.csv', index=False)
        summaries.append(paired_scores(name, base_rows, base_items, cand_rows, cand_items, targets))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(output / 'summary.csv', index=False)
    sources = [Path(__file__), ROOT / 'src/inflation/backtest/release_causal_probability.py',
               ROOT / 'src/inflation/config/cpi_items.yaml']
    report = {'decision': decide(summary), 'summary': summary.to_dict('records'),
              'index_vintage_sha256': cache_receipt(INDEX_PATH, INDEX_SERIES).get('sha256'),
              'input_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (output / 'report.json').write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    result = run()
    print(json.dumps(result['decision']))
    print(pd.DataFrame(result['summary']).round(4).to_string(index=False))
