"""Offline structural audit; diagnostic examples, not forecast accuracy evidence."""
import hashlib
import json
from pathlib import Path

import numpy as np

from inflation.models.aggregator import Aggregator
from inflation.models.item_model import ItemModel
from inflation.models.model_registry import build_item_configs, get_train_end, load_config
from shared.paths import ROOT


def run(output=ROOT/'results/backtest/inflation_structure_audit.json'):
    config = load_config()
    items = build_item_configs(config)
    aggregator = Aggregator(items, config['groups'])
    values = {key: 10. if cfg.group == 'food' else 0. for key, cfg in items.items()}
    # Identical dated residuals should preserve their perfect correlation in a
    # joint bootstrap; the current caller passes one RNG successively to items.
    import pandas as pd
    a, b = ItemModel(items['oer']), ItemModel(items['rent'])
    a.residuals = b.residuals = pd.Series(np.arange(100.), index=pd.date_range('2010-01-01', periods=100, freq='MS'))
    rng = np.random.default_rng(42)
    draws_a = a.bootstrap_samples(0., n_boot=10000, rng=rng)
    draws_b = b.bootstrap_samples(0., n_boot=10000, rng=rng)
    paths = ['src/inflation/config/cpi_items.yaml', 'src/inflation/models/aggregator.py',
             'src/inflation/models/item_model.py', 'src/inflation/models/model_registry.py',
             'src/inflation/data/transforms.py', 'src/inflation/nowcast/daily_engine.py',
             'src/inflation/forecast/forecaster.py', 'src/inflation/backtest/walk_forward.py',
             'src/inflation/backtest/structure_audit.py']
    report = {'scope': 'offline structural diagnostics; no refit, refresh or promotion',
              'configured_train_end': get_train_end(config), 'active_items': len(items),
              'total_weight': sum(i.weight for i in items.values()),
              'group_weights': {g: sum(i.weight for i in items.values() if i.group == g)
                                for g in config['groups']},
              'food_only_10pct_example': {'reported_core': aggregator.core(values),
                                         'expected_core_excluding_food_energy': 0.},
              'identical_residual_bootstrap_correlation': float(np.corrcoef(draws_a, draws_b)[0, 1]),
              'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    return report


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
