"""Paired legacy/correct core replay; latest-data research, not vintage validation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inflation.backtest.walk_forward import run_backtest
from inflation.models.aggregator import Aggregator, CORE_DEFINITION
from inflation.models.model_registry import load_config
from shared.paths import ROOT


class LegacyCoreAggregator(Aggregator):
    CORE_EXCLUDED_GROUPS = frozenset({'energy'})


def run():
    source = ROOT/'data/processed/inflation_monthly.csv'
    config_path = ROOT/'src/inflation/config/cpi_items.yaml'
    output = ROOT/'results/backtest/inflation_core_v2'
    inputs = [source, config_path, Path(__file__),
              ROOT/'src/inflation/backtest/walk_forward.py',
              ROOT/'src/inflation/models/aggregator.py',
              ROOT/'src/inflation/models/item_model.py',
              ROOT/'src/inflation/data/transforms.py',
              ROOT/'src/inflation/forecast/forecaster.py']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    macro = pd.read_csv(source, index_col='date', parse_dates=True)
    config = load_config()
    old = run_backtest(macro, config, n_boot=1000, aggregator_class=LegacyCoreAggregator)
    new = run_backtest(macro, config, n_boot=1000)
    keys = ['train_end', 'forecast_date', 'horizon']
    pd.testing.assert_frame_equal(old[keys], new[keys])
    np.testing.assert_allclose(old.predicted_headline, new.predicted_headline, rtol=0, atol=0)
    np.testing.assert_allclose(old.headline_lower, new.headline_lower, rtol=0, atol=0)
    new['core_definition'] = CORE_DEFINITION
    old['core_definition'] = 'legacy_energy_only'
    metrics = []
    for label, mask in [('all', np.ones(len(new), dtype=bool)),
                         ('since2023', new.forecast_date >= '2023-01-01')]:
        for h in (1, 2, 3):
            for name, frame in [('legacy', old), ('corrected', new)]:
                data = frame[mask & frame.horizon.eq(h)]
                errors = data.predicted_core-data.actual_core
                metrics.append({'window': label, 'horizon': h, 'definition': name,
                                'n': len(data), 'mae': float(errors.abs().mean()),
                                'bias': float(errors.mean()),
                                'bootstrap_coverage': float(data.in_interval_core.mean()),
                                'bootstrap_width': float((data.core_upper-data.core_lower).mean())})
    if hashes != {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}:
        raise ValueError('Inputs changed during replay')
    output.mkdir(parents=True, exist_ok=True)
    new.to_csv(output/'walkforward_results.csv', index=False)
    old.to_csv(output/'legacy_comparison.csv', index=False)
    pd.DataFrame(metrics).to_csv(output/'summary.csv', index=False)
    report = {'core_definition': CORE_DEFINITION, 'rows': len(new),
              'headline_points_and_bootstrap_bands_unchanged': True,
              'hashes': hashes, 'metrics': metrics,
              'output_sha256': hashlib.sha256((output/'walkforward_results.csv').read_bytes()).hexdigest(),
              'limitations': ['Current revised data, not release-vintage inputs.',
                              'Expanding origin fits, not the frozen live training policy.',
                              'Existing component taxonomy and bootstrap limitations retained.',
                              'Rebuilt core errors repair definition compatibility only; no accuracy promotion.',
                              'Headline calibration source unchanged; legacy core recaps excluded.']}
    (output/'report.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == '__main__':
    run()
