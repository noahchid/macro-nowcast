"""Restate a saved item vector and its Fed scenario without publishing a forecast."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fed.model import predict
from fed.monitor import score_from_probs
from inflation.backtest.core_definition_validation import LegacyCoreAggregator
from inflation.models.aggregator import Aggregator, CORE_DEFINITION
from inflation.models.model_registry import build_item_configs, load_config
from inflation.nowcast.calibration_store import build_calibrator
from shared.paths import ROOT


def run(fed_report):
    history = ROOT/'data/processed/inflation_daily_nowcast_history.csv'
    model_path = ROOT/'data/processed/fed_model.json'
    report = json.loads(Path(fed_report).read_text())
    model = json.loads(model_path.read_text())
    view = report['views']['nowcast']
    if model['training_hash'] != view['training_hash']:
        raise ValueError('Saved Fed model differs from report')
    rows = pd.read_csv(history)
    row = rows[rows.date.eq(report['as_of'])].iloc[-1]
    config = load_config()
    items = build_item_configs(config)
    values = {key: float(row[key+'_fc']) for key in items}
    old, new = LegacyCoreAggregator(items, config['groups']), Aggregator(items, config['groups'])
    np.testing.assert_allclose(old.core(values), row.core)
    np.testing.assert_allclose(new.headline(values), row.headline)
    inputs = {key: value['value'] for key, value in view['inputs'].items()}
    np.testing.assert_allclose(inputs['core_cpi_yoy'], old.core(values))
    before = predict(model, inputs)
    np.testing.assert_allclose(score_from_probs(before), view['score'])
    after_inputs = {**inputs, 'core_cpi_yoy': new.core(values)}
    after = predict(model, after_inputs)
    cal = build_calibrator('core')
    result = {'scope': 'restatement of saved points; not a new observed emission',
              'as_of': report['as_of'], 'core_definition': CORE_DEFINITION,
              'core_before': old.core(values), 'core_after': new.core(values),
              'headline_unchanged': new.headline(values),
              'core_h1_interval_rebuilt': cal.interval(new.core(values), 1),
              'core_calibration_meta': cal.meta,
              'fed_score_before': score_from_probs(before), 'fed_score_after': score_from_probs(after),
              'fed_probabilities_before': before, 'fed_probabilities_after': after,
              'fed_call_before': max(before, key=before.get), 'fed_call_after': max(after, key=after.get),
              'unchanged_views': ['observed', 'market'],
              'item_forecasts': values, 'fed_inputs_before': inputs, 'fed_model': model,
              'hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [history, model_path, Path(fed_report)]}}
    output = ROOT/'results/backtest/inflation_core_v2/saved_report_impact.json'
    output.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print({k: v for k, v in result.items() if k not in ['hashes', 'item_forecasts', 'fed_inputs_before', 'fed_model']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fed_report', type=Path)
    run(parser.parse_args().fed_report)
