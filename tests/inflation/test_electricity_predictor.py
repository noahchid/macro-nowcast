"""#30: the variant config swaps only the energy model's electricity predictor."""
import pandas as pd
import pytest
from inflation.backtest.electricity_predictor import (BASELINE, CANDIDATE, INDEX_SERIES, decide,
                                                      energy_spec_key, variant_config)
from inflation.data.fred_fetcher import _collect_fred_series
from inflation.models.model_registry import load_config


def test_variant_swaps_only_the_electricity_predictor():
    base = load_config()
    cand = variant_config(base)
    key = energy_spec_key(base)
    before = [(p['name'], p.get('lag')) for p in base['items'][key]['model']['predictors']]
    after = [(p['name'], p.get('lag')) for p in cand['items'][key]['model']['predictors']]
    assert [a for a in after if a[0] != CANDIDATE] == [b for b in before if b[0] != BASELINE]
    assert (CANDIDATE, dict(before)[BASELINE]) in after
    assert _collect_fred_series(cand)[0]['electricity_cpi'] == INDEX_SERIES
    assert BASELINE in [p['name'] for p in base['items'][key]['model']['predictors']]   # base untouched


def test_decision_requires_energy_gain_on_both_panels_and_no_headline_loss():
    rows = []
    for panel in ('production_frozen', 'causal_expanding'):
        rows += [dict(panel=panel, series='energy', arm='base', mae=2.0), dict(panel=panel, series='energy', arm='cand', mae=1.9),
                 dict(panel=panel, series='headline', arm='base', mae=.2), dict(panel=panel, series='headline', arm='cand', mae=.2)]
    assert decide(pd.DataFrame(rows))['replace']
    rows[1]['mae'] = 2.1
    assert not decide(pd.DataFrame(rows))['replace']
