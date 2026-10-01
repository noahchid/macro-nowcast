"""#26: the candidate replaces production HF adjustments; it is not stacked on top."""
import json
import pandas as pd
import pytest
from gdp.backtest.hf_headline_effect import headline_arms, unit_weights


def test_candidate_replaces_production_adjustments_with_unit_weights():
    units = unit_weights({'pce_services': {'weight': .45}, 'net_exports': {'weight': -.03, 'units': 'contribution'},
                          'residential_investment': {'weight': .04}})
    assert units == {'pce_services': .45, 'net_exports': 1.0, 'residential_investment': .04}
    q, d = pd.Timestamp('2024-01-01'), pd.Timestamp('2024-02-01')
    grid = pd.DataFrame([dict(quarter=q, ref_date=d, actual_advance=2.0, nowcast=3.0, bridge_weight=.5,
                              hf_adjustments=json.dumps({'pce_services': 1.0, 'residential_investment': -2.0}))])
    causal = pd.DataFrame([dict(forecast_date=d, target_quarter=q, component='pce_services', baseline=1.0, gated=1.4),
                           dict(forecast_date=d, target_quarter=q, component='net_exports', baseline=.2, gated=.2)])
    row = headline_arms(grid, causal, units).iloc[0]
    d_prod = .45 * 1.0 + .04 * -2.0            # production adjusts services and residential
    d_cand = .45 * .4                          # candidate adjusts services only
    assert row.no_hf == pytest.approx(3.0 - .5 * d_prod)
    assert row.candidate == pytest.approx(3.0 + .5 * (d_cand - d_prod))
    assert row.candidate_adjusts
