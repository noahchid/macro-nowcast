"""#35: clip and range-gate act only on inputs outside the fit's training range."""
import numpy as np
import pandas as pd
import pytest
from gdp.backtest.government_robustness import robust_forecasts
from gdp.models.bridge_model import ComponentConfig


def panel(shock=None, n=40, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range('2010-01-01', periods=n, freq='QS')
    emp = rng.normal(0.05, 0.1, n)
    fed = rng.normal(1.0, 2.0, n)
    growth = 1.0 + 3.0 * emp + 0.2 * fed + rng.normal(0, .3, n)
    frame = pd.DataFrame({'gov_employment_mom': emp, 'federal_expenditures_qoq': fed,
                          'government_growth': growth}, index=idx)
    if shock is not None:
        frame.loc[idx[-1], 'gov_employment_mom'] = shock
        frame.loc[idx[-1], 'government_growth'] = np.nan
    return frame


def config():
    return ComponentConfig.from_yaml('government', {
        'label': 'Government', 'target_col': 'government_growth', 'weight': .17, 'group': 'government',
        'model': {'type': 'multivariate', 'predictors': [
            {'name': 'gov_employment', 'transform': 'mom', 'lag': 0},
            {'name': 'federal_expenditures', 'freq': 'quarterly', 'transform': 'qoq', 'lag': 0},
            {'name': '_ar1', 'lag': 1}]}})


def test_in_range_inputs_leave_safeguards_identical():
    data = panel(shock=0.05)
    quarter, train_end = data.index[-1], data.index[-2]
    out = robust_forecasts(data, quarter, train_end, config(), [])
    assert out['out_of_range'] == []
    assert out['clip'] == pytest.approx(out['primary'])
    assert out['range_gate'] == pytest.approx(out['primary'])


def test_out_of_range_employment_is_clipped_or_gated():
    data = panel(shock=5.0)
    quarter, train_end = data.index[-1], data.index[-2]
    out = robust_forecasts(data, quarter, train_end, config(), [])
    assert out['out_of_range'] == ['gov_employment_lag0']
    assert abs(out['clip'] - out['primary']) > 1        # employment pulled back to its training max
    assert out['range_gate'] == pytest.approx(data.government_growth.iloc[-5:-1].mean())
    assert np.isfinite(out['no_fiscal'])


def test_headline_replaces_replay_government_forecast():
    import json
    from gdp.backtest.government_robustness import headline_arms
    rows = pd.DataFrame([dict(quarter='2020-Q3', ref_date='2020-09-02', out_of_range_count=1,
                              primary=27.9, clip=10.0, range_gate=2.0, no_fiscal=8.0)])
    replay = pd.DataFrame([dict(quarter='2020-07-01', ref_date='2020-09-02', nowcast=20.0, bridge_weight=.5,
                                actual_advance=33.1, component_forecasts=json.dumps({'government': 27.0}))])
    arms = headline_arms(rows, replay, .17).iloc[0]
    assert arms.current == 20.0
    assert arms.primary == pytest.approx(20.0 + .5 * .17 * (27.9 - 27.0))
    assert arms.range_gate == pytest.approx(20.0 + .5 * .17 * (2.0 - 27.0))
