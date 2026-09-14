"""Trace raw versus clipped HF nudges and preserve unscaled historical behavior."""
import json
from gdp.models.ensemble import EnsembleCombiner
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from gdp.nowcast.hf_adjust import HFAdjuster
from gdp.nowcast.daily_engine import DailyNowcastEngine


def adjuster(scales=None):
    model = HFAdjuster(component_scales=scales)
    model.coefs = {'goods': {'x': 2., 'y': -1.}}
    model.means = {'x': 10., 'y': 5.}
    model.stds = {'x': 2., 'y': 1.}
    return model


def test_default_math_matches_prior_formula_and_explains_clipping():
    model = adjuster()
    for row in ({'x': 12., 'y': 4.}, {'x': 8., 'y': 6.}, {'x': 11., 'y': 5.5}):
        raw = 2. * ((row['x'] - 10.) / 2.) - (row['y'] - 5.)
        expected = float(np.clip(raw, -1.5, 1.5))
        adjusted, applied, changes = model.adjust({'goods': 3.}, row)
        assert changes['goods'] == expected and adjusted['goods'] == 3. + expected
        assert applied['goods']
        diag = model.last_diagnostics['goods']
        assert diag['raw'] == diag['scaled'] == raw
        assert sum(diag['feature_contributions'].values()) == raw
        assert diag['applied'] == expected
        assert diag['clipped'] == (abs(raw) > 1.5)
        json.dumps(diag, allow_nan=False)


def test_scaling_occurs_before_cap_and_round_trips():
    model = adjuster({'goods': .25})
    _, _, changes = model.adjust({'goods': 3.}, {'x': 12., 'y': 4.})
    assert changes['goods'] == .75  # 3 * .25, not capped 1.5 * .25
    diag = model.last_diagnostics['goods']
    assert diag['raw'] == 3. and diag['scaled'] == .75 and not diag['clipped']
    restored = HFAdjuster.from_dict(model.to_dict())
    assert restored.adjust({'goods': 3.}, {'x': 12., 'y': 4.})[2] == changes
    old_state = model.to_dict(); old_state.pop('component_scales')
    assert HFAdjuster.from_dict(old_state).component_scales == {}
    configured = HFAdjuster.from_config({'hf_adjustment': {'component_scales': {'goods': 0.}}})
    assert configured.component_scales == {'goods': 0.}
    zero = adjuster({'goods': 0.})
    adjusted, applied, changes = zero.adjust({'goods': 3.}, {'x': 12., 'y': 4.})
    assert adjusted['goods'] == 3. and not applied['goods'] and changes == {}
    assert zero.last_diagnostics['goods']['status'] == 'disabled'


@pytest.mark.parametrize('scale', [-.1, 1.1, np.nan, np.inf, None, 'bad'])
def test_invalid_scale_rejected(scale):
    with pytest.raises(ValueError, match='between 0 and 1'):
        HFAdjuster(component_scales={'goods': scale})


def test_nonfinite_features_and_bad_fit_statistics_never_poison_forecast():
    model = adjuster()
    adjusted, _, changes = model.adjust({'goods': 3.}, {'x': np.inf, 'y': 4.})
    assert adjusted['goods'] == 4. and changes == {'goods': 1.}
    assert model.last_diagnostics['goods']['skipped_features'] == ['x']
    model.stds['y'] = 0.
    assert model.adjust({'goods': 3.}, {'x': np.nan, 'y': 4.})[0] == {'goods': 3.}
    assert model.last_diagnostics['goods']['status'] == 'no_usable_features'
    assert model.adjust({'goods': 3.}, None)[2] == {}
    assert model.last_diagnostics == {}
    model.adjust({'goods': np.inf}, {'x': 12.})
    assert model.last_diagnostics['goods']['status'] == 'nonfinite_forecast'


def test_engine_exposes_diagnostics_and_clears_previous_run(monkeypatch):
    today = pd.Timestamp('2026-07-01')
    model = Mock(last_release_fallback=False)
    model.forecast_one.return_value = 3.
    model.bootstrap_samples.side_effect = lambda point, n_boot, rng: np.full(n_boot, point)
    factor = Mock(_indicator_cols=["x"])
    factor.predict.return_value = 4.
    factor.bootstrap_samples.side_effect = lambda point, n_boot, rng: np.full(n_boot, point)
    aggregator = SimpleNamespace(headline=lambda values: values['goods'], aggregate_samples=lambda values: values['goods'])
    ensemble = EnsembleCombiner()
    hf = adjuster()
    monkeypatch.setattr('gdp.nowcast.hf_adjust.build_hf_quarterly', lambda *args: pd.DataFrame({'x': [12.], 'y': [4.]}, index=[today]))
    engine = DailyNowcastEngine({'goods': model}, factor, ensemble, aggregator, {}, hf_adjuster=hf)
    frame = pd.DataFrame({'x': [1.]}, index=[today])
    first = engine.compute_nowcast(frame, frame, frame, today, n_boot=10)
    assert first.hf_diagnostics['goods']['raw'] == 3.
    assert first.hf_diagnostics['goods']['clipped']
    empty = engine.compute_nowcast(frame, frame, pd.DataFrame(), today, n_boot=10)
    assert empty.hf_diagnostics == {} and hf.last_diagnostics == {}
    assert first.hf_diagnostics['goods']['raw'] == 3.


def test_fit_ignores_infinite_training_observations_without_mutating_inputs():
    index = pd.date_range('2010-01-01', periods=24, freq='QS')
    panel = pd.DataFrame({'x': np.arange(24, dtype=float)}, index=index)
    residual = pd.Series(np.sin(np.arange(24)), index=index)
    panel.iloc[3, 0] = np.inf
    residual.iloc[7] = -np.inf
    original = panel.copy(deep=True)
    model = HFAdjuster(min_obs=8).fit(panel, {'goods': residual}, {'goods': ['x']})
    assert np.isfinite(model.component_means['goods']['x']) and np.isfinite(model.component_stds['goods']['x'])
    assert np.isfinite(model.coefs['goods']['x'])
    assert np.isfinite(model.adjust({'goods': 3.}, {'x': 4.})[0]['goods'])
    pd.testing.assert_frame_equal(panel, original)


def test_quarterly_pct_changes_do_not_fill_missing_reference_quarters():
    from gdp.nowcast.hf_adjust import build_hf_quarterly
    index = pd.date_range('2020-01-01', periods=6, freq='QS')
    daily = pd.DataFrame({'monthly_change': [100., np.nan, 120., 130., 140., 150.],
                          'annual_change': [100., np.nan, 120., 130., 140., 150.]}, index=index)
    config = {'daily_fred': {'monthly_change': {'transform': 'mom'},
                             'annual_change': {'transform': 'yoy'}},
              'predictor_component_map': {'mom_feature': {'daily_series': 'monthly_change'},
                                           'yoy_feature': {'daily_series': 'annual_change'}}}
    result = build_hf_quarterly(daily, config)
    assert pd.isna(result.loc[index[1], 'mom_feature'])
    assert pd.isna(result.loc[index[2], 'mom_feature'])
    assert pd.isna(result.loc[index[5], 'yoy_feature'])
    assert result.loc[index[4], 'yoy_feature'] == pytest.approx(40.)
