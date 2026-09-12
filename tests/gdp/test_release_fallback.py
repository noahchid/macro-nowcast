"""Missing current-quarter releases use a fitted legacy bridge, not stale proxies."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.nowcast.daily_engine import DailyNowcastEngine


def fitted():
    rng = np.random.default_rng(72)
    index = pd.date_range('2010-01-01', periods=50, freq='QS')
    frame = pd.DataFrame({'release': rng.normal(size=50), 'legacy': rng.normal(size=50)}, index=index)
    frame['goods_growth'] = 1 + 2 * frame.release + 0.2 * frame.legacy + rng.normal(0, 0.1, 50)
    cfg = ComponentConfig('goods', 'Goods', 1, .2, 'consumption', 'multivariate',
        predictors=[{'name': 'release', 'source': 'quarterly_release', 'lag': 0}],
        release_fallback_predictors=[{'name': 'legacy', 'lag': 0}])
    model = BridgeModel(cfg)
    assert model.fit(frame, str(index[-2].date()))
    return model, frame, index[-1]


@pytest.mark.parametrize('missing', [np.nan, np.inf, -np.inf])
def test_missing_release_selects_legacy_and_its_bootstrap(missing):
    model, frame, today = fitted()
    frame.loc[today, 'release'] = missing
    backup = model.release_fallback_model
    expected = backup.forecast_one(frame, today)
    actual = model.forecast_one(frame, today)
    assert np.isfinite(actual) and actual == pytest.approx(expected)
    assert model.last_release_fallback
    np.testing.assert_array_equal(
        model.bootstrap_samples(actual, n_boot=25, rng=np.random.default_rng(10)),
        backup.bootstrap_samples(expected, n_boot=25, rng=np.random.default_rng(10)))
    frame.loc[today, 'release'] = 3.0
    assert model.forecast_one(frame, today) == pytest.approx(model.predict_value({'release_lag0': 3.0}))
    assert not model.last_release_fallback


def test_missing_quarter_uses_legacy_and_yaml_parses_backup():
    model, frame, today = fitted()
    assert np.isfinite(model.forecast_one(frame.drop(index=today), today))
    assert model.last_release_fallback
    cfg = ComponentConfig.from_yaml('goods', {'model': {'release_fallback_predictors': [{'name': 'legacy'}]}})
    assert cfg.release_fallback_predictors == [{'name': 'legacy'}]
    assert not model.release_fallback_model.config.release_fallback_predictors


def test_hf_adjustment_skips_only_components_using_release_backup(monkeypatch):
    model, frame, today = fitted()
    frame.loc[today, 'release'] = np.nan
    fallback_value = model.release_fallback_model.forecast_one(frame, today)
    ordinary = Mock(last_release_fallback=False)
    ordinary.forecast_one.return_value = 5.0
    ordinary.bootstrap_samples.side_effect = lambda point, n_boot, rng: np.full(n_boot, point)
    factor = Mock(_indicator_cols=list(frame.columns))
    factor.predict.return_value = 4.0
    factor.bootstrap_samples.side_effect = lambda point, n_boot, rng: np.full(n_boot, point)
    aggregator = SimpleNamespace(headline=lambda values: sum(values.values()), aggregate_samples=lambda values: sum(values.values()))
    ensemble = SimpleNamespace(combine=lambda b, f: (b + f) / 2, combine_samples=lambda b, f: (b + f) / 2)
    hf = Mock()
    hf.adjust.side_effect = lambda values, row: ({k: v + 1 for k, v in values.items()}, {k: True for k in values}, {k: 1. for k in values})
    monkeypatch.setattr('gdp.nowcast.hf_adjust.build_hf_quarterly', lambda *args: pd.DataFrame({'x': [1.]}, index=[today]))
    engine = DailyNowcastEngine({'goods': model, 'ordinary': ordinary}, factor, ensemble, aggregator, {}, hf_adjuster=hf)
    result = engine.compute_nowcast(frame, frame, pd.DataFrame({'x': [1.]}, index=[today]), today, n_boot=20)
    assert result.component_forecasts['goods'] == pytest.approx(fallback_value)
    assert result.component_forecasts['ordinary'] == 6.0
    assert set(hf.adjust.call_args.args[0]) == {'ordinary'}
    assert result.release_fallbacks == {'goods': True, 'ordinary': False}
    assert result.hf_adjustments == {'ordinary': 1.0}
    assert not result.component_is_daily_updated['goods']


def test_legacy_pickle_without_new_attributes_keeps_existing_forecast():
    model, frame, today = fitted()
    expected = model.forecast_one(frame, today)
    del model.release_fallback_model
    del model.last_release_fallback
    del model.config.release_fallback_predictors
    assert model.forecast_one(frame, today) == pytest.approx(expected)
    assert not model.last_release_fallback
    assert np.isfinite(model.bootstrap_samples(expected, n_boot=10)).all()
