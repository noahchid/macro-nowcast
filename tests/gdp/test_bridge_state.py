"""Bridge models and the engine expose the features/coefficients behind forecasts."""
import pickle

import numpy as np
import pandas as pd
import pytest

from tests.gdp.test_release_fallback import fitted


def _reproduce(model, features):
    coef = model.coefficients()
    return coef["const"] + sum(coef[c] * v for c, v in features.items())


def test_state_reproduces_forecast():
    m, frame, today = fitted()
    fc = m.forecast_one(frame, today)
    assert abs(fc - _reproduce(m, m.last_features)) < 1e-12
    assert m.last_model_kind == "main"
    assert m.last_feature_predictors == {"release_lag0": "release"}


def test_release_fallback_state_comes_from_backup():
    m, frame, today = fitted()
    frame.loc[today, "release"] = np.nan
    fc = m.forecast_one(frame, today)
    assert m.last_model_kind == "release_fallback"
    assert "legacy_lag0" in m.last_features
    assert abs(fc - _reproduce(m, m.last_features)) < 1e-12
    frame.loc[today, "release"] = 3.0
    m.forecast_one(frame, today)
    assert m.last_model_kind == "main"


def test_old_pickle_still_forecasts_and_exposes_state():
    m, frame, today = fitted()
    before = m.forecast_one(frame, today)
    for attr in ("last_features", "last_feature_predictors", "last_model_kind"):
        m.__dict__.pop(attr, None)
    m2 = pickle.loads(pickle.dumps(m))
    assert m2.forecast_one(frame, today) == before
    assert m2.last_model_kind == "main"


def test_engine_bridge_state_matches_component_forecasts(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from gdp.models.ensemble import EnsembleCombiner
    from gdp.nowcast.daily_engine import DailyNowcastEngine

    model, frame, today = fitted()
    frame.loc[today, "release"] = np.nan
    ordinary, _, _ = fitted()
    ordinary_frame_fc = ordinary.forecast_one(frame.assign(release=1.5), today)
    factor = Mock(_indicator_cols=list(frame.columns))
    factor.predict.return_value = 4.0
    factor.bootstrap_samples.side_effect = lambda point, n_boot, rng: np.full(n_boot, point)
    aggregator = SimpleNamespace(headline=lambda v: sum(v.values()),
                                 aggregate_samples=lambda v: sum(v.values()))
    hf = Mock()
    hf.adjust.side_effect = lambda values, row: (
        {k: v + 1 for k, v in values.items()}, {k: True for k in values},
        {k: 1.0 for k in values})
    monkeypatch.setattr("gdp.nowcast.hf_adjust.build_hf_quarterly",
                        lambda *a: pd.DataFrame({"x": [1.0]}, index=[today]))
    # 'ordinary' is a real model fed a present release; 'goods' is on fallback.
    frame2 = frame.copy()

    class Wrap:
        """Feeds the ordinary model a frame with the release present."""
        def __init__(self, m): self.m = m
        def __getattr__(self, n): return getattr(self.m, n)
        def forecast_one(self, q, d, prev_values=None):
            return self.m.forecast_one(q.assign(release=1.5), d)

    engine = DailyNowcastEngine({"goods": model, "ordinary": Wrap(ordinary)}, factor,
                                EnsembleCombiner(), aggregator, {}, hf_adjuster=hf)
    result = engine.compute_nowcast(frame2, frame2, pd.DataFrame({"x": [1.0]}, index=[today]),
                                    today, n_boot=20)
    assert set(result.bridge_state) == {"goods", "ordinary"}
    for key, st in result.bridge_state.items():
        assert st["forecast"] == result.component_forecasts[key]
        regression = st["coefficients"]["const"] + sum(
            st["coefficients"][c] * v for c, v in st["features"].items())
        assert abs(st["forecast"] - (regression + st["hf_adjustment"])) < 1e-9
    assert result.bridge_state["goods"]["model_kind"] == "release_fallback"
    assert result.bridge_state["goods"]["hf_adjustment"] == 0.0
    assert result.bridge_state["ordinary"]["model_kind"] == "main"
    assert result.bridge_state["ordinary"]["hf_adjustment"] == 1.0
