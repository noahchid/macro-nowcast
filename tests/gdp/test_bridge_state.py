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
