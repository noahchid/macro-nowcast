"""
Engine routing for the energy v2 ridge model: each predictor must receive
its OWN daily series (gasoline, nat gas, oil, electricity), never the
blended v1 proxy. The blend remains valid only for the v1-shaped model
whose sole exogenous predictor is oil_wti_yoy.
"""
import numpy as np
import pandas as pd
import pytest

from inflation.models.item_model import ItemModel, ItemConfig
from inflation.nowcast.daily_engine import DailyNowcastEngine


TARGET_MONTH = pd.Timestamp("2026-06-01")

DAILY_CONFIG = {
    "predictor_item_map": {
        "oil_wti_yoy": {"items": ["energy"], "daily_series": "oil_wti"},
        "gasoline_retail_yoy": {"items": ["energy"], "daily_series": "gasoline_retail"},
        "nat_gas_yoy": {"items": ["energy"], "daily_series": "nat_gas"},
        "electricity_price_yoy": {"items": ["energy"], "daily_series": "electricity_price"},
    },
    "energy_enrichment": {
        "gasoline_retail": {"daily_series": "gasoline_retail", "weight": 0.50},
        "nat_gas": {"daily_series": "nat_gas", "weight": 0.15},
        "oil_wti": {"daily_series": "oil_wti", "weight": 0.35},
    },
}


def _daily_hf():
    """Two years of daily data with distinct, known YoY for each series.

    Levels are constant within each year so monthly-average YoY is exact:
      gasoline +100%, nat_gas +50%, oil +10%, electricity +20%.
    """
    idx = pd.date_range("2024-06-01", "2026-06-10", freq="D")
    df = pd.DataFrame(index=idx)
    # Levels step up on 2025-07-01: every base month the engine needs
    # (Mar-Jun 2025) is fully pre-step, every current month (Mar-Jun 2026)
    # fully post-step, so monthly-average YoY equals the step ratio exactly.
    year2 = idx >= "2025-07-01"
    for col, base, mult in [
        ("gasoline_retail", 2.0, 2.0),
        ("nat_gas", 4.0, 1.5),
        ("oil_wti", 70.0, 1.1),
        ("electricity_price", 0.17, 1.2),
    ]:
        df[col] = base
        df.loc[year2, col] = base * mult
    return df


def _macro():
    idx = pd.date_range("2020-01-01", "2026-05-01", freq="MS")
    rng = np.random.default_rng(1)
    return pd.DataFrame({"cpi_energy_yoy": rng.normal(5, 2, len(idx))}, index=idx)


def _fit_v2_model(macro):
    cfg = ItemConfig(
        key="energy", label="Energy (v2)", fred_id="CPIENGSL", weight=0.07,
        group="energy", target_col="cpi_energy_yoy", model_type="multivariate",
        predictors=[
            {"name": "gasoline_retail_yoy", "lag": 0, "source": "daily"},
            {"name": "nat_gas_yoy", "lag": 2, "source": "daily"},
            {"name": "oil_wti_yoy", "lag": 3, "source": "daily"},
            {"name": "electricity_price_yoy", "lag": 0, "source": "fred"},
            {"name": "_ar1", "lag": 1, "source": "self"},
        ],
        fallback="ar1", estimator="ridge", alpha_grid=[0.1, 1.0],
    )
    rng = np.random.default_rng(2)
    train = macro.copy()
    for col in ("gasoline_retail_yoy", "nat_gas_yoy", "oil_wti_yoy",
                "electricity_price_yoy"):
        train[col] = rng.normal(0, 10, len(train))
    m = ItemModel(cfg)
    assert m.fit(train, train_end="2025-12-01")
    assert not m._using_fallback
    return m


def _fit_v1_model(macro):
    cfg = ItemConfig(
        key="energy", label="Energy", fred_id="CPIENGSL", weight=0.07,
        group="energy", target_col="cpi_energy_yoy", model_type="multivariate",
        predictors=[
            {"name": "oil_wti_yoy", "lag": 0, "source": "fred"},
            {"name": "_ar1", "lag": 1, "source": "self"},
        ],
        fallback="ar1",
    )
    rng = np.random.default_rng(3)
    train = macro.copy()
    train["oil_wti_yoy"] = rng.normal(0, 10, len(train))
    m = ItemModel(cfg)
    assert m.fit(train, train_end="2025-12-01")
    return m


def _capture_features(model):
    captured = {}

    def spy(features, monthly_fallback=None):
        captured.update(features)
        return 1.0

    model.predict_value = spy
    return captured


def test_v2_predictors_routed_per_series_not_blended():
    macro = _macro()
    model = _fit_v2_model(macro)
    engine = DailyNowcastEngine({"energy": model}, None, {}, DAILY_CONFIG)
    captured = _capture_features(model)

    engine._nowcast_daily_item("energy", model, macro, _daily_hf(), TARGET_MONTH)

    # Each coefficient gets its own series YoY (constant-level construction
    # makes the expected values exact).
    assert captured["gasoline_retail_yoy_lag0"] == pytest.approx(100.0, abs=1e-6)
    assert captured["nat_gas_yoy_lag2"] == pytest.approx(50.0, abs=1e-6)
    assert captured["oil_wti_yoy_lag3"] == pytest.approx(10.0, abs=1e-6)
    assert captured["electricity_price_yoy_lag0"] == pytest.approx(20.0, abs=1e-6)
    # AR(1) term = last actual target value
    assert captured["energy_ar1"] == pytest.approx(
        float(macro["cpi_energy_yoy"].iloc[-1]))

    # None of the exogenous features may equal the blended proxy
    blended = 0.50 * 100.0 + 0.15 * 50.0 + 0.35 * 10.0  # 61.0
    for col, val in captured.items():
        if col != "energy_ar1":
            assert val != pytest.approx(blended, abs=1e-6)


def test_v1_oil_only_model_still_gets_blend():
    macro = _macro()
    model = _fit_v1_model(macro)
    engine = DailyNowcastEngine({"energy": model}, None, {}, DAILY_CONFIG)
    captured = _capture_features(model)

    engine._nowcast_daily_item("energy", model, macro, _daily_hf(), TARGET_MONTH)

    blended = 0.50 * 100.0 + 0.15 * 50.0 + 0.35 * 10.0
    assert captured["oil_wti_yoy_lag0"] == pytest.approx(blended, abs=1e-6)


def test_stale_predictor_not_substituted():
    """A predictor flagged stale must come through as NaN (so the item falls
    back) instead of silently consuming its ancient monthly value."""
    macro = _macro()
    macro["gasoline_retail_yoy"] = 999.0  # ancient value that must NOT be used
    model = _fit_v2_model(macro)
    engine = DailyNowcastEngine(
        {"energy": model}, None, {}, DAILY_CONFIG,
        stale_predictors={"gasoline_retail_yoy"},
    )
    captured = _capture_features(model)

    # Daily store without gasoline: the engine would normally fall back to
    # the monthly value; staleness must block that.
    daily = _daily_hf().drop(columns=["gasoline_retail"])
    engine._nowcast_daily_item("energy", model, macro, daily, TARGET_MONTH)

    assert np.isnan(captured["gasoline_retail_yoy_lag0"])
