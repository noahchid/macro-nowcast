"""Tests for the high-frequency component adjustment layer."""
import numpy as np
import pandas as pd
import pytest

from gdp.nowcast.hf_adjust import (
    feature_specs, component_feature_map, build_hf_quarterly, HFAdjuster,
)

DAILY_CONFIG = {
    "daily_fred": {
        "financial_conditions": {"id": "NFCI", "transform": "level"},
        "nasdaq": {"id": "NASDAQCOM", "transform": "yoy"},
        "usd_broad": {"id": "DTWEXBGS", "transform": "mom"},
    },
    "weekly_fred": {
        "icsa": {"id": "ICSA", "transform": "yoy"},
    },
    "predictor_component_map": {
        "financial_conditions": {"components": ["nonres_fixed_investment"],
                                 "daily_series": "financial_conditions"},
        "nasdaq_yoy": {"components": ["pce_goods", "pce_services"],
                       "daily_series": "nasdaq"},
        "usd_broad_mom": {"components": ["net_exports"], "daily_series": "usd_broad"},
        "icsa_yoy": {"components": ["pce_services"], "daily_series": "icsa"},
    },
}


def _daily_frame(n_days=1500, seed=0):
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2015-01-01", periods=n_days, freq="D")
    return pd.DataFrame({
        "financial_conditions": rng.randn(n_days).cumsum() * 0.01,
        "nasdaq": 5000 + rng.randn(n_days).cumsum(),
        "usd_broad": 100 + rng.randn(n_days).cumsum() * 0.1,
        "icsa": 300000 + rng.randn(n_days).cumsum() * 100,
    }, index=idx)


def test_feature_specs_and_map():
    specs = feature_specs(DAILY_CONFIG)
    assert specs["nasdaq_yoy"] == ("nasdaq", "yoy")
    assert specs["financial_conditions"] == ("financial_conditions", "level")
    cmap = component_feature_map(DAILY_CONFIG)
    assert "nasdaq_yoy" in cmap["pce_goods"]
    assert cmap["net_exports"] == ["usd_broad_mom"]


def test_build_hf_quarterly_transforms():
    hfq = build_hf_quarterly(_daily_frame(), DAILY_CONFIG)
    assert not hfq.empty
    # feature columns match the map keys, indexed at quarter starts
    assert set(hfq.columns) == {"financial_conditions", "nasdaq_yoy",
                                "usd_broad_mom", "icsa_yoy"}
    assert (hfq.index.month.isin([1, 4, 7, 10])).all()
    # yoy needs 4 prior quarters -> first rows NaN
    assert hfq["nasdaq_yoy"].iloc[:4].isna().all()
    assert hfq["nasdaq_yoy"].iloc[4:].notna().any()


def test_build_hf_quarterly_empty():
    assert build_hf_quarterly(pd.DataFrame(), DAILY_CONFIG).empty


def test_adjuster_fit_and_adjust_shifts_mapped_components():
    hfq = build_hf_quarterly(_daily_frame(), DAILY_CONFIG)
    # residual correlated with nasdaq_yoy so a nonzero coef is learned
    resid = 0.5 * hfq["nasdaq_yoy"].fillna(0.0)
    resids = {"pce_goods": resid, "pce_services": resid}
    adj = HFAdjuster(ridge_alpha=1.0, min_obs=8).fit(
        hfq, resids, component_feature_map(DAILY_CONFIG), train_end=hfq.index[-1])
    assert "pce_goods" in adj.coefs
    fcs = {"pce_goods": 2.0, "pce_services": 1.0, "government": 3.0}
    out, applied, adjs = adj.adjust(fcs, hfq.iloc[-1])
    assert applied["pce_goods"] is True
    assert applied["government"] is False        # unmapped -> untouched
    assert out["government"] == 3.0
    assert out["pce_goods"] != 2.0


def test_adjuster_clips_nudge():
    hfq = build_hf_quarterly(_daily_frame(), DAILY_CONFIG)
    resid = 100.0 * hfq["nasdaq_yoy"].fillna(0.0)  # huge -> large raw coef
    adj = HFAdjuster(ridge_alpha=0.0001, clip_pp=0.5, min_obs=8).fit(
        hfq, {"pce_goods": resid}, component_feature_map(DAILY_CONFIG),
        train_end=hfq.index[-1])
    out, applied, adjs = adj.adjust({"pce_goods": 2.0}, hfq.iloc[-1])
    assert abs(adjs["pce_goods"]) <= 0.5 + 1e-9


def test_adjuster_roundtrip_serialisation():
    hfq = build_hf_quarterly(_daily_frame(), DAILY_CONFIG)
    resids = {"pce_goods": 0.5 * hfq["nasdaq_yoy"].fillna(0.0)}
    adj = HFAdjuster(min_obs=8).fit(hfq, resids,
                                    component_feature_map(DAILY_CONFIG),
                                    train_end=hfq.index[-1])
    adj2 = HFAdjuster.from_dict(adj.to_dict())
    o1, _, _ = adj.adjust({"pce_goods": 2.0}, hfq.iloc[-1])
    o2, _, _ = adj2.adjust({"pce_goods": 2.0}, hfq.iloc[-1])
    assert o1["pce_goods"] == pytest.approx(o2["pce_goods"])


def test_adjuster_noop_when_unfit():
    adj = HFAdjuster()
    fcs = {"pce_goods": 2.0}
    out, applied, adjs = adj.adjust(fcs, pd.Series({"nasdaq_yoy": 1.0}))
    assert out == fcs and adjs == {}
