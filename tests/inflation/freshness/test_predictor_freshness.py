import pandas as pd

from inflation.data.freshness import (
    check_predictor_freshness,
    stale_predictor_names,
    freshness_warnings,
)
from inflation.models.item_model import ItemConfig


TODAY = pd.Timestamp("2026-06-11")


def _cfg(key, predictors):
    return ItemConfig(
        key=key, label=key, fred_id="X", weight=0.05, group="g",
        target_col=f"{key}_yoy", model_type="multivariate",
        predictors=predictors, fallback="ar1",
    )


def _macro(**series):
    """Build a monthly macro frame from {col: last_valid_month} pairs."""
    idx = pd.date_range("2010-01-01", "2026-05-01", freq="MS")
    df = pd.DataFrame(index=idx)
    for col, last in series.items():
        s = pd.Series(1.0, index=idx)
        s[s.index > pd.Timestamp(last)] = float("nan")
        df[col] = s
    return df


def test_fresh_monthly_predictor_not_flagged():
    configs = {"a": _cfg("a", [{"name": "wages_ahe_yoy", "lag": 6, "source": "fred"}])}
    macro = _macro(wages_ahe_yoy="2026-05-01")
    recs = check_predictor_freshness(configs, macro, today=TODAY)
    assert len(recs) == 1
    assert not recs[0].stale
    assert recs[0].age_months == 1
    assert freshness_warnings(recs) == []


def test_decade_stale_predictor_flagged():
    # The PPIFCG case: discontinued Dec 2015, silently substituted for years.
    configs = {
        "apparel": _cfg("apparel", [{"name": "ppi_finished_goods_yoy", "lag": 3, "source": "fred"}]),
    }
    macro = _macro(ppi_finished_goods_yoy="2015-12-01")
    recs = check_predictor_freshness(configs, macro, today=TODAY)
    assert recs[0].stale
    assert recs[0].age_months == 126
    assert stale_predictor_names(recs) == {"ppi_finished_goods_yoy"}
    warnings = freshness_warnings(recs)
    assert len(warnings) == 1
    assert "ppi_finished_goods_yoy" in warnings[0]
    assert "2015-12" in warnings[0]
    assert "apparel" in warnings[0]


def test_six_month_stale_predictor_flagged():
    # The broken-Manheim case: 6 months stale, beyond the 4-month threshold.
    configs = {
        "used_vehicles": _cfg("used_vehicles", [{"name": "manheim_yoy", "lag": 2, "source": "external"}]),
    }
    macro = _macro(manheim_yoy="2025-12-01")
    recs = check_predictor_freshness(configs, macro, today=TODAY)
    assert recs[0].stale and recs[0].age_months == 6


def test_missing_series_flagged_stale():
    configs = {"a": _cfg("a", [{"name": "nonexistent_yoy", "lag": 0, "source": "fred"}])}
    recs = check_predictor_freshness(configs, _macro(), today=TODAY)
    assert recs[0].stale
    assert recs[0].last_obs is None
    assert "no observations" in freshness_warnings(recs)[0]


def test_ar_terms_skipped():
    configs = {"oer": _cfg("oer", [{"name": "_ar1", "lag": 1, "source": "self"},
                                   {"name": "_ar3", "lag": 3, "source": "self"}])}
    recs = check_predictor_freshness(configs, _macro(), today=TODAY)
    assert recs == []


def test_daily_store_freshness_wins_over_monthly():
    # Monthly snapshot ends in January but the daily store carries the level
    # series through June — predictor is fresh.
    configs = {"energy": _cfg("energy", [{"name": "gasoline_retail_yoy", "lag": 0, "source": "daily"}])}
    macro = _macro(gasoline_retail_yoy="2026-01-01")
    daily_idx = pd.date_range("2025-01-01", "2026-06-10", freq="D")
    daily = pd.DataFrame({"gasoline_retail": 3.0}, index=daily_idx)
    recs = check_predictor_freshness(configs, macro, daily_hf=daily, today=TODAY)
    assert not recs[0].stale
    assert recs[0].age_months == 0


def test_predictor_shared_by_multiple_items_reported_once():
    preds = [{"name": "icsa_yoy", "lag": 1, "source": "fred"}]
    configs = {"medical_services": _cfg("medical_services", preds),
               "food_away": _cfg("food_away", preds)}
    macro = _macro(icsa_yoy="2025-06-01")
    recs = check_predictor_freshness(configs, macro, today=TODAY)
    assert len(recs) == 1
    assert recs[0].items == ["food_away", "medical_services"]
