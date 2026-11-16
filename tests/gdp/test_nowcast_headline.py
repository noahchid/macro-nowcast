import numpy as np
import pytest

from gdp.nowcast_hf.config import load_nowcast_config
from gdp.nowcast_hf.headline import headline

CFG = load_nowcast_config()
ROWS = {"pce_goods": 2.0, "pce_services": 1.5, "nonres_fixed_investment": 3.0,
        "residential_investment": -1.0, "government": 0.5, "inventories": 0.4, "net_exports": -0.2}


def test_complete_headline_is_exact_sum():
    r = headline(ROWS, CFG)
    assert r.status == "complete" and r.missing == []
    assert r.value == sum(r.contributions.values())
    assert r.contributions["pce_goods"] == pytest.approx(0.23 * 2.0)


def test_headline_partial_never_rescales():
    r = headline({**ROWS, "pce_services": np.nan}, CFG)
    assert r.status == "partial" and "pce_services" in r.missing
    assert "pce_services" not in r.contributions
    assert r.value == sum(r.contributions.values())
    full = headline(ROWS, CFG)
    assert r.value == pytest.approx(full.value - 0.45 * 1.5)


def test_contribution_rows_weight_one():
    r = headline(ROWS, CFG)
    assert r.contributions["inventories"] == 0.4 and r.contributions["net_exports"] == -0.2


def test_missing_contribution_row_is_partial_and_absent_key_counts_as_missing():
    rows = {k: v for k, v in ROWS.items() if k != "net_exports"}
    r = headline(rows, CFG)
    assert r.status == "partial" and r.missing == ["net_exports"]


def test_all_growth_rows_missing_is_unavailable():
    rows = {**ROWS, **{k: np.nan for k in CFG.weights}}
    r = headline(rows, CFG)
    assert r.status == "unavailable" and np.isnan(r.value)
    assert r.missing == list(CFG.weights)
