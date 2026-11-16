import json

import numpy as np
import pandas as pd
import pytest

from gdp.backtest import nowcast_hf_report as report
from gdp.nowcast_hf.config import BRIDGE_ROWS, OWNER_KEPT_GROUPS, enabled_inputs, load_nowcast_config

CFG = load_nowcast_config()
QUARTERS = ["2016-Q1", "2016-Q2", "2016-Q3", "2016-Q4"]
# One reference date per horizon bucket in every quarter.
DAYS = {"1_7d": 3, "8_21d": 14, "22_45d": 30, "46_75d": 60, "over75d": 90}


def _frame(errors: dict[str, dict[str, float]], quarters=QUARTERS) -> pd.DataFrame:
    """A replay with every row actual 0; ``errors[row][bucket]`` is the row value (= its
    error) on that bucket's date. Unlisted rows have value 0."""
    recs = []
    for q in quarters:
        start = pd.Period(q.replace("-", ""), "Q").start_time
        release = start + pd.Timedelta(days=118)
        for bucket, days in DAYS.items():
            rec = {"quarter": q, "ref_date": (release - pd.Timedelta(days=days)).strftime("%Y-%m-%d"),
                   "days_to_release": days, "actual_advance": 0.0, "status": "complete", "ar_only_rows": ""}
            for row in BRIDGE_ROWS:
                rec[f"{row}_value"] = errors.get(row, {}).get(bucket, 0.0)
                rec[f"{row}_actual"] = 0.0
            recs.append(rec)
    frame = pd.DataFrame(recs)
    frame["nowcast"] = sum(frame[f"{r}_value"] * CFG.weights.get(r, 1.0) for r in BRIDGE_ROWS)
    return frame


def _flat(row: str, value: float) -> dict:
    return {row: dict.fromkeys(DAYS, value)}


def _coefs(row: str, features: list[str], positive: int, total: int = 10) -> pd.DataFrame:
    recs = []
    for i in range(total):
        q = f"{2016 + i // 4}-Q{i % 4 + 1}"
        for f in features:
            recs.append({"quarter": q, "row": row, "feature": f, "coef": 1.0 if i < positive else -1.0,
                         "kind": "main"})
    return pd.DataFrame(recs)


def _claims_gate(with_errors: dict, positive: int = 10) -> dict:
    replays = {frozenset(): _frame(with_errors), frozenset({"claims"}): _frame(_flat("pce_services", 1.0))}
    coefs = _coefs("pce_services", ["initial_claims"], positive)
    return report.evaluate_gate(replays, coefs=coefs, cfg=CFG, groups=("claims",))["claims"]


def test_gate_rule_thresholds():
    # (a) overall gain exactly 2% keeps; just under drops (early gain is the same, < 5%).
    assert _claims_gate(_flat("pce_services", 0.98))["keep"] is True
    assert _claims_gate(_flat("pce_services", 0.981))["keep"] is False
    # (a) early-bucket gain exactly 5% keeps with overall gain < 2%; 4.9% drops.
    early = {"1_7d": 1.02, "8_21d": 1.02, "22_45d": 1.02, "46_75d": 0.95, "over75d": 0.95}
    entry = _claims_gate({"pce_services": early})
    assert entry["metrics"]["rows"]["pce_services"]["gain"] < 0.02
    assert entry["keep"] is True
    assert _claims_gate({"pce_services": {**early, "46_75d": 0.951, "over75d": 0.951}})["keep"] is False
    # (b) a bucket exactly 5% worse keeps; 5.1% worse drops.
    worse = {"1_7d": 1.05, "8_21d": 0.9, "22_45d": 0.9, "46_75d": 0.9, "over75d": 0.9}
    assert _claims_gate({"pce_services": worse})["keep"] is True
    assert _claims_gate({"pce_services": {**worse, "1_7d": 1.051}})["keep"] is False
    # (b) the coefficient sign: exactly 70% of refits keeps; 60% drops.
    assert _claims_gate(_flat("pce_services", 0.98), positive=7)["keep"] is True
    dropped = _claims_gate(_flat("pce_services", 0.98), positive=6)
    assert dropped["keep"] is False
    assert dropped["metrics"]["signs"]["pce_services"]["initial_claims"]["same_sign_share"] == pytest.approx(0.6)
    assert dropped["rule_version"] == report.RULE_VERSION == 1


def test_gate_is_quarter_balanced_and_ignores_covid_and_release_day():
    base = _frame(_flat("pce_services", 0.98), quarters=QUARTERS + ["2020-Q2"])
    base.loc[base["quarter"] == "2020-Q2", "pce_services_value"] = 50.0  # COVID: never scored
    extra = base.iloc[[0]].assign(days_to_release=0, ref_date="2016-04-28", pce_services_value=50.0)
    # 2016-Q1 gets three extra bad dates: quarter-balancing keeps it to one quarter's weight.
    heavy = pd.concat([base.iloc[[1]].assign(ref_date=d) for d in ("2016-04-10", "2016-04-11", "2016-04-12")])
    heavy["pce_services_value"] = 1.0
    with_ = pd.concat([base, extra, heavy], ignore_index=True)
    without = with_.assign(pce_services_value=1.0)
    out = report.evaluate_gate({frozenset(): with_, frozenset({"claims"}): without},
                               coefs=_coefs("pce_services", ["initial_claims"], 10), cfg=CFG, groups=("claims",))
    m = out["claims"]["metrics"]["rows"]["pce_services"]
    assert m["paired_quarters"] == 4
    assert m["paired_dates"] == 23  # 20 + 3 heavy, not the release-day or COVID dates
    q1 = (5 * 0.98 + 3 * 1.0) / 8
    assert m["mae_with"] == pytest.approx((q1 + 3 * 0.98) / 4)


def test_multi_row_group_needs_every_row():
    good = {"nonres_fixed_investment": dict.fromkeys(DAYS, 0.9)}
    feats = ["financial_conditions", "yield_curve", "dollar_index", "oil_price"]
    coefs = pd.concat([_coefs("nonres_fixed_investment", feats[:2], 10), _coefs("net_exports", feats[2:], 10)])
    without = _frame({"nonres_fixed_investment": dict.fromkeys(DAYS, 1.0), "net_exports": dict.fromkeys(DAYS, 1.0)})

    def gate(net_exports: dict, coefs=coefs):
        replays = {frozenset(): _frame({**good, "net_exports": net_exports}), frozenset({"markets"}): without}
        return report.evaluate_gate(replays, coefs=coefs, cfg=CFG, groups=("markets",))["markets"]

    assert gate(dict.fromkeys(DAYS, 0.9))["keep"] is True
    # Net exports 10% worse in one bucket: markets is dropped though nonres improves.
    hurt = gate({**dict.fromkeys(DAYS, 0.9), "1_7d": 1.1})
    assert hurt["keep"] is False
    assert hurt["metrics"]["rows"]["nonres_fixed_investment"]["pass_a"] is True
    assert hurt["metrics"]["rows"]["net_exports"]["pass_b_buckets"] is False
    # One unstable feature (oil 50/50) drops the whole group.
    unstable = pd.concat([coefs[coefs["feature"] != "oil_price"], _coefs("net_exports", ["oil_price"], 5)])
    assert gate(dict.fromkeys(DAYS, 0.9), unstable)["keep"] is False


def test_group_without_history_is_not_evaluated():
    base = _frame(_flat("government", 0.5))
    coefs = _coefs("government", ["gov_employment"], 10)  # no dts feature in any refit
    out = report.evaluate_gate({frozenset(): base, frozenset({"dts"}): base}, coefs=coefs, cfg=CFG, groups=("dts",))
    assert out["dts"]["keep"] is False
    assert out["dts"]["reason"] == "not evaluated: no DTS history"


def test_gate_never_drops_owner_kept_groups():
    base = _frame(_flat("pce_goods", 1.0))
    with pytest.raises(ValueError, match="not gateable"):
        report.evaluate_gate({frozenset(): base, frozenset({"bridge_monthly"}): base},
                             coefs=_coefs("pce_goods", ["real_pce_qoq_saar"], 10), cfg=CFG,
                             groups=("bridge_monthly",))
    # A gate that says "drop" for every group still keeps every owner-kept input.
    groups = {i.group for r in CFG.rows.values() for i in r.inputs}
    gate = {g: {"keep": False} for g in groups}
    kept = {spec.group for _, spec in enabled_inputs(CFG, gate)}
    assert kept == set(OWNER_KEPT_GROUPS)
    assert set(report.GATED_GROUPS).isdisjoint(OWNER_KEPT_GROUPS)


def test_gated_replay_takes_dropped_rows_from_their_counterfactual():
    base = _frame({"pce_services": dict.fromkeys(DAYS, 2.0), "pce_goods": dict.fromkeys(DAYS, 1.0)})
    without = base.assign(pce_services_value=3.0)
    replays = {frozenset(): base, frozenset({"claims"}): without}
    out = report.gated_replay(replays, {"claims": {"keep": False}}, CFG)
    assert (out["pce_services_value"] == 3.0).all()
    assert out["nowcast"].to_numpy() == pytest.approx((0.23 * 1.0 + 0.45 * 3.0) * np.ones(len(out)))
    # Two dropped groups compose: each row comes from its own group's counterfactual.
    replays[frozenset({"eia_gasoline"})] = base.assign(pce_goods_value=4.0)
    both = report.gated_replay(replays, {"claims": {"keep": False}, "eia_gasoline": {"keep": False}}, CFG)
    assert (both["pce_goods_value"] == 4.0).all() and (both["pce_services_value"] == 3.0).all()
    # A counterfactual that moved a row its group does not feed is refused.
    with pytest.raises(ValueError, match="pce_goods"):
        report.gated_replay({frozenset(): base, frozenset({"claims"}): without.assign(pce_goods_value=9.0)},
                            {"claims": {"keep": False}}, CFG)


def test_gated_replay_refuses_a_row_fed_by_two_dropped_groups(monkeypatch):
    base = _frame({"pce_services": dict.fromkeys(DAYS, 2.0), "pce_goods": dict.fromkeys(DAYS, 1.0)})
    # No row has two gated groups in the shipped config; make claims and eia_gasoline both feed pce_goods.
    real = report.group_features
    monkeypatch.setattr(report, "group_features",
                        lambda cfg, g: {"pce_goods": ["x"]} if g in ("claims", "eia_gasoline") else real(cfg, g))
    replays = {frozenset(): base, frozenset({"claims"}): base, frozenset({"eia_gasoline"}): base}
    with pytest.raises(ValueError, match="pce_goods"):
        report.gated_replay(replays, {"claims": {"keep": False}, "eia_gasoline": {"keep": False}}, CFG)


def _forecast(base: pd.DataFrame) -> pd.DataFrame:
    comps = {r: 0.5 for r in BRIDGE_ROWS}
    return base[["quarter", "ref_date", "days_to_release", "actual_advance"]].assign(
        nowcast=0.7, component_forecasts=json.dumps(comps))


def test_doc_sections_present(tmp_path):
    base = _frame(_flat("pce_services", 0.98))
    replays = {frozenset(): base}
    coefs = []
    for group in report.GATED_GROUPS:
        replays[frozenset({group})] = base.copy()
    for row in BRIDGE_ROWS:
        feats = [i.name for i in CFG.rows[row].inputs if i.group in report.GATED_GROUPS and i.group != "dts"]
        if feats:
            coefs.append(_coefs(row, feats, 8))
    gate = report.evaluate_gate(replays, coefs=pd.concat(coefs), cfg=CFG)
    assert set(gate) == set(report.GATED_GROUPS)
    path = tmp_path / "GDP_NOWCAST.md"
    report.write_results_doc(gate, replays, _forecast(base), cfg=CFG, path=path)
    text = path.read_text()
    for heading in ("## Headline: nowcast vs forecast", "## Input gate", "## Rows", "## Forecast reach-back",
                    "## Nowcast criteria", "### 90% range coverage", "## Caveats", "## Operations"):
        assert heading in text, heading
    assert text.index("## Caveats") < text.index("## Operations")
    assert text.rstrip().endswith(report.OPERATIONS_SECTION.rstrip())
    assert "paired dates" in text
    assert report.COVERAGE_PLACEHOLDER in text
    assert "not evaluated: no DTS history" in text
    assert "gdp_forecast_reach_back" in text

    coverage = {b: {"n": 4, "coverage": 0.75} for b in DAYS}
    report.write_results_doc(gate, replays, _forecast(base), cfg=CFG, path=path, coverage=coverage)
    filled = path.read_text()
    assert report.COVERAGE_PLACEHOLDER not in filled
    assert "| 46_75d | 4 | 75% |" in filled
    assert "selected in-sample" in filled
    assert "assembled per row from single-group counterfactual replays" in filled


def test_doc_dts_caveat_once_dts_is_evaluated(tmp_path):
    base = _frame(_flat("government", 0.5))
    without = _frame(_flat("government", 1.0))
    replays = {frozenset(): base, frozenset({"dts"}): without}
    coefs = _coefs("government", ["dts_federal_salaries", "dts_defense", "dts_medicaid"], 10)
    gate = report.evaluate_gate(replays, coefs=coefs, cfg=CFG, groups=("dts",))
    assert gate["dts"]["keep"] is True and not gate["dts"]["reason"].startswith("not evaluated")
    text = report._dts_caveat(gate)
    assert "DTS is evaluated under the same rule" in text and "not evaluated" not in text
    assert "dts_military_pay" in text.split("never estimated")[1]  # listed as never estimated
    assert "2023-Q4..2024-Q3" in text and "Gate decision: kept" in text
    # No DTS history: the R12 wording stays.
    assert "DTS not evaluated" in report._dts_caveat({"dts": {"keep": False, "reason": "not evaluated: no DTS history"}})


def test_backtest_table_excludes_all_of_2020_and_release_day(tmp_path):
    # Every row's error is 1 (headline 1.03 + 1 + 1) in 2016; 2020-Q4 and release-day dates carry 50.
    quarters = QUARTERS + ["2020-Q4"]
    base = _frame({r: dict.fromkeys(DAYS, 1.0) for r in BRIDGE_ROWS}, quarters)
    base.loc[base["quarter"] == "2020-Q4", "pce_services_value"] = 50.0
    day0 = base.iloc[[0]].assign(ref_date="2016-04-28", days_to_release=0, pce_services_value=50.0)
    base = pd.concat([base, day0], ignore_index=True)
    replays = {frozenset(): base, **{frozenset({g}): base for g in report.GATED_GROUPS}}
    gate = {g: {"keep": True} for g in report.GATED_GROUPS}
    table = report.backtest_table(replays, gate, _forecast(base), CFG)
    assert table["excluded_quarters"] == ["2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4"]
    for b in DAYS:
        e = table["buckets"][b]
        assert e["dates"] == 4 and e["quarters"] == 4
        assert e["nowcast_mae"] == pytest.approx(3.03) and e["forecast_mae"] == pytest.approx(0.7)
    path = report.write_backtest_table(table, tmp_path / "bt.json")
    assert json.loads(path.read_text()) == json.loads(json.dumps(report._round(table)))
    assert path.read_text() == report.write_backtest_table(table, tmp_path / "bt2.json").read_text()


def test_doc_summary_frames_selection_footer_weights_and_tsa(tmp_path):
    base = _frame(_flat("pce_services", 0.98))
    replays = {frozenset(): base, **{frozenset({g}): base.copy() for g in report.GATED_GROUPS}}
    coefs = pd.concat([_coefs(row, feats, 8) for row in BRIDGE_ROWS
                       if (feats := [i.name for i in CFG.rows[row].inputs
                                     if i.group in report.GATED_GROUPS and i.group != "dts"])])
    gate = report.evaluate_gate(replays, coefs=coefs, cfg=CFG)
    path = tmp_path / "GDP_NOWCAST.md"
    report.write_results_doc(gate, replays, _forecast(base), cfg=CFG, path=path)
    text = path.read_text()
    summary = text[:text.index("## Headline")]
    assert "**The gated result is selected in-sample.**" in summary
    assert "all inputs vs forecast, pp: 1_7d" in summary
    assert "**Footer line 3 is ex-all-2020.**" in summary and "gdp_nowcast_backtest.json" in summary
    assert "they sum to 1.03 because net exports' share is negative" in summary
    assert "(inventories, net_exports) enter as pp at weight 1.0" in summary
    assert "**TSA is archived, not used.**" in summary and "TODO #54" in summary
    assert "\n\n\n## Operations" not in text  # one blank line before the static section
