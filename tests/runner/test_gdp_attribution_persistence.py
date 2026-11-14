"""Attribution state persists day to day and never fails the run."""
import json

from gdp.nowcast.attribution import (
    load_previous_attribution_state, save_attribution_state,
)


def _state(date):
    return {"schema": 1, "date": date, "marker": date}


def test_save_is_idempotent_per_date_and_bounded(tmp_path):
    p = tmp_path / "state.json"
    for d in range(1, 13):
        save_attribution_state(_state(f"2026-11-{d:02d}"), p, keep=10)
    save_attribution_state({**_state("2026-11-12"), "marker": "rerun"}, p, keep=10)
    data = json.loads(p.read_text())
    assert len(data) == 10
    assert list(data)[0] == "2026-11-03"
    assert data["2026-11-12"]["marker"] == "rerun"
    assert not list(tmp_path.glob("*.tmp"))


def test_same_day_rerun_compares_to_previous_day(tmp_path):
    p = tmp_path / "state.json"
    save_attribution_state(_state("2026-11-12"), p)
    save_attribution_state(_state("2026-11-13"), p)
    assert load_previous_attribution_state(p, "2026-11-13")["date"] == "2026-11-12"
    assert load_previous_attribution_state(p, "2026-11-12") is None


def test_corrupt_or_missing_state_returns_none(tmp_path):
    p = tmp_path / "state.json"
    assert load_previous_attribution_state(p, "2026-11-13") is None
    p.write_text("")
    assert load_previous_attribution_state(p, "2026-11-13") is None
    p.write_text("{not json")
    assert load_previous_attribution_state(p, "2026-11-13") is None
    p.write_text("[1, 2]")
    assert load_previous_attribution_state(p, "2026-11-13") is None


def test_runner_first_run_without_state(tmp_path, monkeypatch):
    import gdp.interface
    import shared.paths
    from runner import daily

    seen = {}

    def stub(fetch=True, run_date=None, yesterday=None, seed=42,
             persist_history=False, yesterday_attribution=None):
        seen["ya"] = yesterday_attribution
        return {"today_nowcast": {"date": "2026-11-13", "headline": 1.0, "pce": 0.5},
                "attribution_state": _state("2026-11-13")}

    monkeypatch.setattr(gdp.interface, "daily_nowcast", stub)
    monkeypatch.setattr(shared.paths, "DATA_PROC", tmp_path)
    import pandas as pd
    results, errors = {}, {}
    daily._run_gdp(True, "2026-11-13", pd.Timestamp("2026-11-13"), results, errors)
    assert errors == {}
    assert seen["ya"] is None
    assert (tmp_path / "gdp_attribution_state.json").exists()


def test_runner_state_write_failure_does_not_fail_gdp(tmp_path, monkeypatch):
    import gdp.interface
    import shared.paths
    import pandas as pd
    from runner import daily

    monkeypatch.setattr(gdp.interface, "daily_nowcast", lambda **k: {
        "today_nowcast": {"date": "2026-11-13", "headline": 1.0},
        "attribution_state": _state("2026-11-13")})
    monkeypatch.setattr(shared.paths, "DATA_PROC", tmp_path)
    import gdp.nowcast.attribution as attr
    monkeypatch.setattr(attr, "save_attribution_state",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    results, errors = {}, {}
    daily._run_gdp(True, "2026-11-13", pd.Timestamp("2026-11-13"), results, errors)
    assert errors == {} and "gdp" in results
