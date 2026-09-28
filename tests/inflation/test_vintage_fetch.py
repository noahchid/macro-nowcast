import pandas as pd
import pytest

from inflation.data.vintage_fetch import OBSERVATION_START, load_cached, series_map


def test_series_map_covers_every_configured_predictor_and_target():
    mapping = series_map()
    assert mapping["CPIAUCSL"]["columns"] == ["cpi"]
    assert mapping["CPILFESL"]["columns"] == ["core_cpi"]
    assert mapping["DCOILWTICO"]["freq"] == "daily"
    assert mapping["CUSR0000SEHC"]["freq"] == "monthly"
    # Item targets, residual parents and extra predictors are all required.
    for series_id in ("CUSR0000SAH1", "CUSR0000SETG01", "WPSFD4131", "APU000072610",
                      "CES0500000003", "ICSA", "EXPINF1YR"):
        assert series_id in mapping
    assert all(entry["columns"] and entry["freq"] in {"monthly", "daily"}
               for entry in mapping.values())


def test_load_cached_never_touches_the_network(tmp_path):
    calls = []

    def fail(*args, **kwargs):  # a fetch attempt inside load_cached must be a bug
        calls.append(args)
        raise AssertionError("load_cached attempted a network fetch")

    import inflation.data.vintage_fetch as module
    original = module.fetch_one
    module.fetch_one = fail
    try:
        frames, receipts = load_cached(folder=tmp_path)
    finally:
        module.fetch_one = original
    assert frames == {}
    assert calls == []
    assert set(receipts) == set(series_map())
    assert all(receipt["status"] == "missing" for receipt in receipts.values())


def test_verified_cache_is_read_with_its_receipt(tmp_path, monkeypatch):
    from shared.vintage import normalize_releases, write_cache

    frame = normalize_releases(pd.DataFrame({
        "date": ["2024-01-01", "2024-02-01"],
        "realtime_start": ["2024-02-13", "2024-03-12"],
        "value": [100.0, 101.0],
    }))
    write_cache(frame, tmp_path / "CPIAUCSL.parquet", "CPIAUCSL",
                {"observation_start": OBSERVATION_START, "realtime_start": "2000-01-01",
                 "realtime_end": "2026-09-01", "pagination_complete": True})
    frames, receipts = load_cached(folder=tmp_path)
    assert receipts["CPIAUCSL"]["status"] == "verified"
    assert len(frames["CPIAUCSL"]) == 2
    assert receipts["CUSR0000SEHC"]["status"] == "missing"


def test_partial_range_cache_is_reported_as_insufficient(tmp_path):
    from shared.vintage import normalize_releases, write_cache

    frame = normalize_releases(pd.DataFrame({
        "date": ["2015-01-01"], "realtime_start": ["2016-02-13"], "value": [100.0],
    }))
    write_cache(frame, tmp_path / "CPIAUCSL.parquet", "CPIAUCSL",
                {"observation_start": "2015-01-01", "realtime_start": "2000-01-01",
                 "pagination_complete": True})
    with pytest.warns(RuntimeWarning, match="insufficient_range"):
        load_cached(folder=tmp_path, only=["CPIAUCSL"])
