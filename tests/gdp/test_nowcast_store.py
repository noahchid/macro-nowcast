import os
from datetime import date

import pandas as pd

from gdp.nowcast_hf.store import SeriesStore


def _f(rows):
    return pd.DataFrame(rows, columns=["series", "date", "value", "available_from"])


def test_asof_excludes_same_day_and_later(tmp_path):
    s = SeriesStore(tmp_path)
    s.upsert("dts", _f([("a", "2026-11-01", 1.0, "2026-11-03"),
                        ("a", "2026-11-02", 2.0, "2026-11-04")]))
    assert s.asof(date(2026, 11, 3)).empty
    got = s.asof(date(2026, 11, 4))
    assert list(got["date"]) == ["2026-11-01"]
    assert s.last_obs(date(2026, 11, 4)) == {"a": "2026-11-01"}
    assert s.last_obs(date(2026, 11, 5)) == {"a": "2026-11-02"}
    assert s.asof(date(2026, 11, 5), series="zzz").empty


def test_revision_is_a_new_vintage_not_an_overwrite(tmp_path):
    s = SeriesStore(tmp_path)
    s.upsert("fred", _f([("a", "2026-10-01", 1.0, "2026-11-01")]))
    assert s.upsert("fred", _f([("a", "2026-10-01", 1.5, "2026-11-10")])) == 1
    assert s.asof(date(2026, 11, 5))["value"].tolist() == [1.0]
    assert s.asof(date(2026, 11, 11))["value"].tolist() == [1.5]
    raw = pd.read_csv(tmp_path / "series" / "fred.csv")
    assert len(raw) == 2


def test_upsert_idempotent(tmp_path):
    s = SeriesStore(tmp_path)
    fr = _f([("a", "2026-11-01", 1.0, "2026-11-03"), ("a", "2026-11-01", 1.0, "2026-11-03")])
    assert s.upsert("dts", fr) == 1
    assert s.upsert("dts", fr) == 0
    assert len(pd.read_csv(tmp_path / "series" / "dts.csv")) == 1
    assert s.asof(date(2026, 12, 1)).columns.tolist() == [
        "series", "date", "value", "available_from", "first_seen"]


def test_asof_reads_across_sources_and_breaks_ties_by_first_seen(tmp_path):
    s = SeriesStore(tmp_path)
    s.upsert("x", _f([("a", "2026-11-01", 1.0, "2026-11-03")]).assign(first_seen="2026-11-03"))
    s.upsert("y", _f([("a", "2026-11-01", 2.0, "2026-11-03"),
                      ("b", "2026-11-01", 5.0, "2026-11-03")]).assign(first_seen="2026-11-09"))
    got = s.asof(date(2026, 11, 20)).set_index("series")["value"].to_dict()
    assert got == {"a": 2.0, "b": 5.0}


def test_atomic_write_survives_partial_failure(tmp_path, monkeypatch):
    s = SeriesStore(tmp_path)
    s.upsert("dts", _f([("a", "2026-11-01", 1.0, "2026-11-03")]))
    s.snapshot_raw("dts", b"old", "json", date(2026, 11, 3))
    before = (tmp_path / "series" / "dts.csv").read_bytes()

    def boom(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr(os, "replace", boom)
    try:
        s.upsert("dts", _f([("a", "2026-11-02", 2.0, "2026-11-04")]))
        raise AssertionError("expected failure")
    except OSError:
        pass
    try:
        s.snapshot_raw("dts", b"new", "json", date(2026, 11, 3))
        raise AssertionError("expected failure")
    except OSError:
        pass
    assert (tmp_path / "series" / "dts.csv").read_bytes() == before
    assert (tmp_path / "snapshots" / "dts" / "2026-11-03.json").read_bytes() == b"old"
    assert not list(tmp_path.rglob("*.tmp"))


def test_snapshot_raw_path(tmp_path):
    p = SeriesStore(tmp_path).snapshot_raw("eia", b"x", ".xls", date(2026, 11, 5))
    assert p == tmp_path / "snapshots" / "eia" / "2026-11-05.xls"


def test_revert_to_earlier_value_is_a_new_vintage(tmp_path):
    s = SeriesStore(tmp_path)
    s.upsert("f", _f([("a", "2026-10-01", 1.0, "2026-11-01")]))
    s.upsert("f", _f([("a", "2026-10-01", 1.5, "2026-11-10")]))
    assert s.upsert("f", _f([("a", "2026-10-01", 1.0, "2026-11-20")])) == 1
    assert s.asof(date(2026, 11, 15))["value"].tolist() == [1.5]
    assert s.asof(date(2026, 11, 21))["value"].tolist() == [1.0]
    assert s.upsert("f", _f([("a", "2026-10-01", 1.0, "2026-11-20")])) == 0


def test_upsert_idempotent_with_nan(tmp_path):
    s = SeriesStore(tmp_path)
    fr = _f([("a", "2026-11-01", float("nan"), "2026-11-03")])
    assert s.upsert("f", fr) == 1
    assert s.upsert("f", fr) == 0
    assert s.upsert("f", _f([("a", "2026-11-01", 2.0, "2026-11-09")])) == 1


def test_upsert_with_duplicate_index_frame(tmp_path):
    s = SeriesStore(tmp_path)
    fr = pd.concat([_f([("a", "2026-11-01", 1.0, "2026-11-03")]),
                    _f([("b", "2026-11-01", 2.0, "2026-11-03")])])
    assert fr.index.tolist() == [0, 0]
    assert s.upsert("f", fr) == 2
    assert len(pd.read_csv(tmp_path / "series" / "f.csv")) == 2
    fr2 = pd.concat([_f([("a", "2026-11-01", 1.0, "2026-11-03")]),
                     _f([("b", "2026-11-01", 3.0, "2026-11-09")])])
    assert s.upsert("f", fr2) == 1
    assert len(pd.read_csv(tmp_path / "series" / "f.csv")) == 3
