import os
from datetime import date

import pandas as pd

from gdp.nowcast_hf.store import SeriesStore


def _fs(rows):
    """Like _f but first_seen == available_from (a fetch on the publication day)."""
    return _f(rows).assign(first_seen=lambda d: d["available_from"])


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
    s.upsert("fred", _fs([("a", "2026-10-01", 1.0, "2026-11-01")]))
    assert s.upsert("fred", _fs([("a", "2026-10-01", 1.5, "2026-11-10")])) == 1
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
    s.upsert("f", _fs([("a", "2026-10-01", 1.0, "2026-11-01")]))
    s.upsert("f", _fs([("a", "2026-10-01", 1.5, "2026-11-10")]))
    assert s.upsert("f", _fs([("a", "2026-10-01", 1.0, "2026-11-20")])) == 1
    assert s.asof(date(2026, 11, 15))["value"].tolist() == [1.5]
    assert s.asof(date(2026, 11, 21))["value"].tolist() == [1.0]
    assert s.upsert("f", _fs([("a", "2026-10-01", 1.0, "2026-11-20")])) == 0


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


def test_revision_across_fetches_never_backdated(tmp_path):
    from datetime import date

    import pandas as pd

    from gdp.nowcast_hf.store import SeriesStore

    s = SeriesStore(root=tmp_path)
    row = lambda v, fs: pd.DataFrame(
        {"series": ["x"], "date": ["2025-01-03"], "value": [v], "available_from": ["2025-01-08"], "first_seen": [fs]}
    )
    s.upsert("src", row(1.0, "2025-01-08"))
    assert s.upsert("src", row(1.2, "2025-03-01")) == 1
    assert s.asof(date(2025, 2, 1))["value"].tolist() == [1.0]
    out = s.asof(date(2025, 3, 2))
    assert out["value"].tolist() == [1.2] and out["available_from"].tolist() == ["2025-03-01"]


def test_within_frame_vintages_keep_caller_dates(tmp_path):
    from datetime import date

    import pandas as pd

    from gdp.nowcast_hf.store import SeriesStore

    s = SeriesStore(root=tmp_path)
    f = pd.DataFrame(
        {
            "series": ["x", "x"],
            "date": ["2020-01-31", "2020-01-31"],
            "value": [1.0, 1.5],
            "available_from": ["2020-03-01", "2020-04-01"],
            "first_seen": ["2026-11-15", "2026-11-15"],
        }
    )
    assert s.upsert("src", f) == 2
    assert s.asof(date(2020, 3, 15))["value"].tolist() == [1.0]
    assert s.asof(date(2020, 4, 2))["value"].tolist() == [1.5]


def _history(first_seen):
    """One key with three ALFRED vintages, as refresh_fred_inputs passes the full history."""
    return pd.DataFrame({"series": ["g"] * 3, "date": ["2020-01-01"] * 3, "value": [1.0, 2.0, 3.0],
                         "available_from": ["2020-03-05", "2020-04-05", "2021-06-05"],
                         "first_seen": [first_seen] * 3})


def test_refreshing_same_multivintage_history_appends_nothing(tmp_path):
    s = SeriesStore(tmp_path)
    assert s.upsert("fred_inputs", _history("2026-11-10")) == 3
    assert s.upsert("fred_inputs", _history("2026-11-11")) == 0
    assert s.upsert("fred_inputs", _history("2026-11-12")) == 0
    assert len(pd.read_csv(tmp_path / "series" / "fred_inputs.csv")) == 3
    assert s.asof(date(2020, 5, 1))["value"].tolist() == [2.0]
    assert s.asof(date(2026, 11, 12))["value"].tolist() == [3.0]


def test_refetched_history_after_clamped_revisions_appends_nothing(tmp_path):
    """A revision first seen after its realtime_start is stored clamped to first_seen. Later
    refetches of the full history carry the unclamped date; they must not re-append it."""
    s = SeriesStore(tmp_path)
    s.upsert("f", _history("2026-11-10"))
    rev = lambda fs, rows: pd.DataFrame(  # noqa: E731
        [("g", "2020-01-01", v, af, fs) for v, af in rows],
        columns=["series", "date", "value", "available_from", "first_seen"])
    old = [(1.0, "2020-03-05"), (2.0, "2020-04-05"), (3.0, "2021-06-05")]
    assert s.upsert("f", rev("2026-11-12", old + [(4.0, "2026-11-09")])) == 1  # clamped to 11-12
    assert s.upsert("f", rev("2026-11-20", old + [(4.0, "2026-11-09"), (5.0, "2026-11-18")])) == 1
    full = old + [(4.0, "2026-11-09"), (5.0, "2026-11-18")]
    assert s.upsert("f", rev("2026-11-21", full)) == 0
    assert s.upsert("f", rev("2026-11-22", full)) == 0
    assert s.asof(date(2026, 11, 13))["value"].tolist() == [4.0]
    assert s.asof(date(2026, 11, 23))["value"].tolist() == [5.0]
    assert len(pd.read_csv(tmp_path / "series" / "f.csv")) == 5


def test_old_snapshots_are_pruned_at_refresh(tmp_path):
    s = SeriesStore(tmp_path)
    d = tmp_path / "snapshots" / "eia"
    for name in ("2025-10-10.WGFUPUS2.xls", "2025-10-11.WGFUPUS2.xls", "2025-10-12.json", "notes.txt"):
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(b"x")
    (tmp_path / "snapshots" / "tsa").mkdir()
    (tmp_path / "snapshots" / "tsa" / "2020-01-01.current.html").write_bytes(b"x")
    s.snapshot_raw("eia", b"new", "WGFUPUS2.xls", date(2026, 11, 15))  # keeps 400 days: from 2025-10-11
    assert sorted(p.name for p in d.iterdir()) == [
        "2025-10-11.WGFUPUS2.xls", "2025-10-12.json", "2026-11-15.WGFUPUS2.xls", "notes.txt"]
    assert (tmp_path / "snapshots" / "tsa" / "2020-01-01.current.html").exists()  # another source's dir
    assert s.prune_snapshots("tsa", date(2026, 11, 15)) == [tmp_path / "snapshots" / "tsa" / "2020-01-01.current.html"]
    assert s.prune_snapshots("missing", date(2026, 11, 15)) == []


def _fetched(rows, first_seen):
    f = _f(rows)
    f["first_seen"] = first_seen
    return f


def test_revert_under_same_rule_date_uses_latest_fetch(tmp_path):
    # EIA-style source: available_from comes from a fixed rule (week + 7), so a revert
    # arrives with the same available_from as the original print.
    s = SeriesStore(tmp_path)
    af = "2025-06-13"
    assert s.upsert("eia", _fetched([("x", "2025-06-06", 100.0, af)], af)) == 1
    assert s.upsert("eia", _fetched([("x", "2025-06-06", 105.0, af)], "2025-07-01")) == 1
    assert s.upsert("eia", _fetched([("x", "2025-06-06", 100.0, af)], "2025-08-01")) == 1
    assert s.asof(date(2025, 7, 15))["value"].tolist() == [105.0]
    assert s.asof(date(2025, 8, 2))["value"].tolist() == [100.0]  # most recent fetch wins
    # Re-fetching the same latest number again is a no-op.
    assert s.upsert("eia", _fetched([("x", "2025-06-06", 100.0, af)], "2025-08-08")) == 0


def test_first_published_keeps_the_original_print(tmp_path):
    s = SeriesStore(tmp_path)
    af = "2025-06-13"
    s.upsert("eia", _fetched([("x", "2025-06-06", 100.0, af)], af))
    s.upsert("eia", _fetched([("x", "2025-06-06", 105.0, af)], "2025-07-01"))
    assert s.asof(date(2025, 8, 1))["value"].tolist() == [105.0]
    assert s.first_published(date(2025, 8, 1))["value"].tolist() == [100.0]
    assert s.first_published(date(2025, 6, 13)).empty  # strict cutoff, like asof
