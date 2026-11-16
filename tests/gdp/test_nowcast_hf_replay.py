import numpy as np
import pandas as pd
import pytest

from gdp.backtest import nowcast_hf_replay as replay
from gdp.nowcast_hf.config import load_nowcast_config
from gdp.nowcast_hf.sources.fred_inputs import NEW_FRED, VintageSource
from tests.gdp.test_nowcast_features import _hf, _monthly, _quarterly, _world_store
from tests.gdp.test_nowcast_fit import _first_release

PUBLICATION_LAG = pd.Timedelta(days=30)
CUTOFF = pd.Timestamp("2025-11-19")  # a grid date; the injected future starts here
BIG = 1000.0


class FakeProvider:
    """Honest stand-in for GDPVintageInputs: a month/quarter is published 30 days after it
    starts/ends; an HF observation the day after its date. Records every cutoff asked for."""

    config = {"meta": {"train_start": "2005-Q1"}}

    def __init__(self, monthly, quarterly, hf):
        self.monthly, self.quarterly, self.hf = monthly, quarterly, hf
        self.frames = {}
        self.calls = []

    def snapshot(self, cutoff, value_policy="asof"):
        assert value_policy == "asof"
        c = pd.Timestamp(cutoff)
        self.calls.append(c)
        m = self.monthly[self.monthly.index + PUBLICATION_LAG < c]
        q = self.quarterly[self.quarterly.index + pd.offsets.QuarterEnd() + PUBLICATION_LAG < c]
        return m, q, self.hf[self.hf.index < c], {}


def _vintages(store: pd.DataFrame) -> dict:
    out = {}
    for name, sid in NEW_FRED.items():
        rows = store[store["series"] == name]
        out[sid] = pd.DataFrame({"date": rows["date"], "realtime_start": rows["available_from"],
                                 "value": rows["value"]})
    return out


def _world(tmp_path, future: bool = False):
    """(inputs, first_release); with ``future`` every value published on/after CUTOFF is
    shifted by BIG, as are first releases dated on/after CUTOFF."""
    monthly, quarterly, hf, store = _monthly(), _quarterly(), _hf(), _world_store()
    first_release = _first_release()
    # 2025-Q3's first release is delayed to the cutoff day itself (a shutdown-style delay).
    first_release.loc[first_release["target_quarter"] == pd.Timestamp("2025-07-01"), "label_release_date"] = CUTOFF
    if future:
        monthly = monthly.copy()
        late = monthly.index + PUBLICATION_LAG >= CUTOFF
        monthly.loc[late] = monthly.loc[late] + BIG
        quarterly = quarterly.copy()
        late = quarterly.index + pd.offsets.QuarterEnd() + PUBLICATION_LAG >= CUTOFF
        quarterly.loc[late] = quarterly.loc[late] + BIG
        hf = hf.copy()
        hf.loc[hf.index >= CUTOFF] += BIG
        store = store.copy()
        published = pd.to_datetime(store["available_from"]) < CUTOFF
        store.loc[~published, "value"] += BIG * 100
        # A revision of every earlier observation, published on the cutoff day.
        revised = store[published].assign(value=lambda d: d["value"] + BIG * 100,
                                          available_from=CUTOFF.strftime("%Y-%m-%d"),
                                          first_seen=CUTOFF.strftime("%Y-%m-%d"))
        store = pd.concat([store, revised], ignore_index=True)
        first_release = first_release.copy()
        late = pd.to_datetime(first_release["label_release_date"]) >= CUTOFF
        first_release.loc[late, "actual_first"] += BIG
    vintage = VintageSource(cache_dir=tmp_path / "no_cache", frames=_vintages(store))
    fred = store["series"].isin(list(NEW_FRED))
    inputs = replay.ReplayInputs(FakeProvider(monthly, quarterly, hf), store[~fred], vintage)
    return inputs, first_release


def _grid(labels=("2025-Q3", "2025-Q4", "2026-Q1")) -> pd.DataFrame:
    rows = []
    for label in labels:
        q = pd.Period(label.replace("-Q", "Q"), "Q").start_time
        release = q + pd.offsets.QuarterEnd() + pd.Timedelta(days=30)
        for d in pd.date_range(q + pd.Timedelta(days=7), release - pd.Timedelta(days=1), freq="14D"):
            rows.append({"quarter": label, "ref_date": d, "days_to_release": (release - d).days,
                         "actual_advance": 2.0})
    return pd.DataFrame(rows)


def _run(tmp_path, out="out", future=False, **kwargs):
    inputs, first_release = _world(tmp_path, future)
    kwargs.setdefault("grid", _grid())
    pred = replay.run_nowcast_replay(tmp_path / out, inputs=inputs, first_release=first_release,
                                     exclude_quarters=[], **kwargs)
    return pred, inputs


def test_replay_uses_only_asof_data(tmp_path):
    base, inputs = _run(tmp_path, "base")
    shifted, _ = _run(tmp_path, "shifted", future=True)
    assert (base["status"] != "error").all()

    # Every snapshot is asked for at a grid date, never later.
    grid = _grid()
    assert set(inputs.provider.calls) == set(pd.to_datetime(grid["ref_date"]))

    values = ["nowcast"] + [c for c in base if c.endswith("_value")]
    before = base["ref_date"] <= CUTOFF
    assert CUTOFF in set(base["ref_date"])  # the boundary date itself is checked
    assert before.sum() > 5 and (~before).sum() > 5
    pd.testing.assert_frame_equal(base.loc[before, values], shifted.loc[before, values])
    # The injection is visible once it is published, so the comparison above is not vacuous.
    after = ~before
    assert not np.allclose(base.loc[after, "nowcast"], shifted.loc[after, "nowcast"], equal_nan=True)

    # Each quarter is refitted at its first grid date: train_end is the last quarter whose
    # first release is dated before that date (2025-Q3's is dated the cutoff day).
    train_end = base.groupby("quarter")["train_end"].unique().map(list).to_dict()
    assert train_end == {"2025-Q3": ["2025-01-01"], "2025-Q4": ["2025-04-01"], "2026-Q1": ["2025-07-01"]}

    # Quarters refitted before the cutoff have identical coefficients; the later refit sees
    # the revisions.
    cb = pd.read_csv(tmp_path / "base" / "coefs.csv")
    cs = pd.read_csv(tmp_path / "shifted" / "coefs.csv")
    first = grid.groupby("quarter")["ref_date"].min()
    early = [q for q, d in first.items() if d <= CUTOFF]
    assert early == ["2025-Q3", "2025-Q4"]
    pd.testing.assert_frame_equal(cb[cb["quarter"].isin(early)].reset_index(drop=True),
                                  cs[cs["quarter"].isin(early)].reset_index(drop=True))
    late = cb["quarter"] == "2026-Q1"
    assert not np.allclose(cb.loc[late, "coef"], cs.loc[cs["quarter"] == "2026-Q1", "coef"])


def test_store_rows_strictly_before_reference_date(tmp_path):
    inputs, _ = _world(tmp_path, future=True)
    _, _, store, _ = inputs.at(CUTOFF)
    assert (store["available_from"] < CUTOFF).all()
    assert not store.duplicated(["series", "date"]).any()
    # The cutoff-day revision is invisible at the cutoff and is the value the day after.
    _, _, next_day, _ = inputs.at(CUTOFF + pd.Timedelta(days=1))
    key = next_day[(next_day["series"] == "philly_capex") & (next_day["date"] == pd.Timestamp("2025-01-01"))]
    old = store[(store["series"] == "philly_capex") & (store["date"] == pd.Timestamp("2025-01-01"))]
    assert float(key["value"].iloc[0]) == pytest.approx(float(old["value"].iloc[0]) + BIG * 100)


def test_replay_resumes_from_cache(tmp_path, monkeypatch):
    fits = {"n": 0}
    real = replay.fit_bundle

    def counting(*args, **kwargs):
        fits["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(replay, "fit_bundle", counting)
    first, _ = _run(tmp_path, max_quarters=2)
    assert fits["n"] == 2 and set(first["quarter"]) == {"2025-Q3", "2025-Q4"}
    assert sorted(p.name for p in (tmp_path / "out" / "cache" / "base").iterdir()) == ["2025-Q3.pkl", "2025-Q4.pkl"]

    again, _ = _run(tmp_path, max_quarters=2)
    assert fits["n"] == 2  # nothing refitted
    pd.testing.assert_frame_equal(first, again)

    full, _ = _run(tmp_path)
    assert fits["n"] == 3  # only the new quarter
    pd.testing.assert_frame_equal(full[full["quarter"] != "2026-Q1"].reset_index(drop=True), first)

    # Changed inputs invalidate the cache (the signature covers the data).
    _run(tmp_path, future=True)
    assert fits["n"] == 6

    # A new replay/model code version invalidates it too.
    monkeypatch.setattr(replay, "REPLAY_VERSION", replay.REPLAY_VERSION + 1)
    _run(tmp_path, future=True)
    assert fits["n"] == 9

    # Scoring columns come from the grid, never from the cache.
    grid = _grid().assign(actual_advance=7.5, days_to_release=lambda g: g["days_to_release"] + 1)
    rescored, _ = _run(tmp_path, future=True, grid=grid)
    assert fits["n"] == 9
    assert rescored["actual_advance"].eq(7.5).all()
    assert rescored["days_to_release"].tolist() == grid["days_to_release"].tolist()


def test_disable_group_removes_its_features(tmp_path):
    base, _ = _run(tmp_path)
    off, _ = _run(tmp_path, disable_groups=frozenset({"eia_stocks"}))
    out = tmp_path / "out"
    assert (out / "predictions.csv").exists() and (out / "predictions__eia_stocks.csv").exists()

    cb = pd.read_csv(out / "coefs.csv")
    co = pd.read_csv(out / "coefs__eia_stocks.csv")
    stocks = {"eia_crude_stocks", "eia_total_stocks"}
    assert stocks <= set(cb.loc[cb["row"] == "inventories", "feature"])
    assert not stocks & set(co["feature"])
    # Other rows are untouched; the inventories row changes.
    for key in ("pce_goods", "government", "net_exports"):
        pd.testing.assert_series_equal(base[f"{key}_value"], off[f"{key}_value"])
    assert not np.allclose(base["inventories_value"], off["inventories_value"], equal_nan=True)

    cfg = replay.without_groups(load_nowcast_config(), {"markets"})
    assert not [i for r in cfg.rows.values() for i in r.inputs if i.group == "markets" and i.enabled]
    with pytest.raises(ValueError):
        _run(tmp_path, disable_groups=frozenset({"bridge_monthly"}))


def test_grid_includes_month_1_and_2_dates(tmp_path):
    original = pd.DataFrame({
        "quarter": ["2024-Q1", "2024-Q1", "2024-Q2", "2024-Q2"],
        "ref_date": ["2024-03-04", "2024-04-22", "2024-06-03", "2024-07-22"],
        "days_to_release": [52, 3, 52, 3],
        "actual_advance": [1.6, 1.6, 2.8, 2.8],
    })
    path = tmp_path / "predictions.csv"
    original.to_csv(path, index=False)
    # Q2 is missing from the advance file: its release date and value come from the grid.
    release = pd.Series([pd.Timestamp("2024-04-25")], index=pd.DatetimeIndex(["2024-01-01"]))
    advance = pd.Series([1.6], index=pd.DatetimeIndex(["2024-01-01"]))
    grid = replay.replay_grid(path, release, advance)

    q1 = grid[grid["quarter"] == "2024-Q1"]
    months = pd.to_datetime(q1["ref_date"]).dt.month
    assert {1, 2} <= set(months)
    assert pd.Timestamp("2024-01-08") in set(q1["ref_date"]) and pd.Timestamp("2024-02-26") in set(q1["ref_date"])
    assert set(pd.to_datetime(original["ref_date"])) <= set(grid["ref_date"])
    assert len(grid) == 4 + 2 * 8
    r = grid.set_index(["quarter", "ref_date"])
    assert r.loc[("2024-Q1", pd.Timestamp("2024-01-08")), "days_to_release"] == 108
    assert r.loc[("2024-Q2", pd.Timestamp("2024-04-08")), "days_to_release"] == (pd.Timestamp("2024-07-25") - pd.Timestamp("2024-04-08")).days
    assert grid.loc[grid["quarter"] == "2024-Q2", "actual_advance"].eq(2.8).all()
    assert grid.loc[grid["quarter"] == "2024-Q1", "actual_advance"].eq(1.6).all()


def test_failing_date_is_recorded_and_run_continues(tmp_path, monkeypatch):
    inputs, first_release = _world(tmp_path)
    bad = pd.Timestamp(_grid()["ref_date"].iloc[3])
    real = inputs.at

    def at(ref):
        if pd.Timestamp(ref) == bad:
            raise OSError("snapshot unavailable")
        return real(ref)

    monkeypatch.setattr(inputs, "at", at)
    pred = replay.run_nowcast_replay(tmp_path / "out", inputs=inputs, first_release=first_release,
                                     exclude_quarters=[], grid=_grid())
    row = pred[pred["ref_date"] == bad].iloc[0]
    assert row["status"] == "error" and "snapshot unavailable" in row["error"] and np.isnan(row["nowcast"])
    assert (pred.loc[pred["ref_date"] != bad, "status"] != "error").all()
    assert {"pce_goods_actual", "net_exports_actual", "actual_advance", "ar_only_rows"} <= set(pred.columns)
    # The quarter with the failed date is not cached (it is retried next run); the others are.
    label = pred.loc[pred["ref_date"] == bad, "quarter"].iloc[0]
    cached = {p.stem for p in (tmp_path / "out" / "cache" / "base").iterdir()}
    assert label not in cached and cached == set(_grid()["quarter"]) - {label}
