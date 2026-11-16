import hashlib
import json
import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest

from gdp.nowcast_hf import fit as fit_mod
from gdp.nowcast_hf.config import BRIDGE_ROWS, BUNDLE_PATH, NOWCAST_CONFIG_PATH, load_nowcast_config
from gdp.nowcast_hf.features import TARGET_COLUMNS, build_panel
from gdp.nowcast_hf.rows import predict_row
from gdp.nowcast_hf.store import SeriesStore
from shared.paths import DATA_PROC
from tests.gdp.test_nowcast_features import _hf, _monthly, _published, _quarterly, _world_store

ASOF = date(2026, 11, 15)
Q3 = pd.Timestamp("2026-07-01")
Q2 = pd.Timestamp("2026-04-01")


def _first_release(q3_release="2026-11-20", seed=7) -> pd.DataFrame:
    """First-release labels that differ from _quarterly()'s (revised) values; each quarter
    is released 30 days after it ends, except 2026-Q3 (``q3_release``)."""
    quarters = pd.date_range("2005-01-01", "2026-07-01", freq="QS")
    rng = np.random.default_rng(seed)
    rows = []
    for q in quarters:
        released = pd.Timestamp(q3_release) if q == Q3 else q + pd.offsets.QuarterEnd() + pd.Timedelta(days=30)
        for row in BRIDGE_ROWS:
            rows.append({"target_quarter": q, "component": row, "label_release_date": released,
                         "actual_first": float(rng.normal(-3.0, 2.0))})
    return pd.DataFrame(rows)


def _inputs(cutoff=ASOF):
    return _monthly(), _quarterly(), _published(_world_store(), cutoff), _hf()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point the bundle, config and gate at tmp copies; inputs come from fixtures."""
    cfg_path = tmp_path / "gdp_nowcast.yaml"
    shutil.copy(NOWCAST_CONFIG_PATH, cfg_path)
    monkeypatch.setattr(fit_mod, "NOWCAST_CONFIG_PATH", cfg_path)
    monkeypatch.setattr(fit_mod, "GATE_PATH", tmp_path / "gdp_nowcast_gate.json")
    monkeypatch.setattr(fit_mod, "RANGE_PATH", tmp_path / "gdp_nowcast_range.json")
    monkeypatch.setattr(fit_mod, "BUNDLE_PATH", tmp_path / "proc" / "gdp_nowcast_models.pkl")
    state = {"first_release": _first_release(), "fits": 0}
    monkeypatch.setattr(fit_mod, "first_release_targets", lambda asof: state["first_release"])
    monkeypatch.setattr(fit_mod, "live_inputs", lambda asof: _inputs(asof))
    real = fit_mod.fit_bundle

    def counting(*args, **kwargs):
        state["fits"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(fit_mod, "fit_bundle", counting)
    state["cfg_path"] = cfg_path
    return state


def test_refit_only_when_config_or_train_end_changes(isolated):
    first = fit_mod.ensure_bundle(ASOF)
    assert isolated["fits"] == 1 and first.train_end == Q2
    assert fit_mod.load_bundle().fitted_at == first.fitted_at

    # Same config, gate and train_end: no refit, even on a later run date.
    again = fit_mod.ensure_bundle(date(2026, 11, 18))
    assert isolated["fits"] == 1 and again.fitted_at == first.fitted_at

    # 2026-Q3's first release (dated 11-20) is usable from 11-21: train_end moves -> refit.
    later = fit_mod.ensure_bundle(date(2026, 11, 21))
    assert isolated["fits"] == 2 and later.train_end == Q3
    fit_mod.ensure_bundle(date(2026, 11, 25))
    assert isolated["fits"] == 2

    # Any byte change to the nowcast config -> refit.
    cfg = isolated["cfg_path"]
    cfg.write_text(cfg.read_text() + "\n# touched\n")
    fit_mod.ensure_bundle(date(2026, 11, 25))
    assert isolated["fits"] == 3

    # A gate file appearing (or changing) -> refit, and the gate drops its group.
    fit_mod.GATE_PATH.write_text(json.dumps({"markets": {"keep": False}}))
    gated = fit_mod.ensure_bundle(date(2026, 11, 25))
    assert isolated["fits"] == 4
    assert gated.gate == {"markets": {"keep": False}}
    assert gated.data_signature["gate_sha256"] == hashlib.sha256(fit_mod.GATE_PATH.read_bytes()).hexdigest()
    used = {c for f in gated.fits.values() for c in f.feature_cols + f.dropped_features}
    assert not used & {"financial_conditions", "credit_spread", "yield_curve", "dollar_index", "oil_price"}
    fit_mod.ensure_bundle(date(2026, 11, 25))
    assert isolated["fits"] == 4

    # Removing the gate goes back to the sentinel hash -> refit; force always refits.
    fit_mod.GATE_PATH.unlink()
    assert fit_mod.ensure_bundle(date(2026, 11, 25)).data_signature["gate_sha256"] == fit_mod.GATE_ABSENT
    assert isolated["fits"] == 5
    fit_mod.ensure_bundle(date(2026, 11, 25), force=True)
    assert isolated["fits"] == 6

    # A stored bundle from before the R11 ar_only fallback -> refit; the refit has fallbacks.
    old = fit_mod.load_bundle()
    for f in old.fits.values():
        f.fallback = None
    fit_mod.save_bundle(old, fit_mod.BUNDLE_PATH)
    fresh = fit_mod.ensure_bundle(date(2026, 11, 25))
    assert isolated["fits"] == 7 and all(f.fallback for f in fresh.fits.values())
    fit_mod.ensure_bundle(date(2026, 11, 25))
    assert isolated["fits"] == 7


def test_range_table_is_attached_and_a_change_refits(isolated):
    assert fit_mod.ensure_bundle(ASOF).range_table is None
    table = {"level": 0.9, "half_width": {"1_7d": 0.5}}
    fit_mod.RANGE_PATH.write_text(json.dumps(table))
    attached = fit_mod.ensure_bundle(ASOF)
    assert isolated["fits"] == 2 and attached.range_table == table
    assert attached.data_signature["range_sha256"] == hashlib.sha256(fit_mod.RANGE_PATH.read_bytes()).hexdigest()
    fit_mod.ensure_bundle(ASOF)
    assert isolated["fits"] == 2
    fit_mod.RANGE_PATH.write_text(json.dumps({"level": 0.9, "half_width": {"1_7d": 0.6}}))
    assert fit_mod.ensure_bundle(ASOF).range_table["half_width"]["1_7d"] == 0.6
    assert isolated["fits"] == 3


def test_fit_bundle_never_reads_the_range_file(isolated):
    fit_mod.RANGE_PATH.write_text(json.dumps({"half_width": {"1_7d": 9.9}}))
    monthly, quarterly, store, hf = _inputs()
    bundle = fit_mod.fit_bundle(ASOF, monthly=monthly, quarterly=quarterly, store=store, hf=hf,
                                cfg=fit_mod.load_nowcast_config(), gate=None, first_release=_first_release())
    assert bundle.range_table is None


def _tree(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_bundle_written_to_own_path_only(tmp_path, monkeypatch):
    assert BUNDLE_PATH == DATA_PROC / "gdp_nowcast_models.pkl"
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "gdp_models.pkl").write_bytes(b"forecast models: must not change")
    _monthly().to_csv(proc / "gdp_monthly.csv")
    _quarterly().to_csv(proc / "gdp_quarterly.csv")
    _hf().to_parquet(proc / "gdp_daily_hf.parquet")
    store = SeriesStore(proc / "gdp_nowcast")
    world = _world_store()
    source = {"eia": "eia_", "dts": "dts_", "census_advance": "advance_"}
    for name, prefix in source.items():
        store.upsert(name, world[world["series"].str.startswith(prefix)])
    store.upsert("fred_inputs", world[~world["series"].str.startswith(tuple(source.values()))])

    monkeypatch.setattr(fit_mod, "MONTHLY_PATH", proc / "gdp_monthly.csv")
    monkeypatch.setattr(fit_mod, "QUARTERLY_PATH", proc / "gdp_quarterly.csv")
    monkeypatch.setattr(fit_mod, "HF_PATH", proc / "gdp_daily_hf.parquet")
    monkeypatch.setattr(fit_mod, "DATA_DIR", proc / "gdp_nowcast")
    monkeypatch.setattr(fit_mod, "BUNDLE_PATH", proc / "gdp_nowcast_models.pkl")
    monkeypatch.setattr(fit_mod, "GATE_PATH", tmp_path / "absent_gate.json")
    monkeypatch.setattr(fit_mod, "first_release_targets", lambda asof: _first_release())

    before = _tree(proc)
    bundle = fit_mod.ensure_bundle(ASOF)
    after = _tree(proc)

    new = set(after) - set(before)
    assert new == {fit_mod.BUNDLE_PATH.relative_to(proc)}
    assert {k: after[k] for k in before} == before  # gdp_models.pkl and inputs untouched
    assert not list(proc.rglob("*.tmp"))
    loaded = fit_mod.load_bundle()
    assert loaded.fitted_at == bundle.fitted_at and set(loaded.fits) == set(BRIDGE_ROWS)
    assert all(f.n_obs > 0 for f in loaded.fits.values())


def test_targets_are_first_release():
    fr = _first_release(q3_release=ASOF.isoformat())  # released on asof: not yet usable
    monthly, quarterly, store, hf = _inputs()
    cfg = load_nowcast_config()
    bundle = fit_mod.fit_bundle(ASOF, monthly=monthly, quarterly=quarterly, store=store, hf=hf,
                                cfg=cfg, gate=None, first_release=fr,
                                exclude_quarters=["2020-01-01", "2020-04-01", "2020-07-01"])
    assert bundle.train_end == Q2
    assert bundle.data_signature["fit_errors"] == {}

    panel = fit_mod.apply_first_release(build_panel(cfg, monthly, quarterly, store, hf, ASOF), fr, ASOF)
    labels = fr.pivot(index="target_quarter", columns="component", values="actual_first")
    revised = quarterly.reindex(panel.index)
    # The revised frame has a 2026-Q3 value, but its first release is dated asof: blank.
    assert revised.loc[Q3].notna().all() and panel.loc[Q3, list(TARGET_COLUMNS.values())].isna().all()

    for row, f in bundle.fits.items():
        quarters = f.resid.index
        assert len(quarters) == f.n_obs >= 16
        assert quarters.max() <= Q2
        assert not quarters.isin(pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01"])).any()
        fitted = pd.Series([predict_row(f, panel, q)[0] for q in quarters], index=quarters)
        # fitted + residual reproduces the first-release label, not the revised value
        np.testing.assert_allclose(fitted + f.resid, labels.loc[quarters, row], atol=1e-9)
        assert not np.allclose(fitted + f.resid, revised.loc[quarters, TARGET_COLUMNS[row]])


# --------------------------------------------------------------------------- target cache (R18)


def _hashes(directory) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


@pytest.fixture
def forecast_cache(tmp_path):
    """A copy of the seven component series from the forecast's committed cache."""
    src = tmp_path / "forecast_cache"
    src.mkdir()
    for sid in fit_mod.TARGET_SERIES.values():
        for suffix in (".csv", ".manifest.json"):
            shutil.copy(fit_mod.FORECAST_TARGET_CACHE_DIR / f"{sid}{suffix}", src / f"{sid}{suffix}")
    return src


def test_target_cache_seeded_from_forecast_cache_read_only(tmp_path, forecast_cache, monkeypatch):
    own = tmp_path / "target_cache"
    monkeypatch.setattr(fit_mod, "TARGET_CACHE_DIR", own)
    assert fit_mod._default_target_provider().cache_dir == fit_mod.FORECAST_TARGET_CACHE_DIR
    before = _hashes(forecast_cache)
    assert sorted(fit_mod.seed_target_cache(own, forecast_cache)) == sorted(fit_mod.TARGET_SERIES.values())
    assert _hashes(own) == before == _hashes(forecast_cache)
    assert fit_mod.seed_target_cache(own, forecast_cache) == []  # present: never re-copied
    provider = fit_mod._default_target_provider()
    assert provider.cache_dir == own and set(provider.frames) == set(fit_mod.TARGET_SERIES.values())


class _FakeALFRED:
    """Answers GCEC1 with one extra (newer) release; every other series is down."""

    def __init__(self, cache_dir):
        self.cache_dir, self.asked, self.last_audit = cache_dir, [], {}

    def get_series_all_releases(self, sid):
        self.asked.append(sid)
        if sid != "GCEC1":
            raise ConnectionError("ALFRED down")
        frame = pd.read_csv(self.cache_dir / "GCEC1.csv")
        frame.loc[len(frame)] = ["2026-07-01", "2026-10-30", 9999.0]
        self.last_audit = {"pagination_complete": True, "observation_start": "2004-01-01",
                           "realtime_start": "2000-01-01"}
        return frame


def test_refresh_target_cache_keeps_old_copy_on_failure(tmp_path, forecast_cache, monkeypatch):
    own = tmp_path / "target_cache"
    monkeypatch.setattr(fit_mod, "TARGET_CACHE_DIR", own)
    monkeypatch.setattr(fit_mod, "FORECAST_TARGET_CACHE_DIR", forecast_cache)
    original = _hashes(forecast_cache)
    fred = _FakeALFRED(forecast_cache)
    errors = fit_mod.refresh_target_cache(fred=fred)  # seeds, then refreshes
    assert sorted(fred.asked) == sorted(fit_mod.TARGET_SERIES.values())  # the seven only
    assert errors.pop("GCEC1") is None
    assert set(errors.values()) == {"ConnectionError"}
    assert _hashes(forecast_cache) == original  # the forecast's cache is never written
    after = _hashes(own)
    assert after["GCEC1.csv"] != original["GCEC1.csv"]
    unchanged = {k for k in original if not k.startswith("GCEC1.")}
    assert {k: after[k] for k in unchanged} == {k: original[k] for k in unchanged}  # old copies kept
    provider = fit_mod._default_target_provider()
    assert provider.cache_dir == own
    gov = provider.frames["GCEC1"]
    assert (gov["realtime_start"] == pd.Timestamp("2026-10-30")).any()


def test_refresh_target_cache_stops_at_its_deadline(tmp_path, forecast_cache, monkeypatch):
    """The refit's target-cache refresh has its own 180 s budget (fake clock): series not
    started in time are BudgetExceeded and keep their old copies."""
    own = tmp_path / "target_cache"
    monkeypatch.setattr(fit_mod, "TARGET_CACHE_DIR", own)
    monkeypatch.setattr(fit_mod, "FORECAST_TARGET_CACHE_DIR", forecast_cache)
    clock = {"t": 0.0}

    class Slow:
        last_audit = {"pagination_complete": True, "observation_start": "2004-01-01",
                      "realtime_start": "2000-01-01"}

        def __init__(self):
            self.asked = []

        def get_series_all_releases(self, sid):
            self.asked.append(sid)
            clock["t"] += 70.0
            return pd.read_csv(forecast_cache / f"{sid}.csv")

    fred = Slow()
    assert fit_mod.TARGET_REFRESH_BUDGET_S == 180.0
    errors = fit_mod.refresh_target_cache(fred=fred, clock=lambda: clock["t"])
    assert len(fred.asked) == 3 and clock["t"] == 210.0  # started at 0, 70 and 140 s
    assert sorted(sid for sid, e in errors.items() if e is None) == sorted(fred.asked)
    assert {e for e in errors.values() if e} == {"BudgetExceeded"}
    assert sum(e == "BudgetExceeded" for e in errors.values()) == len(fit_mod.TARGET_SERIES) - 3
    assert all((own / f"{sid}.csv").exists() for sid in fit_mod.TARGET_SERIES.values())  # old copies kept
