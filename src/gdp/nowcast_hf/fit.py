"""Fit the seven nowcast rows into one bundle, stored apart from the forecast's models.

Targets. Each row is trained on its component's **first-release** value, the label the
forecast's own causal evaluation uses: ``gdp.backtest.hf_training_panel.
first_component_outcomes`` over the forecast's ALFRED vintage cache
(``GDPVintageInputs``). Real levels are taken from one vintage (the first one carrying the
quarter) and turned into q/q SAAR; inventories and net exports are the first published pp
contribution. The forecast's live refit trains on the revised ``gdp_quarterly.csv``
instead; the nowcast does not, because the nowcast is scored against what BEA first
prints. Where ALFRED coverage starts late (pce_goods, inventories and net exports before
2013) the label is the first archived vintage, as in the forecast's backtest.

Target cache (ruling R18). The nowcast reads its own copy of the seven component series,
``TARGET_CACHE_DIR`` (``data/processed/gdp_nowcast/target_cache/``). ``seed_target_cache``
fills it by copying from the forecast's committed cache
(``results/backtest/gdp_vintages/input_cache``), which the nowcast never writes;
``refresh_target_cache`` (the refit's ``gdp_nowcast`` step) re-fetches the seven series from
ALFRED into it, so ``train_end`` advances after each advance release. ``first_release_targets``
reads the nowcast cache when all seven series load from it, else the forecast's cache.

A quarter's target is used only if its first release is dated before ``asof`` (strict, as
``select_vintage``). The training end is the last quarter whose first releases for all
seven components are dated before ``asof``. The panel's target columns are overwritten
with those values (``apply_first_release``), so the AR term is the lagged first release
too; live prediction must apply the same overwrite.

Range table. ``ensure_bundle`` attaches the committed range file (``range.RANGE_PATH``, written by
the results report from the final gated replay) as ``bundle.range_table``; ``fit_bundle`` only
stores the table it is handed, so a past-dated backtest fit never reads or writes it.

Refit gate. ``ensure_bundle`` refits only when the nowcast config file's sha256, the gate
file's sha256 (absent -> ``GATE_ABSENT``), the range file's sha256 or ``train_end`` changes, when a stored fit predates
the R11 ``ar_only`` fallback, or on ``force``. It
writes ``BUNDLE_PATH`` atomically and touches no forecast file: the forecast's monthly,
quarterly and daily-HF files are only read, and ``gdp_models.pkl`` is never opened.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gdp.backtest.hf_training_panel import first_component_outcomes
from gdp.data.daily_fetcher import PARQUET_PATH as HF_PATH
from gdp.data.daily_fetcher import load_daily_hf
from gdp.data.fred_fetcher import prepare_gdp_inputs
from gdp.data.vintage_inputs import CACHE_DIR as FORECAST_TARGET_CACHE_DIR
from gdp.data.vintage_inputs import CONTRIBUTION_SERIES, LEVEL_SERIES, GDPVintageInputs
from gdp.nowcast_hf.budget import Deadline, DeadlineFred, DeadlineSession
from gdp.nowcast_hf.config import (
    BRIDGE_ROWS, BUNDLE_PATH, COMPONENTS_CONFIG_PATH, DATA_DIR, NOWCAST_CONFIG_PATH,
    NowcastConfig, enabled_inputs, load_nowcast_config,
)
from gdp.nowcast_hf.features import TARGET_COLUMNS, build_panel
from gdp.nowcast_hf.range import RANGE_PATH
from gdp.nowcast_hf.rows import COVID_QUARTERS, RowFit, fit_row
from gdp.nowcast_hf.store import SeriesStore, _atomic_write
from shared.paths import DATA_PROC

GATE_PATH = NOWCAST_CONFIG_PATH.parent / "gdp_nowcast_gate.json"
GATE_ABSENT = "absent"
MONTHLY_PATH = DATA_PROC / "gdp_monthly.csv"
QUARTERLY_PATH = DATA_PROC / "gdp_quarterly.csv"
TARGET_SOURCE = "first_component_outcomes over GDPVintageInputs (ALFRED first release)"
_FIRST_RELEASE_COLUMNS = ("target_quarter", "component", "label_release_date", "actual_first")
TARGET_CACHE_DIR = DATA_DIR / "target_cache"
TARGET_REFRESH_BUDGET_S = 180.0  # the refit's target-cache refresh, seconds
# Row -> the ALFRED series its first-release label is read from (the forecast's own mapping).
TARGET_SERIES = {row: {**LEVEL_SERIES, **CONTRIBUTION_SERIES}[f"{row}_growth"] for row in BRIDGE_ROWS}


@dataclass
class NowcastBundle:
    fits: dict[str, RowFit]
    config_sha256: str
    data_signature: dict
    fitted_at: str
    train_end: pd.Timestamp
    gate: dict | None  # the gate file's content; None when the file is absent
    range_table: dict | None = None


# --------------------------------------------------------------------------- hashes / gate


def _sha256(data: bytes | None) -> str:
    return GATE_ABSENT if data is None else hashlib.sha256(data).hexdigest()


def _read_optional(path: Path) -> bytes | None:
    path = Path(path)
    return path.read_bytes() if path.exists() else None


def config_sha256(path: Path | None = None) -> str:
    return _sha256(Path(path or NOWCAST_CONFIG_PATH).read_bytes())


def gate_sha256(path: Path | None = None) -> str:
    return _sha256(_read_optional(path or GATE_PATH))


def load_gate(path: Path | None = None) -> dict | None:
    raw = _read_optional(path or GATE_PATH)
    return None if raw is None else json.loads(raw)


def forecast_exclude_quarters() -> list[str]:
    """The forecast config's ``meta.exclude_quarters`` (read-only); COVID_QUARTERS if unset."""
    meta = yaml.safe_load(Path(COMPONENTS_CONFIG_PATH).read_text()).get("meta") or {}
    return list(meta.get("exclude_quarters") or COVID_QUARTERS)


# --------------------------------------------------------------------------- targets


def _cache_files(cache_dir: Path, sid: str) -> tuple[Path, Path]:
    csv = Path(cache_dir) / f"{sid}.csv"
    return csv, csv.with_suffix(".manifest.json")


def seed_target_cache(cache_dir: Path | None = None, source: Path | None = None) -> list[str]:
    """Copy each component series (CSV and manifest) that ``cache_dir`` lacks from the
    forecast's cache ``source``; returns the series ids copied. ``source`` is only read."""
    cache_dir = Path(cache_dir or TARGET_CACHE_DIR)
    source = Path(source or FORECAST_TARGET_CACHE_DIR)
    copied = []
    for sid in TARGET_SERIES.values():
        dest, src = _cache_files(cache_dir, sid), _cache_files(source, sid)
        if all(p.exists() for p in dest) or not all(p.exists() for p in src):
            continue
        cache_dir.mkdir(parents=True, exist_ok=True)
        for s, d in zip(src, dest):
            shutil.copyfile(s, d)
        copied.append(sid)
    return copied


def target_provider(cache_dir: Path | None = None) -> GDPVintageInputs:
    """``GDPVintageInputs`` over the nowcast's target cache, narrowed to the seven component
    series (so ``fetch`` touches only those)."""
    provider = GDPVintageInputs(cache_dir=Path(cache_dir or TARGET_CACHE_DIR))
    provider.mapping = {"quarterly": {f"{row}_growth": sid for row, sid in TARGET_SERIES.items()}}
    return provider


def refresh_target_cache(cache_dir: Path | None = None, fred=None, *,
                         budget_s: float | None = TARGET_REFRESH_BUDGET_S,
                         clock=time.monotonic) -> dict[str, str | None]:
    """Seed the target cache if needed, then re-fetch the seven series from ALFRED into it.
    Per series: None, or the error class name; a failed series keeps its old cache file.
    The re-fetch stops at ``budget_s`` seconds: a series not started by then is
    ``BudgetExceeded`` (and keeps its old copy), and request timeouts are cut to the time left."""
    from shared.vintage import PaginatedALFRED

    cache_dir = Path(cache_dir or TARGET_CACHE_DIR)
    seed_target_cache(cache_dir)
    provider = target_provider(cache_dir)
    deadline = Deadline(budget_s, clock)
    fred = fred or PaginatedALFRED(session=DeadlineSession(deadline))
    provider.fetch(refresh=True, fred=DeadlineFred(fred, deadline))
    return {sid: provider.errors.get(sid) for sid in TARGET_SERIES.values()}


def _default_target_provider() -> GDPVintageInputs:
    """The nowcast's target cache when every component series loads from it, else the
    forecast's committed cache (read-only)."""
    own = target_provider()
    if all(sid in own.frames for sid in TARGET_SERIES.values()):
        return own
    return GDPVintageInputs()


def first_release_targets(asof: date, provider: GDPVintageInputs | None = None) -> pd.DataFrame:
    """Long frame (``target_quarter, component, label_release_date, actual_first, ...``) of
    every component's first release, train_start through the quarter of ``asof``. The
    default provider is the nowcast's target cache (module docstring)."""
    provider = provider or _default_target_provider()
    start = pd.Period(provider.config.get("meta", {}).get("train_start", "2005-Q1"), "Q").start_time
    quarters = pd.date_range(start, pd.Timestamp(asof).to_period("Q").start_time, freq="QS")
    return first_component_outcomes(provider, quarters, list(BRIDGE_ROWS))


def _released(first_release: pd.DataFrame, asof) -> pd.DataFrame:
    """Rows whose first release is dated before ``asof`` and finite."""
    missing = set(_FIRST_RELEASE_COLUMNS) - set(first_release.columns)
    if missing:
        raise ValueError(f"first-release frame lacks {sorted(missing)}")
    df = first_release.copy()
    df["target_quarter"] = pd.to_datetime(df["target_quarter"]).dt.to_period("Q").dt.start_time
    released = pd.to_datetime(df["label_release_date"]) < pd.Timestamp(asof).normalize()
    finite = np.isfinite(pd.to_numeric(df["actual_first"], errors="coerce").astype(float))
    return df[released & finite]


def last_released_quarter(first_release: pd.DataFrame, asof) -> pd.Timestamp:
    """The last quarter whose first release of every component is dated before ``asof``."""
    known = _released(first_release, asof)
    have = known.groupby("target_quarter")["component"].agg(set)
    complete = have[have.map(lambda s: set(BRIDGE_ROWS) <= s)]
    if complete.empty:
        raise ValueError(f"no quarter has all component first releases before {asof}")
    return pd.Timestamp(complete.index.max())


def apply_first_release(panel: pd.DataFrame, first_release: pd.DataFrame, asof) -> pd.DataFrame:
    """``panel`` with every target column replaced by the component's first release,
    blank for a quarter whose first release is not dated before ``asof``."""
    wide = _released(first_release, asof).pivot_table(
        index="target_quarter", columns="component", values="actual_first", aggfunc="first")
    out = panel.copy()
    for row, col in TARGET_COLUMNS.items():
        out[col] = wide[row].reindex(out.index).astype(float) if row in wide else np.nan
    return out


# --------------------------------------------------------------------------- fit


def fit_bundle(asof: date, *, monthly: pd.DataFrame, quarterly: pd.DataFrame,
               store: pd.DataFrame, hf: pd.DataFrame, cfg: NowcastConfig, gate: dict | None,
               first_release: pd.DataFrame | None = None, exclude_quarters=None,
               config_sha: str | None = None, gate_sha: str | None = None,
               range_table: dict | None = None, range_sha: str | None = None) -> NowcastBundle:
    """Fit every row on data published before ``asof`` with first-release targets.

    ``first_release`` defaults to ``first_release_targets(asof)``; ``exclude_quarters`` to
    the forecast config's list. ``config_sha``/``gate_sha`` default to the hashes of the
    nowcast config and gate files. ``range_table`` (and its ``range_sha``) is stored as given. The gate drops inputs as ``enabled_inputs(cfg, gate)``.
    A row whose fit raises is left out of ``fits`` and its error is recorded in
    ``data_signature['fit_errors']`` (the headline then shows it as missing).
    """
    first_release = first_release_targets(asof) if first_release is None else first_release
    exclude = forecast_exclude_quarters() if exclude_quarters is None else list(exclude_quarters)
    train_end = last_released_quarter(first_release, asof)
    panel = build_panel(cfg, monthly, quarterly, store, hf, asof)
    panel = apply_first_release(panel, first_release, asof)

    kept = enabled_inputs(cfg, gate)
    fits: dict[str, RowFit] = {}
    errors: dict[str, str] = {}
    for key, spec in cfg.rows.items():
        row_spec = replace(spec, inputs=[s for k, s in kept if k == key])
        try:
            fits[key] = fit_row(panel, row_spec, train_end, exclude)
        except Exception as exc:  # one row failing must not lose the others
            errors[key] = f"{type(exc).__name__}: {exc}"

    targets = panel.loc[:train_end, list(TARGET_COLUMNS.values())]
    signature = {
        "asof": pd.Timestamp(asof).date().isoformat(),
        "train_end": train_end.date().isoformat(),
        "gate_sha256": gate_sha256() if gate_sha is None else gate_sha,
        "range_sha256": GATE_ABSENT if range_sha is None else range_sha,
        "target_source": TARGET_SOURCE,
        "targets_sha256": hashlib.sha256(
            targets.to_json(orient="split", date_format="iso", double_precision=15).encode()
        ).hexdigest(),
        "exclude_quarters": exclude,
        "panel_quarters": [panel.index.min().date().isoformat(), panel.index.max().date().isoformat()],
        "fit_errors": errors,
    }
    return NowcastBundle(
        fits=fits,
        config_sha256=config_sha256() if config_sha is None else config_sha,
        data_signature=signature,
        fitted_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        train_end=train_end,
        gate=gate,
        range_table=range_table,
    )


# --------------------------------------------------------------------------- persistence


def load_bundle(path: Path | None = None) -> NowcastBundle | None:
    """The stored bundle, or None when it is absent or unreadable (a refit replaces it)."""
    path = Path(path or BUNDLE_PATH)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            bundle = pickle.load(f)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError):
        return None
    return bundle if isinstance(bundle, NowcastBundle) else None


def save_bundle(bundle: NowcastBundle, path: Path | None = None) -> Path:
    path = Path(path or BUNDLE_PATH)
    _atomic_write(path, pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
    return path


def live_inputs(asof: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(monthly, quarterly, store, hf) read the way the forecast's daily run reads them;
    every file is opened read-only."""
    monthly = prepare_gdp_inputs(
        pd.read_csv(MONTHLY_PATH, index_col="date", parse_dates=True), compute_monthly=False)
    quarterly = pd.read_csv(QUARTERLY_PATH, index_col="date", parse_dates=True)
    store = SeriesStore(DATA_DIR).asof(asof)
    hf = load_daily_hf(HF_PATH)
    return monthly, quarterly, store, hf


def ensure_bundle(asof: date, *, force: bool = False) -> NowcastBundle:
    """The current bundle, refitted only when the config sha256, the gate file sha256, the range
    file sha256 or ``train_end`` changed (or ``force``). Writes ``BUNDLE_PATH`` only."""
    cfg_sha = config_sha256()
    gate_bytes = _read_optional(GATE_PATH)
    g_sha = _sha256(gate_bytes)
    range_bytes = _read_optional(RANGE_PATH)
    r_sha = _sha256(range_bytes)
    first_release = first_release_targets(asof)
    train_end = last_released_quarter(first_release, asof)

    current = None if force else load_bundle()
    if (current is not None and current.config_sha256 == cfg_sha
            and current.data_signature.get("gate_sha256") == g_sha
            and current.data_signature.get("range_sha256") == r_sha
            and pd.Timestamp(current.train_end) == train_end
            and all(f.fallback is not None for f in current.fits.values())):  # pre-R11 bundles refit
        return current

    monthly, quarterly, store, hf = live_inputs(asof)
    bundle = fit_bundle(
        asof, monthly=monthly, quarterly=quarterly, store=store, hf=hf,
        cfg=load_nowcast_config(NOWCAST_CONFIG_PATH),
        gate=None if gate_bytes is None else json.loads(gate_bytes),
        first_release=first_release, config_sha=cfg_sha, gate_sha=g_sha,
        range_table=None if range_bytes is None else json.loads(range_bytes), range_sha=r_sha,
    )
    save_bundle(bundle)
    return bundle
