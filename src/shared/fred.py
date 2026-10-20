"""
fred.py — Unified FRED fetcher for the macro-nowcast monorepo
==============================================================
Collects every monthly FRED series each system's config declares, fetches
the deduplicated union in ONE FRED session, then routes per-system frames.

Per the GDP integration spec (2026-05-29): the fetcher persists PER-SYSTEM
monthly frames — data/processed/{system}_monthly.csv — never a single
shared macro_monthly.csv. Each system's frame contains only its own
columns, resampled with that system's own convention, and post-processed
with that system's own transforms, so the result is column-for-column
identical to what the system's standalone fetcher produced.

Adding a system later (e.g. GDP) = registering a collector + postprocessor
in SYSTEMS below.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import pandas as pd

from shared.paths import ROOT, DATA_PROC


@dataclass(frozen=True)
class SeriesSpec:
    """One series request: local column name, FRED id, resample rule."""
    name: str
    fred_id: str
    how: str                  # "last" or "mean" (after .resample("MS"))
    observation_start: str


# --------------------------------------------------------------------------
# Per-system collectors — reuse each system's own config walkers so the
# shared batch stays in lockstep with the standalone fetchers.
# --------------------------------------------------------------------------

def _labor_specs() -> list[SeriesSpec]:
    from labor.data.fred_fetcher import _load_config, _collect_fred_series
    config = _load_config()
    obs = config.get("meta", {}).get("observation_start", "2005-01-01")
    return [SeriesSpec(name, sid, "last", obs)
            for name, sid in _collect_fred_series(config).items()]


def _labor_post(df: pd.DataFrame) -> pd.DataFrame:
    from labor.data.fred_fetcher import _load_config, apply_target_transforms
    from labor.data.transforms import compute_all_transforms
    df = df.dropna(how="all")
    df = apply_target_transforms(df, _load_config())
    return compute_all_transforms(df)


def _inflation_specs() -> list[SeriesSpec]:
    from inflation.data.fred_fetcher import _load_config, _collect_fred_series
    config = _load_config()
    obs = config.get("meta", {}).get("observation_start", "2010-01-01")
    monthly, daily = _collect_fred_series(config)
    specs = [SeriesSpec(name, sid, "last", obs) for name, sid in monthly.items()]
    specs += [SeriesSpec(name, sid, "mean", obs) for name, sid in daily.items()]
    # JOLTS quit rate: special-cased in the standalone fetcher
    specs.append(SeriesSpec("jolts_quits_rt", "JTSQUR", "last", "2001-01-01"))
    return specs


def _inflation_post(df: pd.DataFrame) -> pd.DataFrame:
    from inflation.data.transforms import compute_yoy_mom
    return compute_yoy_mom(df.dropna(how="all"))


def _gdp_specs() -> list[SeriesSpec]:
    from gdp.data.fred_fetcher import _load_config, _collect_fred_series
    config = _load_config()
    obs = config.get("meta", {}).get("observation_start", "2005-01-01")
    return [SeriesSpec(name, sid, "last", obs)
            for name, sid in _collect_fred_series(config).items()]


def _gdp_post(df: pd.DataFrame) -> pd.DataFrame:
    # Mirrors gdp.data.fred_fetcher.fetch_all: dropna then YoY/MoM transforms.
    # GDP consumes this MONTHLY frame and re-aggregates to quarterly itself
    # (resample("QS").mean()), so the aggregation semantics stay standalone-
    # identical (guarded by tests/gdp/test_shared_fred_gdp.py).
    from gdp.data.fred_fetcher import prepare_gdp_inputs
    return prepare_gdp_inputs(df.dropna(how="all"))


SYSTEMS = {
    "labor": (_labor_specs, _labor_post),
    "inflation": (_inflation_specs, _inflation_post),
    "gdp": (_gdp_specs, _gdp_post),
}


# --------------------------------------------------------------------------
# Batch fetch
# --------------------------------------------------------------------------

def collect_all_series(systems: list[str] | None = None) -> dict[str, list[SeriesSpec]]:
    """{system: [SeriesSpec, ...]} for every requested system."""
    systems = systems or list(SYSTEMS)
    return {s: SYSTEMS[s][0]() for s in systems}


RETRY_DELAYS = (2, 10)   # seconds between the three attempts per series


def batch_fetch_raw(specs_by_system: dict[str, list[SeriesSpec]], client=None):
    """Fetch each unique FRED id exactly once (single session).

    Returns {fred_id: raw pd.Series}. Each id is fetched from the EARLIEST
    observation_start any system requests, then truncated/resampled
    per-system afterwards, so sharing the raw pull is exact.
    """
    if client is None:
        from fredapi import Fred
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        client = Fred(api_key=os.getenv("FRED_API_KEY"))

    starts: dict[str, str] = {}
    for specs in specs_by_system.values():
        for sp in specs:
            cur = starts.get(sp.fred_id)
            if cur is None or sp.observation_start < cur:
                starts[sp.fred_id] = sp.observation_start

    raw: dict[str, pd.Series] = {}
    for sid, start in starts.items():
        # Transient FRED errors (often reported with an empty message) would
        # otherwise leave the cached value in place until the next run.
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                raw[sid] = client.get_series(sid, observation_start=start)
                print(f"  OK: {sid} — {len(raw[sid])} obs")
                break
            except Exception as e:
                if attempt == len(RETRY_DELAYS):
                    print(f"  WARN: Could not fetch {sid} after {attempt + 1} attempts: {e!r}")
                else:
                    time.sleep(RETRY_DELAYS[attempt])
    return raw


def _frame_for_system(specs: list[SeriesSpec], raw: dict[str, pd.Series]) -> pd.DataFrame:
    data = {}
    for sp in specs:
        s = raw.get(sp.fred_id)
        if s is None:
            continue
        s = s[s.index >= pd.Timestamp(sp.observation_start)]
        s = s.resample("MS").mean() if sp.how == "mean" else s.resample("MS").last()
        data[sp.name] = s
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def fetch_for_systems(systems: list[str] | None = None,
                      save: bool = True) -> dict[str, pd.DataFrame]:
    """Top-level: collect series from every system config, fetch the
    deduplicated union in one session, route + post-process per system,
    and persist data/processed/{system}_monthly.csv frames."""
    specs_by_system = collect_all_series(systems)
    n_unique = len({sp.fred_id for specs in specs_by_system.values() for sp in specs})
    n_total = sum(len(specs) for specs in specs_by_system.values())
    print(f"Shared FRED batch: {n_total} series requested across "
          f"{len(specs_by_system)} systems, {n_unique} unique FRED ids")
    raw = batch_fetch_raw(specs_by_system)

    frames: dict[str, pd.DataFrame] = {}
    for system, specs in specs_by_system.items():
        df = _frame_for_system(specs, raw)
        path = DATA_PROC / f"{system}_monthly.csv"
        # Preserve unavailable provider cells, but rebuild transforms from raw
        # levels so revisions never reuse stale derivatives (or difference NFP twice).
        if save and path.exists():
            cached = pd.read_csv(path, index_col="date", parse_dates=True)
            if system == 'gdp':
                from gdp.data.source_contracts import canonicalize_columns
                from gdp.data.fred_fetcher import collapse_quarterly_levels
                cached = collapse_quarterly_levels(canonicalize_columns(cached))
            levels = {}
            for sp in specs:
                level = f"{sp.fred_id.lower()}_level"
                col = level if system == "labor" and level in cached else sp.name
                if col in cached:
                    levels[sp.name] = cached[col]
            df = df.combine_first(pd.DataFrame(levels)).sort_index()
        if df.empty:
            raise RuntimeError(f"{system}: monthly FRED refresh returned no usable data")
        post = SYSTEMS[system][1]
        df = post(df)
        frames[system] = df
        if save:
            path = DATA_PROC / f"{system}_monthly.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path)
            print(f"  saved {path.name}: {df.shape[0]} rows x {df.shape[1]} cols")
    return frames
