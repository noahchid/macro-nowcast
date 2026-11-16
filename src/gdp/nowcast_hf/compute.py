"""Live daily nowcast: refresh the new sources, build today's panel, predict every row
from the fitted bundle and sum the headline.

Read-only toward the forecast: ``gdp_monthly.csv``, ``gdp_quarterly.csv`` and the daily HF
parquet are read through ``fit.live_inputs`` (the forecast's own loaders). With
``fetch=False`` nothing is written at all; with ``fetch=True`` only the nowcast store
(``data/processed/gdp_nowcast/``) is written, by the source refreshers.

Target quarter. The earliest quarter whose advance GDP is not dated before ``run_date``:
one past the latest quarter released before ``run_date`` according to either the advance
release-date file or the first-release table (the table also covers quarters the file has
not caught up with).

Refresh budget. ``refresh_sources`` runs the refreshers in turn against one deadline,
``REFRESH_BUDGET_S`` seconds in all; each gets the time left (capped at its own default
budget, if it has one). A source not started in time is recorded as ``SKIPPED`` and is
stale like any failed refresh.

Staleness. A source is stale when its refresh returned an error, or its newest observation
is older than its cadence: see ``DTS_BUSINESS_DAYS``, ``STALE_AFTER_DAYS`` (judged per series)
and ``ADVANCE_DAYS`` (measured from the observation date, except Census advance, which is measured from the newest
report's publication date). A stale source is still used as is; the
run continues.

``ci`` is the bundle's 90% range for today's horizon (``range.ci_for``) around the headline: the
days to the advance release come from the advance release dates when the target quarter's is
known and still ahead, else ``ESTIMATED_RELEASE_LAG_DAYS`` after the quarter's end. It is None
without a range table or when the headline is unavailable.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from gdp.data.advance_gdp import load_advance_release_dates
from gdp.nowcast_hf.budget import Deadline
from gdp.nowcast_hf.config import DATA_DIR, NOWCAST_CONFIG_PATH, enabled_inputs, load_nowcast_config
from gdp.nowcast_hf.features import (
    ADVANCE_PANEL_COLUMNS, _hf_column, _hf_columns_by_id, build_panel,
)
from gdp.nowcast_hf.fit import NowcastBundle, apply_first_release, first_release_targets, live_inputs, load_bundle
from gdp.nowcast_hf.headline import HeadlineResult, headline
from gdp.nowcast_hf.range import ci_for
from gdp.nowcast_hf.rows import CARRIED_KEY, KIND_KEY, coefs_used, predict_row
from gdp.nowcast_hf.store import SeriesStore

SOURCE_MODULES = {  # source key -> (module under gdp.nowcast_hf.sources, refresh function)
    "dts": ("dts", "refresh_dts"),
    "eia": ("eia", "refresh_eia"),
    "tsa": ("tsa", "refresh_tsa"),
    "census_advance": ("census_advance", "refresh_advance"),
    "fred_inputs": ("fred_inputs", "refresh_fred_inputs"),
}
REFRESH_BUDGET_S = 240.0  # all source refreshes together, seconds
SKIPPED = "skipped: refresh budget spent"
DTS_BUSINESS_DAYS = 5  # DTS: stale after 5 business days without a new record date
# Calendar days after which a series is stale, by its InputSpec.frequency. Each series is
# judged on its own newest observation; a source/group is stale when any series it feeds
# into a fitted row is stale. A frequency with no rule (monthly) is never stale on age.
STALE_AFTER_DAYS = {
    "daily": 10,
    # Weekly series are dated by week-ending: ~5 days old when published and up to ~12 days
    # old just before the next release, so 14 days means a release was actually missed.
    "weekly": 14,
}
# Census advance reports are monthly: judged from the newest report's publication date,
# because the observation date is the reference month, ~4-10 weeks older than the report.
ADVANCE_DAYS = 40
ESTIMATED_RELEASE_LAG_DAYS = 30  # advance GDP lands about a month after the quarter ends
# Bridge inputs that are derived columns of build_bridge_quarterly: last_obs comes from the
# monthly column(s) they are built from (as transforms.bridge_release_audit lists them).
DERIVED_MONTHLY_COLUMNS = {"real_pce_qoq_saar": ("real_pce_monthly",)}


class NoBundleError(RuntimeError):
    """No fitted nowcast bundle exists; run ``ensure_bundle`` first."""


@dataclass
class RowOut:
    value: float
    features: dict[str, float]
    coefs: dict[str, float]
    inputs_used: list[str]
    last_obs: dict[str, str]
    kind_used: str = "main"  # 'ar_only' when a feature was missing and the R11 fallback was used


@dataclass
class NowcastOutput:
    date: date
    target_quarter: pd.Timestamp
    rows: dict[str, RowOut]
    headline: HeadlineResult
    ci: tuple[float, float] | None
    stale_sources: dict[str, str]
    bundle_meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- refresh


def _budget_kwargs(fn, remaining: float) -> dict:
    """``budget_s`` for a refresher that takes one: the time left, capped at its own default."""
    param = inspect.signature(fn).parameters.get("budget_s")
    if param is None:
        return {}
    own = param.default if isinstance(param.default, (int, float)) else None
    return {"budget_s": remaining if own is None else min(float(own), remaining)}


def refresh_sources(run_date: date, *, fetch: bool, store: SeriesStore | None = None,
                    budget_s: float = REFRESH_BUDGET_S, clock=time.monotonic) -> dict[str, str | None]:
    """Run every source refresher, each in its own try; the value is the error or None.
    A missing module or any exception is that source's error. All refreshes share one
    ``budget_s`` deadline: a source not started before it is ``SKIPPED``."""
    store = store or SeriesStore(DATA_DIR)
    deadline = Deadline(budget_s, clock)
    errors: dict[str, str | None] = {}
    for key, (module, func) in SOURCE_MODULES.items():
        if fetch and deadline.expired():
            errors[key] = SKIPPED
            continue
        try:
            mod = __import__(f"gdp.nowcast_hf.sources.{module}", fromlist=[func])
            fn = getattr(mod, func)
            kwargs = _budget_kwargs(fn, deadline.remaining()) if fetch else {}
            errors[key] = fn(store, run_date, fetch=fetch, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a source outage must never fail the run
            errors[key] = f"{type(exc).__name__}: {exc}"
    return errors


# --------------------------------------------------------------------------- target quarter


def target_quarter(run_date: date, first_release: pd.DataFrame, release_dates: pd.Series | None = None) -> pd.Timestamp:
    """Earliest quarter whose advance GDP has not been released before ``run_date``."""
    cutoff = pd.Timestamp(run_date).normalize()
    released = []
    if release_dates is not None and len(release_dates):
        s = pd.Series(pd.to_datetime(release_dates.values), index=pd.DatetimeIndex(release_dates.index))
        released += list(s[s < cutoff].index)
    fr = first_release
    if len(fr):
        label = pd.to_datetime(fr["label_release_date"])
        first = label.groupby(pd.to_datetime(fr["target_quarter"]).dt.to_period("Q").dt.start_time).min()
        released += list(first[first < cutoff].index)
    if not released:
        return cutoff.to_period("Q").start_time
    return pd.Timestamp(max(released)).to_period("Q").start_time + pd.offsets.QuarterBegin(startingMonth=1)


# --------------------------------------------------------------------------- staleness


def _last_valid(s: pd.Series, cutoff: pd.Timestamp) -> pd.Timestamp | None:
    s = s.dropna()
    s = s[pd.DatetimeIndex(s.index) < cutoff]
    return None if s.empty else pd.Timestamp(s.index.max())


def _stale_sources(inputs, run_date, errors, store_obs, store_pub, hf_obs) -> dict[str, str]:
    """``inputs``: spec per feature actually in a row model. Keys are source names, with
    forecast_hf split into ``claims`` (ICSA) and ``markets``. The message names every stale
    series and its age."""
    today = pd.Timestamp(run_date).normalize()
    used: dict[str, list] = {}
    for spec in inputs:
        if spec.source == "bridge":
            continue
        key = spec.source if spec.source != "forecast_hf" else ("claims" if spec.series == "ICSA" else "markets")
        used.setdefault(key, []).append(spec)

    stale: dict[str, str] = {}
    for key, specs in used.items():
        err = errors.get(key)
        if err:
            stale[key] = f"refresh failed: {err}"
            continue
        problems = []
        if key == "census_advance":
            for spec in specs:
                names = ADVANCE_PANEL_COLUMNS.get(spec.series, (spec.series,))
                pubs = [store_pub[n] for n in names if n in store_pub]
                if not pubs:
                    problems.append(f"{spec.display} no observations")
                elif (today - max(pubs)).days > ADVANCE_DAYS:
                    problems.append(f"{spec.display} newest report published {max(pubs).date()} "
                                    f"({(today - max(pubs)).days} days old)")
        else:
            for spec in specs:
                limit = STALE_AFTER_DAYS.get(spec.frequency)
                if limit is None and key != "dts":
                    continue  # no age rule for this frequency
                last = hf_obs.get(spec.name) if spec.source == "forecast_hf" else store_obs.get(spec.series)
                if last is None:
                    problems.append(f"{spec.display} no observations")
                elif key == "dts":
                    n = int(np.busday_count(last.date(), today.date()))
                    if n > DTS_BUSINESS_DAYS:
                        problems.append(f"{spec.display} last observation {last.date()} ({n} business days old)")
                elif (today - last).days > limit:
                    problems.append(f"{spec.display} last observation {last.date()} ({(today - last).days} days old)")
        if problems:
            stale[key] = "; ".join(problems)
    return stale


# --------------------------------------------------------------------------- compute


def days_to_release(run_date: date, quarter: pd.Timestamp, release_dates: pd.Series | None) -> int:
    """Days from ``run_date`` to the target quarter's advance release: the published date when it
    is known and not yet past, else the quarter's end plus ``ESTIMATED_RELEASE_LAG_DAYS``."""
    run = pd.Timestamp(run_date).normalize()
    if release_dates is not None and len(release_dates):
        s = pd.Series(pd.to_datetime(release_dates.values), index=pd.DatetimeIndex(release_dates.index))
        if pd.Timestamp(quarter) in s.index and s[pd.Timestamp(quarter)] >= run:
            return int((s[pd.Timestamp(quarter)] - run).days)
    est = pd.Timestamp(quarter).to_period("Q").end_time.normalize() + pd.Timedelta(days=ESTIMATED_RELEASE_LAG_DAYS)
    return int((est - run).days)


def _range(bundle: NowcastBundle, value: float, days: int) -> tuple[float, float] | None:
    table = bundle.range_table
    if not table or "half_width" not in table or not np.isfinite(value):
        return None
    return ci_for(table, days, value)


def compute_nowcast(run_date: date, *, fetch: bool = True, first_release: pd.DataFrame | None = None) -> NowcastOutput:
    """Today's nowcast. ``fetch=False`` skips every refresh and writes nothing."""
    bundle = load_bundle()
    if bundle is None:
        raise NoBundleError("no nowcast bundle: run ensure_bundle() before compute_nowcast()")
    errors = refresh_sources(run_date, fetch=True) if fetch else {}

    cfg = load_nowcast_config(NOWCAST_CONFIG_PATH)
    monthly, quarterly, store, hf = live_inputs(run_date)
    first_release = first_release_targets(run_date) if first_release is None else first_release
    try:
        release_dates = load_advance_release_dates()
    except (OSError, KeyError, ValueError):
        release_dates = None
    quarter = target_quarter(run_date, first_release, release_dates)

    panel = build_panel(cfg, monthly, quarterly, store, hf, run_date)
    panel = apply_first_release(panel, first_release, run_date)
    if quarter not in panel.index:  # the panel runs to the calendar quarter of run_date
        panel = panel.reindex(panel.index.union([quarter])).sort_index()

    specs = {s.name: s for _, s in enabled_inputs(cfg, bundle.gate)}
    cutoff = pd.Timestamp(run_date).normalize()
    store_df = store.copy()
    store_df["date"] = pd.to_datetime(store_df["date"])
    store_df["available_from"] = pd.to_datetime(store_df["available_from"])
    store_obs = store_df.groupby("series")["date"].max().to_dict() if len(store_df) else {}
    store_pub = store_df.groupby("series")["available_from"].max().to_dict() if len(store_df) else {}
    id_to_column = _hf_columns_by_id()
    hf_cut = hf[pd.DatetimeIndex(hf.index) < cutoff] if len(hf) else hf

    def last_obs_of(spec) -> str | None:
        if spec.source == "bridge":
            col = spec.series if spec.series in monthly else spec.name
            cols = [col] if col in monthly else [c for c in DERIVED_MONTHLY_COLUMNS.get(spec.name, ()) if c in monthly]
            ds = [d for c in cols if (d := _last_valid(monthly[c], cutoff)) is not None]
            d = max(ds) if ds else None
        elif spec.source == "forecast_hf":
            d = _last_valid(_hf_column(hf_cut, spec.series, id_to_column), cutoff)
        elif spec.source == "census_advance":
            ds = [store_obs[n] for n in ADVANCE_PANEL_COLUMNS.get(spec.series, ()) if n in store_obs]
            d = max(ds) if ds else None
        else:
            d = store_obs.get(spec.series)
        return None if d is None else pd.Timestamp(d).date().isoformat()

    rows: dict[str, RowOut] = {}
    values: dict[str, float] = {}
    for key in cfg.rows:
        fit = bundle.fits.get(key)
        if fit is None:  # fit failed or never ran: the row is n/a, never imputed
            rows[key] = RowOut(float("nan"), {}, {}, [], {}, "")
            values[key] = float("nan")
            continue
        value, used = predict_row(fit, panel, quarter)
        features = {k: v for k, v in used.items() if k not in (CARRIED_KEY, KIND_KEY)}
        inputs_used = [n for n in features if n in specs]
        last = {n: d for n in inputs_used if (d := last_obs_of(specs[n])) is not None}
        rows[key] = RowOut(value, features, coefs_used(fit, used), inputs_used, last, used[KIND_KEY])
        values[key] = value

    head = headline(values, cfg)
    try:
        planned = list({n: specs[n] for f in bundle.fits.values() for n in f.feature_cols if n in specs}.values())
        hf_obs = {s.name: _last_valid(_hf_column(hf_cut, s.series, id_to_column), cutoff)
                  for s in planned if s.source == "forecast_hf"}
        stale = _stale_sources(planned, run_date, errors, store_obs, store_pub, hf_obs)
    except Exception as exc:  # noqa: BLE001 - the staleness check must never fail the run
        stale = {"staleness_check": f"{type(exc).__name__}: {exc}"}

    meta = {
        "fitted_at": bundle.fitted_at,
        "train_end": pd.Timestamp(bundle.train_end).date().isoformat(),
        "config_sha256": bundle.config_sha256,
        "fit_errors": dict(bundle.data_signature.get("fit_errors", {})),
        "source_errors": {k: v for k, v in errors.items() if v},
        "has_range_table": bundle.range_table is not None,
    }
    return NowcastOutput(pd.Timestamp(run_date).date(), quarter, rows, head,
                         _range(bundle, head.value, days_to_release(run_date, quarter, release_dates)), stale, meta)
