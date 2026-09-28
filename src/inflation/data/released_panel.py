"""Release-causal inflation panel and first-release CPI targets (item #28).

Two pieces are needed to replace the legacy target-clock screen with evidence
that respects *when* data became public:

  1. `build_asof_macro` — the monthly predictor frame the item models consume,
     reconstructed from ALFRED release events so that a forecast on day *d*
     only sees values actually published before *d* (revisions included).
  2. `first_release_targets` — CPI headline/core YoY exactly as first
     published, together with the publication timestamp that makes the target
     usable for scoring and for calibration training.

Availability rules follow the versioned-calibration contracts (item #24):
ALFRED stamps vintages with a release *date*, so a value published on day *r*
is treated as available only from the following New York day. When the verified
BLS schedule carries a timezone-aware publication time for the same reference
month, that exact timestamp is used instead and ordering is strict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from inflation.data.calendar import eastern, month_start
from inflation.data.vintage_fetch import OBSERVATION_START, series_map
from shared.vintage import asof_series

TARGET_COLUMNS = {"CPIAUCSL": "headline", "CPILFESL": "core"}

# A CPI release normally lands 2-6 weeks after the reference month ends. The
# archive-start vintage of an ALFRED series is complete history rather than a
# release event, so it is never treated as a first release.
MIN_RELEASE_DELAY_DAYS = 10
MAX_RELEASE_DELAY_DAYS = 130


def _calendar_state():
    try:
        from inflation.data.release_calendar import load_state
        return load_state()
    except Exception:  # a broken calendar must not invalidate the vintage panel
        return {"sources": {"cpi": {"events": {}}}}


def publication_time(target_month, release_day, state=None):
    """Publication timestamp (naive New York) for one reference month.

    Returns (timestamp, provenance) where provenance is `verified_schedule`
    when the timezone-aware calendar agrees with the archived release day and
    `alfred_next_day` for the conservative date-only fallback.
    """
    release_day = pd.Timestamp(release_day).normalize()
    key = month_start(target_month).strftime("%Y-%m")
    state = state if state is not None else _calendar_state()
    stamp = (state.get("sources", {}).get("cpi", {}).get("events", {}) or {}).get(key)
    if stamp:
        exact = eastern(stamp)
        if exact.strftime("%Y-%m-%d") == release_day.strftime("%Y-%m-%d"):
            return exact.tz_localize(None), "verified_schedule"
    return release_day + pd.Timedelta(days=1), "alfred_next_day"


def first_release_series(frame: pd.DataFrame, series: str, state=None) -> pd.DataFrame:
    """First-release (and latest-revised) YoY history for one index series.

    For each reference month, the earliest ALFRED release of the index level is
    the published value; YoY uses the same vintage's value for the reference
    month one year earlier, which is what the release actually printed. Months
    whose earliest archived vintage is the series archive start, or whose
    release sits outside the plausible publication window, are retained for
    training rows but marked `certified_first_release=False`.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    state = state if state is not None else _calendar_state()
    frame = frame.sort_values(["date", "realtime_start"])
    archive_start = frame.realtime_start.min()
    by_month = {month: group for month, group in frame.groupby("date")}
    out = []
    for month in sorted(by_month):
        group = by_month[month]
        first = group.iloc[0]
        release_day = pd.Timestamp(first.realtime_start)
        level = float(first.value)
        base_month = pd.Timestamp(month) - pd.DateOffset(months=12)
        base_rows = by_month.get(base_month)
        base = np.nan
        if base_rows is not None:
            eligible = base_rows[base_rows.realtime_start <= release_day]
            if len(eligible):
                base = float(eligible.iloc[-1].value)
        latest = float(by_month[month].iloc[-1].value)
        latest_base = np.nan
        if base_rows is not None and len(base_rows):
            latest_base = float(base_rows.iloc[-1].value)
        month_end = pd.Timestamp(month) + pd.offsets.MonthEnd(0)
        delay = int((release_day - month_end).days)
        certified = (MIN_RELEASE_DELAY_DAYS <= delay <= MAX_RELEASE_DELAY_DAYS
                     and release_day > archive_start)
        available_at, provenance = publication_time(month, release_day, state)
        out.append({
            "series": series,
            "target_month": pd.Timestamp(month),
            "release_date": release_day,
            "available_at": available_at,
            "timestamp_provenance": provenance,
            "first_release_level": level if np.isfinite(level) else np.nan,
            "latest_level": latest if np.isfinite(latest) else np.nan,
            "first_release_yoy": (level / base - 1.0) * 100.0 if np.isfinite(base) else np.nan,
            "latest_yoy": (latest / latest_base - 1.0) * 100.0 if np.isfinite(latest_base) else np.nan,
            "certified_first_release": bool(certified) and np.isfinite(base) and np.isfinite(level),
            "release_delay_days": delay,
        })
    return pd.DataFrame(out).sort_values("target_month").reset_index(drop=True)


def first_release_targets(frames: dict[str, pd.DataFrame],
                          state=None) -> pd.DataFrame:
    """First-release CPI headline/core YoY with publication timestamps."""
    state = state if state is not None else _calendar_state()
    tables = [first_release_series(frames.get(series_id), column, state)
              for series_id, column in TARGET_COLUMNS.items()]
    tables = [t for t in tables if not t.empty]
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True).sort_values(
        ["series", "target_month"]).reset_index(drop=True)


def build_asof_macro(frames: dict[str, pd.DataFrame], cutoff,
                     config: dict | None = None,
                     missing_external_predictors: dict[str, str] | None = None) -> pd.DataFrame:
    """Monthly macro frame containing only values published before `cutoff`.

    Levels come from the archived release events (monthly series: last released
    value per month; daily series: mean of released values, matching the
    production resampling). YoY/MoM transforms and residual items are then
    computed with the production code path.

    `missing_external_predictors` maps a panel column to the reason it cannot be
    reconstructed as a vintage (e.g. Manheim). The column is inserted as an
    explicit all-NaN predictor so models fall back instead of silently refitting
    a different specification.
    """
    from inflation.data.fred_fetcher import _load_config
    from inflation.data.transforms import compute_all_residuals, compute_yoy_mom

    config = config if config is not None else _load_config()
    spec = series_map(config)
    levels: dict[str, pd.Series] = {}
    for series_id, entry in spec.items():
        frame = frames.get(series_id)
        if frame is None or frame.empty:
            continue
        series = asof_series(frame, cutoff)
        if series.empty:
            continue
        series = series.resample("MS").mean() if entry["freq"] == "daily" else series.resample("MS").last()
        for column in entry["columns"]:
            levels[column] = series
    if not levels:
        return pd.DataFrame()
    macro = pd.DataFrame(levels).sort_index()
    macro.index.name = "date"
    for column in (missing_external_predictors or {}):
        macro[column] = np.nan
    macro = macro.dropna(how="all")
    macro = compute_yoy_mom(macro)
    return compute_all_residuals(macro, config)


def first_release_levels(frames: dict[str, pd.DataFrame], state=None) -> pd.DataFrame:
    """Wide first-release *level* frame (production column names, monthly index).

    Used for the derived residual items, whose realized values have no
    standalone series: the production residual identity is applied to
    first-release levels, so the reconstruction follows the same accounting as
    the model instead of inventing a synthetic series.
    """
    spec = series_map()
    levels: dict[str, pd.Series] = {}
    for series_id, entry in spec.items():
        frame = frames.get(series_id)
        if frame is None or frame.empty:
            continue
        table = first_release_series(frame, series_id, state)
        if table.empty:
            continue
        series = table.set_index("target_month")["first_release_level"].resample("MS").last()
        for column in entry["columns"]:
            levels[column] = series
    if not levels:
        return pd.DataFrame()
    macro = pd.DataFrame(levels).sort_index()
    macro.index.name = "date"
    return macro.dropna(how="all")


def first_release_item_values(frames: dict[str, pd.DataFrame], config: dict | None = None,
                              state=None) -> pd.DataFrame:
    """Realized first-release YoY for every item target column, residuals included."""
    from inflation.data.fred_fetcher import _load_config
    from inflation.data.transforms import compute_all_residuals, compute_yoy_mom
    from inflation.models.model_registry import build_item_configs

    config = config if config is not None else _load_config()
    macro = first_release_levels(frames, state)
    if macro.empty:
        return pd.DataFrame()
    macro = compute_all_residuals(compute_yoy_mom(macro), config)
    columns = [spec.target_col for spec in build_item_configs(config).values()]
    present = [c for c in columns if c in macro.columns]
    return macro[present].copy()


def panel_coverage(receipts: dict[str, dict], frames: dict[str, pd.DataFrame],
                   cutoff) -> dict:
    """Audit summary: which archived series a replay actually depends on."""
    spec = series_map()
    details = {}
    for series_id in sorted(spec):
        receipt = receipts.get(series_id, {"status": "missing"})
        frame = frames.get(series_id)
        entry = {"status": receipt.get("status"),
                 "columns": spec[series_id]["columns"],
                 "frequency": spec[series_id]["freq"],
                 "observation_start": receipt.get("observation_start") or OBSERVATION_START,
                 "realtime_start": receipt.get("realtime_start")}
        if frame is not None and not frame.empty:
            available = asof_series(frame, cutoff)
            entry["asof_observations"] = int(len(available))
            entry["asof_last_observation"] = (str(available.index[-1].date())
                                              if len(available) else None)
        else:
            entry["asof_observations"] = 0
        details[series_id] = entry
    return {"vintages": details,
            "verified": sorted(k for k, v in details.items() if v["status"] == "verified"),
            "missing_or_unverified": sorted(k for k, v in details.items() if v["status"] != "verified")}
