"""Release-causal quarterly feature panel for the nowcast rows.

``build_panel`` returns one row per calendar quarter (quarter-start index) through the
quarter containing ``asof``: a feature column per enabled input, named by the input's
``name``, plus the seven component targets (``TARGET_COLUMNS``).

Causality. Every value comes from data published before ``asof``. ``build_panel`` is
defensive about it, whatever the caller passes:

* store rows: only ``available_from < asof`` (strict, as ``SeriesStore.asof``), then the
  latest vintage per (series, date); a withdrawn (NaN) latest vintage means no value;
* forecast HF rows: only those dated before ``asof``;
* monthly rows: only reference months starting before ``asof`` (the caller's frame is
  already as-of; ``prepare_gdp_inputs`` form, as ``daily_update`` and
  ``GDPVintageInputs.snapshot`` produce it);
* targets: blank for any quarter that has not ended before ``asof``.

Features by input:

* ``bridge`` (monthly): the bridge predictor's own column of
  ``gdp.data.transforms.build_bridge_quarterly``, resolved with the bridge's rule
  (``BridgeModel._source_column``). That function averages the months available in a
  quarter, so an unreported month is filled by the mean of the reported ones: this is
  the v1 fill rule for unreported months. Values are lag 0 (the quarter itself).
  Stock-based ``distribution_inventory_acceleration`` instead treats the latest
  available month as the quarter-end stock for a partial quarter (a flat completion).
* ``census_advance`` (monthly): before ``build_bridge_quarterly`` runs, the monthly
  ``trade_balance``, ``wholesale_inventories`` and ``retail_inventories`` columns are
  replaced by ``advance_or_full_asof`` (advance report, else the full report as
  published; the full report comes from the ``full_*`` ``fred_inputs`` store series).
  The input's ``series`` names the derived column it reads (``ADVANCE_PANEL_COLUMNS``):
  ``trade_balance_change`` (change in the quarter-mean Census goods balance, $B) and
  ``distribution_inventory_acceleration`` (second difference of the combined
  quarter-end stock, $B).
* other monthly store inputs (capex surveys, ``level``): the mean of the quarter's
  available months.
* weekly and daily inputs (store or forecast HF), by ``transform`` (ruling R10):
  ``yoy`` -> ``qtd_yoy`` for volumes and prices (claims, EIA gasoline, DTS, dollar,
  oil; for a past quarter it is the full-quarter y/y on the same calendar span);
  ``diff`` -> the quarter-to-date mean minus the previous quarter's mean, a level change,
  for rates (mortgage, NFCI, credit spread, yield curve) and petroleum stocks (a stock's
  change is what maps to inventory investment). Any other weekly/daily transform raises.
  Forecast HF ``series`` are FRED ids, mapped to the HF frame's columns through
  ``daily_sources.yaml``.
* definition breaks (``YOY_BREAKS``): a series whose source changed its definition on a
  known date gets NaN for any y/y whose year-ago span has an observation before that date
  and whose current span has one on or after it (the spans would mix two definitions).

A source with no data (e.g. DTS while its API is down) gives an all-NaN column; it never
raises. An input the module cannot build (unknown source or transform) is a config error
and raises ``ValueError``.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from gdp.data.daily_fetcher import load_daily_config
from gdp.data.transforms import build_bridge_quarterly
from gdp.models.bridge_model import BridgeModel
from gdp.nowcast_hf.config import BRIDGE_ROWS, InputSpec, NowcastConfig, enabled_inputs
from gdp.nowcast_hf.sources.census_advance import OUTPUT_COLUMNS, advance_or_full_asof
from gdp.nowcast_hf.sources.fred_inputs import FULL_REPORT_COLUMNS, full_report_frame

TARGET_COLUMNS = {row: f"{row}_growth" for row in BRIDGE_ROWS}
# census_advance input `series` -> the advance store series it is derived from
ADVANCE_PANEL_COLUMNS = {
    "trade_balance_change": ("advance_goods_balance",),
    "distribution_inventory_acceleration": ("advance_wholesale_inventories", "advance_retail_inventories"),
}
STORE_SOURCES = frozenset({"dts", "eia", "fred_inputs", "tsa"})
_STORE_COLUMNS = ["series", "date", "value", "available_from", "first_seen"]
_DAY = pd.Timedelta(days=1)

# Definition breaks (Task 13b), keyed by store series. DTS changed its category taxonomy at
# the start of FY2024; the first new-taxonomy record date is 2023-10-02.
# * dts_defense: "Defense Vendor Payments (EFT)" (last 2023-09-29) became the broader
#   "Dept of Defense (DoD) - misc". The level stepped up: the 60-day mean after/before the
#   change is 1.081, against 0.995 and 0.942 at the same dates a year before and after; the y/y
#   of the four quarters whose year-ago span is on the old definition (2023-Q4..2024-Q3)
#   averages +17.9%, against -6.2% for the three quarters before and +5.2% for the three after.
# Checked, no break: dts_federal_salaries ("Federal Salaries (EFT)" throughout; 60-day ratio
# 0.925 vs 0.969 / 0.952, within its payday-count noise), dts_medicaid (no 2023 rename; its
# 2020-03-09 rename "Medicaid" -> "HHS - Grants to States for Medicaid" coincides with the 2020
# FMAP increase and shows no reversal), dts_military_pay (a new category from 2023-10-02, so
# no y/y spans two definitions).
DTS_DEFENSE_BREAK = pd.Timestamp("2023-10-02")
YOY_BREAKS: dict[str, pd.Timestamp] = {"dts_defense": DTS_DEFENSE_BREAK}


# --------------------------------------------------------------------------- weekly / daily


def _observations(series: pd.Series) -> pd.Series:
    """Finite values on a sorted date index, leap days dropped."""
    s = pd.Series(series, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s.sort_index()
    return s[~((s.index.month == 2) & (s.index.day == 29))]


def _span(s: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    lo, hi = s.index.searchsorted(start, "left"), s.index.searchsorted(end, "right")
    return s.iloc[lo:hi]


def _quarter_to_date(s: pd.Series, quarter: pd.Period, asof) -> tuple[pd.Series, pd.Timestamp]:
    start = quarter.start_time.normalize()
    end = min(quarter.end_time.normalize(), pd.Timestamp(asof).normalize() - _DAY)
    return _span(s, start, end), start


def qtd_yoy(daily_or_weekly: pd.Series, quarter: pd.Period, asof: date, *,
            break_date: pd.Timestamp | None = None) -> float:
    """Quarter-to-date y/y, %: the mean of observations dated from the quarter start
    through the last one before ``asof``, over the mean of the same calendar span one
    year earlier, minus 1, x100. Leap days are dropped from both spans. NaN with fewer
    than 2 current observations or none a year earlier, and NaN when ``break_date`` (a
    definition change) falls after the year-ago span's first observation and on or before
    the current span's last one."""
    return _yoy(_observations(daily_or_weekly), pd.Period(quarter, "Q"), asof, break_date)


def _yoy(s: pd.Series, quarter: pd.Period, asof, break_date: pd.Timestamp | None = None) -> float:
    cur, start = _quarter_to_date(s, quarter, asof)
    if len(cur) < 2:
        return float("nan")
    year = pd.DateOffset(years=1)
    prior = _span(s, start - year, cur.index[-1] - year)
    if break_date is not None and len(prior) and prior.index[0] < pd.Timestamp(break_date) <= cur.index[-1]:
        return float("nan")
    base = prior.mean() if len(prior) else float("nan")
    if not np.isfinite(base) or base == 0:
        return float("nan")
    return float((cur.mean() / base - 1.0) * 100.0)


def _qtd_mean_change(s: pd.Series, quarter: pd.Period, asof) -> float:
    """Quarter-to-date mean minus the previous quarter's mean. ``s`` is already cleaned
    by ``_observations``."""
    cur, _ = _quarter_to_date(s, quarter, asof)
    prev = quarter - 1
    before = _span(s, prev.start_time.normalize(), prev.end_time.normalize())
    if cur.empty or before.empty:
        return float("nan")
    return float(cur.mean() - before.mean())


def _high_frequency_feature(spec: InputSpec, series: pd.Series, quarters, asof) -> list[float]:
    if spec.transform not in ("yoy", "diff"):
        raise ValueError(f"{spec.name}: unsupported {spec.frequency} transform {spec.transform!r}")
    s = _observations(series)
    if s.empty:
        return [float("nan")] * len(quarters)
    if spec.transform == "yoy":
        brk = YOY_BREAKS.get(spec.series) if spec.source in STORE_SOURCES else None
        return [_yoy(s, q, asof, brk) for q in quarters]
    return [_qtd_mean_change(s, q, asof) for q in quarters]


# --------------------------------------------------------------------------- inputs


def _published_store(store_asof: pd.DataFrame | None, asof: pd.Timestamp) -> pd.DataFrame:
    """Latest vintage per (series, date) with available_from < asof; NaN values dropped."""
    empty = store_asof is None or len(store_asof) == 0
    df = pd.DataFrame(columns=_STORE_COLUMNS) if empty else store_asof.copy()
    df["available_from"] = pd.to_datetime(df["available_from"])
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["available_from"] < asof]
    order = ["available_from", "first_seen"] if "first_seen" in df else ["available_from"]
    df = df.sort_values(order, kind="stable").drop_duplicates(["series", "date"], keep="last")
    df["value"] = df["value"].astype(float)
    return df[np.isfinite(df["value"])]


def _store_series(store: pd.DataFrame, name: str) -> pd.Series:
    rows = store[store["series"] == name]
    return pd.Series(rows["value"].to_numpy(dtype=float), index=pd.DatetimeIndex(rows["date"])).sort_index()


class _PublishedStore:
    """The ``SeriesStore.asof`` interface over an already-published long frame."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def asof(self, cutoff, series: str | None = None) -> pd.DataFrame:
        df = self.frame[self.frame["available_from"] < pd.Timestamp(cutoff)]
        if series is not None:
            df = df[df["series"] == series]
        return df.assign(date=df["date"].dt.strftime("%Y-%m-%d"))


def _full_report(store: pd.DataFrame) -> pd.DataFrame:
    wide = {name: _store_series(store, name) for name in FULL_REPORT_COLUMNS}
    return full_report_frame(pd.DataFrame(wide))


def _overlaid_monthly(monthly: pd.DataFrame, store: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    advance = advance_or_full_asof(_PublishedStore(store), _full_report(store), asof.date())
    advance = advance[advance.index < asof]
    index = monthly.index.union(advance.index)
    out = monthly.reindex(index)
    for col in OUTPUT_COLUMNS.values():
        out[col] = advance[col].reindex(index) if col in advance else np.nan
    out.index.name = monthly.index.name
    return out


def _hf_column(hf: pd.DataFrame, series_id: str, id_to_column: dict[str, str]) -> pd.Series:
    col = series_id if series_id in hf else id_to_column.get(series_id)
    if col is None or col not in hf:
        return pd.Series(dtype=float)
    return hf[col]


def _hf_columns_by_id() -> dict[str, str]:
    daily = load_daily_config()
    return {spec["id"]: key for section in ("daily_fred", "weekly_fred")
            for key, spec in (daily.get(section) or {}).items() if "id" in spec}


def _unique_inputs(cfg: NowcastConfig) -> list[InputSpec]:
    seen: dict[str, InputSpec] = {}
    for _, spec in enabled_inputs(cfg):
        if spec.name in seen and seen[spec.name] != spec:
            raise ValueError(f"input {spec.name!r} is defined twice with different specs")
        if spec.name in TARGET_COLUMNS.values():
            raise ValueError(f"input {spec.name!r} collides with a target column")
        seen[spec.name] = spec
    return list(seen.values())


# --------------------------------------------------------------------------- panel


def build_panel(cfg: NowcastConfig, monthly_asof: pd.DataFrame, quarterly_asof: pd.DataFrame,
                store_asof: pd.DataFrame, hf_asof: pd.DataFrame, asof: date) -> pd.DataFrame:
    """Quarterly panel of every enabled input's feature plus the component targets, using
    only data published before ``asof`` (see the module docstring)."""
    cutoff = pd.Timestamp(asof).normalize()
    current = cutoff.to_period("Q")
    inputs = _unique_inputs(cfg)

    monthly = monthly_asof.copy()
    monthly.index = pd.DatetimeIndex(monthly.index)
    monthly = monthly[monthly.index < cutoff]
    store = _published_store(store_asof, cutoff)
    hf = hf_asof if hf_asof is not None else pd.DataFrame()
    if len(hf):
        hf = hf.copy()
        hf.index = pd.DatetimeIndex(hf.index)
        hf = hf[hf.index < cutoff]
    bridge = build_bridge_quarterly(_overlaid_monthly(monthly, store, cutoff))

    first = min([i for i in (bridge.index.min(), pd.DatetimeIndex(quarterly_asof.index).min())
                 if pd.notna(i)], default=current.start_time)
    index = pd.date_range(pd.Timestamp(first).to_period("Q").start_time, current.start_time, freq="QS")
    quarters = index.to_period("Q")
    bridge = bridge.reindex(index)
    id_to_column = _hf_columns_by_id() if any(i.source == "forecast_hf" for i in inputs) else {}

    columns: dict[str, object] = {}
    for spec in inputs:
        if spec.source == "bridge":
            col = BridgeModel._source_column(bridge, {"name": spec.name, "transform": spec.transform})
            columns[spec.name] = bridge[col] if col else np.nan
        elif spec.source == "census_advance":
            if spec.series not in ADVANCE_PANEL_COLUMNS:
                raise ValueError(f"{spec.name}: census_advance series must be one of {sorted(ADVANCE_PANEL_COLUMNS)}")
            columns[spec.name] = bridge[spec.series] if spec.series in bridge else np.nan
        elif spec.source in STORE_SOURCES or spec.source == "forecast_hf":
            series = (_hf_column(hf, spec.series, id_to_column) if spec.source == "forecast_hf"
                      else _store_series(store, spec.series))
            if spec.frequency == "monthly":
                if spec.transform != "level":
                    raise ValueError(f"{spec.name}: unsupported monthly transform {spec.transform!r}")
                means = _observations(series).resample("QS").mean()
                columns[spec.name] = means.reindex(index)
            else:
                columns[spec.name] = _high_frequency_feature(spec, series, quarters, cutoff)
        else:
            raise ValueError(f"{spec.name}: unknown source {spec.source!r}")

    panel = pd.DataFrame(columns, index=index)
    quarterly = quarterly_asof.copy()
    quarterly.index = pd.DatetimeIndex(quarterly.index).to_period("Q").to_timestamp()
    ended = (index + pd.offsets.QuarterEnd(0)) < cutoff
    for col in TARGET_COLUMNS.values():
        values = quarterly[col].reindex(index) if col in quarterly else pd.Series(np.nan, index=index)
        panel[col] = values.where(ended).astype(float)
    panel.index.name = "quarter"
    return panel.astype(float)


def feature_sources(cfg: NowcastConfig) -> dict[str, str]:
    """Feature column (input name) -> the input's ``group``, for attribution."""
    return {spec.name: spec.group for spec in _unique_inputs(cfg)}
