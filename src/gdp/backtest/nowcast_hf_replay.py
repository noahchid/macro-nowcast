"""Release-causal full-quarter replay of the nowcast, plus counterfactuals with input
groups disabled (inputs to the pre-registered gate and the nowcast range).

Grid. ``replay_grid``: the forecast's ``gdp_vintages`` grid extended with weekly month-1/2
dates (``extend_early_grid``), with ``days_to_release`` from the advance release dates and
the advance headline ``actual_advance``. A quarter missing from the advance file (the local
file can lag) takes both from the forecast grid itself (``ref_date + days_to_release``).

Inputs at each reference date ``ref`` (``ReplayInputs.at``), all published before ``ref``:

* monthly, quarterly and the daily/weekly HF frame (claims, NFCI, spreads, curve, dollar,
  oil) from the forecast's ``GDPVintageInputs.snapshot(ref, 'asof')`` (read-only). HF never
  comes from the raw ``gdp_daily_hf.parquet``: NFCI and ICSA are dated days before they
  are published, and only the snapshot is release-aware;
* the nowcast store (EIA, Census advance, DTS, TSA), loaded once and filtered in memory with
  the ``SeriesStore.asof`` rule: ``available_from < ref``, latest vintage per (series, date);
* the new FRED inputs (capex surveys, mortgage rate, R7 full-report fallbacks) from the
  ``VintageSource`` ALFRED cache, as store rows with ``available_from = realtime_start`` (the
  same ``realtime_start < ref`` rule as ``VintageSource.snapshot``; a withdrawn value is a
  NaN vintage and shows as no value). The store's own ``fred_inputs`` rows are not used.

Fits. Each quarter's rows are refitted once, at the quarter's first grid date, with
``fit.fit_bundle`` on that date's inputs and first-release targets released before it; the
fit is kept in memory (never ``ensure_bundle``, which writes the live bundle). Every date of
the quarter is then predicted with that fit on its own as-of panel (``apply_first_release``
at that date, so the AR term appears only once the previous quarter's first release is out).

``disable_groups`` sets every input of those groups ``enabled: false`` before the panel is
built, so they are absent from every fit and prediction (the same as ``enabled_inputs``
with the groups gated off).

Actuals (scoring labels, not inputs): ``actual_advance`` is the advance headline;
``<row>_actual`` is the component's first release from ``first_component_outcomes``.

Outputs under ``output``: ``predictions[__<groups>].csv`` and ``coefs[__<groups>].csv``
(quarter, row, feature, coef, kind, n_obs, train_end). Each quarter is cached under
``output/cache/<tag>/`` with a signature of ``REPLAY_VERSION``, the config, groups, dates and
input data, so an interrupted run resumes; a changed signature recomputes. A failing quarter or
date is recorded in ``status``/``error`` and the run continues; a quarter with an error is not
cached. ``days_to_release``, ``actual_advance`` and ``<row>_actual`` are attached after the
cache load. ``ar_only_rows`` lists the rows predicted with their R11 constant+AR fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from gdp.backtest.hf_training_panel import _quarter, extend_early_grid, first_component_outcomes
from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates
from gdp.data.vintage_inputs import GDPVintageInputs
from gdp.nowcast_hf.config import (
    BRIDGE_ROWS, DATA_DIR, NOWCAST_CONFIG_PATH, NowcastConfig, load_nowcast_config,
)
from gdp.nowcast_hf.features import build_panel
from gdp.nowcast_hf.fit import apply_first_release, fit_bundle, forecast_exclude_quarters
from gdp.nowcast_hf.headline import headline
from gdp.nowcast_hf.rows import KIND_KEY, predict_row
from gdp.nowcast_hf.sources.fred_inputs import NEW_FRED, VintageSource
from gdp.nowcast_hf.store import COLUMNS as STORE_COLUMNS
from gdp.nowcast_hf.store import SeriesStore, _atomic_write
from shared.paths import ROOT

GRID_PATH = ROOT / "results/backtest/gdp_vintages/predictions.csv"
OUTPUT = ROOT / "results/backtest/gdp_nowcast"
# Weekly/daily input groups the gate evaluates (Task 13), one counterfactual each.
GATEABLE_GROUPS = ("dts", "eia_gasoline", "claims", "mortgage", "eia_stocks", "markets")
# Bump on any change to replay or row-model code: resumed runs must not reuse stale quarters.
# 2: R11 ar_only fallback in predict_row.
# 3: definition-break NaN rule for y/y features (features.YOY_BREAKS; dts_defense, Task 13b).
REPLAY_VERSION = 3
FIT_SHA = "replay"  # fit_bundle's config/gate sha fields: replay fits are never persisted


# --------------------------------------------------------------------------- grid


def _label(q: pd.Timestamp) -> str:
    return f"{q.year}-Q{q.quarter}"


def replay_grid(predictions_path: Path = GRID_PATH, release_dates: pd.Series | None = None,
                advance: pd.Series | None = None) -> pd.DataFrame:
    """``quarter, ref_date, days_to_release, actual_advance``: the forecast grid plus weekly
    month-1/2 dates. ``release_dates``/``advance`` default to the advance GDP file."""
    raw = pd.read_csv(predictions_path)
    grid = extend_early_grid(raw)
    release_dates = load_advance_release_dates() if release_dates is None else release_dates
    advance = load_advance_gdp() if advance is None else advance
    release = pd.Series(pd.to_datetime(release_dates.values), index=pd.DatetimeIndex(release_dates.index))
    advance = pd.Series(advance.values, index=pd.DatetimeIndex(advance.index), dtype=float)

    raw = raw.assign(q=raw["quarter"].map(_quarter), ref=pd.to_datetime(raw["ref_date"]).dt.normalize())
    fallback_release = (raw["ref"] + pd.to_timedelta(raw["days_to_release"], unit="D")).groupby(raw["q"]).first()
    fallback_actual = raw.groupby("q")["actual_advance"].first()

    q = grid["quarter"].map(_quarter)
    rel = q.map(release).where(q.isin(release.index), q.map(fallback_release))
    act = q.map(advance).where(q.isin(advance.index), q.map(fallback_actual))
    grid["days_to_release"] = (pd.to_datetime(rel) - grid["ref_date"]).dt.days
    grid["actual_advance"] = act.astype(float)
    return grid


# --------------------------------------------------------------------------- inputs


def _store_asof(frame: pd.DataFrame, cutoff) -> pd.DataFrame:
    """``SeriesStore.asof`` on an in-memory frame: latest vintage per (series, date) among
    rows with ``available_from < cutoff`` (strict)."""
    df = frame[frame["available_from"] < pd.Timestamp(cutoff).normalize()]
    df = df.sort_values(["available_from", "first_seen"], kind="stable")
    return df.drop_duplicates(["series", "date"], keep="last").reset_index(drop=True)


def _vintage_rows(source: VintageSource) -> pd.DataFrame:
    """Every ALFRED vintage of ``NEW_FRED`` as store rows (NaN withdrawals kept)."""
    parts = []
    for name, sid in NEW_FRED.items():
        f = source.frames.get(sid)
        if f is None:
            raise RuntimeError(f"VintageSource has no release archive for {sid} ({name}): "
                               f"{source.errors.get(sid, 'not cached')}")
        parts.append(pd.DataFrame({"series": name, "date": f["date"], "value": f["value"].astype(float),
                                   "available_from": f["realtime_start"], "first_seen": f["realtime_start"]}))
    return pd.concat(parts, ignore_index=True)


class ReplayInputs:
    """Release-causal inputs per reference date (see the module docstring)."""

    def __init__(self, provider=None, store_frame: pd.DataFrame | None = None,
                 vintage: VintageSource | None = None):
        self.provider = provider or GDPVintageInputs()
        store = SeriesStore(DATA_DIR)._all() if store_frame is None else store_frame
        store = store[~store["series"].isin(list(NEW_FRED))]  # FRED inputs come from the vintages
        frame = pd.concat([store[STORE_COLUMNS], _vintage_rows(vintage or VintageSource())], ignore_index=True)
        frame["value"] = frame["value"].astype(float)
        for c in ("date", "available_from", "first_seen"):
            frame[c] = pd.to_datetime(frame[c]).dt.normalize()
        self.store = frame

    def at(self, ref) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """(monthly, quarterly, store, hf), each as published before ``ref``."""
        monthly, quarterly, daily, _ = self.provider.snapshot(pd.Timestamp(ref), "asof")
        return monthly, quarterly, _store_asof(self.store, ref), daily

    def fingerprint(self) -> str:
        """sha256 over the store/vintage rows and the provider's release archives."""
        h = hashlib.sha256(pd.util.hash_pandas_object(self.store, index=False).values.tobytes())
        for sid, f in sorted((getattr(self.provider, "frames", None) or {}).items()):
            h.update(sid.encode())
            h.update(pd.util.hash_pandas_object(f, index=False).values.tobytes())
        return h.hexdigest()


def first_release_table(provider, grid: pd.DataFrame) -> pd.DataFrame:
    """Every component's first release from train_start through the grid's last quarter."""
    start = pd.Period(provider.config.get("meta", {}).get("train_start", "2005-Q1"), "Q").start_time
    end = max(grid["quarter"].map(_quarter))
    return first_component_outcomes(provider, pd.date_range(start, end, freq="QS"), list(BRIDGE_ROWS))


# --------------------------------------------------------------------------- config


def without_groups(cfg: NowcastConfig, groups) -> NowcastConfig:
    """``cfg`` with every input of ``groups`` set ``enabled: false``."""
    groups = frozenset(groups)
    rows = {k: replace(r, inputs=[replace(i, enabled=False) if i.group in groups else i for i in r.inputs])
            for k, r in cfg.rows.items()}
    return replace(cfg, rows=rows)


def suffix(groups) -> str:
    """File suffix for a run: '' for the base run, ``__g1__g2`` (sorted) otherwise."""
    return "".join(f"__{g}" for g in sorted(groups))


# --------------------------------------------------------------------------- one quarter


def _coef_rows(label: str, bundle) -> list[dict]:
    out = []
    for key, fit in bundle.fits.items():
        for feature, coef in fit.coefs.items():
            out.append({"quarter": label, "row": key, "feature": feature, "coef": coef, "kind": fit.kind,
                        "n_obs": fit.n_obs, "train_end": bundle.train_end.date().isoformat()})
    return out


def replay_quarter(label: str, dates: pd.DataFrame, inputs: ReplayInputs, cfg: NowcastConfig,
                   first_release: pd.DataFrame, exclude_quarters) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions and refit coefficients for one target quarter (see module docstring)."""
    quarter = _quarter(label)
    dates = dates.sort_values("ref_date")
    refs = list(pd.to_datetime(dates["ref_date"]))
    records = []
    try:
        cached = {refs[0]: inputs.at(refs[0])}
        m, q, s, h = cached[refs[0]]
        bundle = fit_bundle(refs[0].date(), monthly=m, quarterly=q, store=s, hf=h, cfg=cfg, gate=None,
                            first_release=first_release, exclude_quarters=exclude_quarters,
                            config_sha=FIT_SHA, gate_sha=FIT_SHA)
    except Exception as exc:  # noqa: BLE001 - a failing quarter is recorded, the run continues
        err = f"refit: {type(exc).__name__}: {exc}"
        for rec in dates.to_dict("records"):
            records.append({**rec, "nowcast": np.nan, "status": "error", "error": err, "missing": "",
                            "ar_only_rows": "", "train_end": None})
        return pd.DataFrame(records), pd.DataFrame()

    fit_errors = bundle.data_signature.get("fit_errors", {})
    for rec in dates.to_dict("records"):
        ref = pd.Timestamp(rec["ref_date"])
        out = {**rec, "train_end": bundle.train_end.date().isoformat()}
        try:
            m, q, s, h = cached.pop(ref, None) or inputs.at(ref)
            panel = apply_first_release(build_panel(cfg, m, q, s, h, ref.date()), first_release, ref)
            if quarter not in panel.index:
                panel = panel.reindex(panel.index.union([quarter])).sort_index()
            values, fallback = {}, []
            for key in cfg.rows:
                fit = bundle.fits.get(key)
                if fit is None:
                    values[key] = float("nan")
                    continue
                values[key], used = predict_row(fit, panel, quarter)
                if used[KIND_KEY] == "ar_only" and fit.kind == "main" and np.isfinite(values[key]):
                    fallback.append(key)
            head = headline(values, cfg)
            out.update({"nowcast": head.value, "status": head.status, "missing": ";".join(head.missing),
                        "ar_only_rows": ";".join(fallback),
                        "error": "; ".join(f"{k}: {v}" for k, v in fit_errors.items())})
            out.update({f"{k}_value": v for k, v in values.items()})
        except Exception as exc:  # noqa: BLE001 - a failing date is recorded, the run continues
            out.update({"nowcast": np.nan, "status": "error", "missing": "", "ar_only_rows": "",
                        "error": f"{type(exc).__name__}: {exc}"})
        records.append(out)
    return pd.DataFrame(records), pd.DataFrame(_coef_rows(label, bundle))


# --------------------------------------------------------------------------- run


def _signature(cfg: NowcastConfig, groups, exclude, dates: pd.DataFrame, data_sha: str,
               first_release: pd.DataFrame) -> str:
    fr = pd.util.hash_pandas_object(first_release[["target_quarter", "component", "label_release_date",
                                                   "actual_first"]], index=False).values.tobytes()
    payload = json.dumps({"version": REPLAY_VERSION, "cfg": repr(cfg), "groups": sorted(groups),
                          "exclude": [str(x) for x in exclude],
                          "dates": [str(d) for d in pd.to_datetime(dates["ref_date"])],
                          "data": data_sha, "first_release": hashlib.sha256(fr).hexdigest()})
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_cache(path: Path, signature: str):
    try:
        with open(path, "rb") as f:
            payload = pickle.load(f)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError):
        return None
    if not isinstance(payload, dict) or payload.get("signature") != signature:
        return None
    return payload["predictions"], payload["coefs"]


def _order(pred: pd.DataFrame, rows) -> pd.DataFrame:
    lead = ["quarter", "ref_date", "days_to_release", "actual_advance", "nowcast", "status", "error",
            "missing", "ar_only_rows", "train_end"]
    cols = lead + [f"{k}_value" for k in rows] + [f"{k}_actual" for k in rows]
    rest = [c for c in pred.columns if c not in cols]
    return pred.reindex(columns=cols + rest)


def run_nowcast_replay(output: Path = OUTPUT, *, disable_groups: frozenset = frozenset(), max_quarters=None,
                       grid: pd.DataFrame | None = None, inputs: ReplayInputs | None = None,
                       first_release: pd.DataFrame | None = None, cfg: NowcastConfig | None = None,
                       exclude_quarters=None) -> pd.DataFrame:
    """Replay every grid quarter (the first ``max_quarters``) with ``disable_groups`` off;
    write ``predictions[__groups].csv`` and ``coefs[__groups].csv`` and return predictions.
    ``grid``/``inputs``/``first_release``/``cfg``/``exclude_quarters`` default to the real ones."""
    groups = frozenset(disable_groups)
    unknown = groups - set(GATEABLE_GROUPS)
    if unknown:
        raise ValueError(f"not gateable groups: {sorted(unknown)}")
    output = Path(output)
    cfg = without_groups(cfg or load_nowcast_config(NOWCAST_CONFIG_PATH), groups)
    grid = replay_grid() if grid is None else grid
    inputs = inputs or ReplayInputs()
    first_release = first_release_table(inputs.provider, grid) if first_release is None else first_release
    exclude = forecast_exclude_quarters() if exclude_quarters is None else list(exclude_quarters)
    data_sha = inputs.fingerprint()

    labels = sorted(grid["quarter"].unique(), key=_quarter)
    if max_quarters is not None:
        labels = labels[:max_quarters]
    tag = suffix(groups).lstrip("_") or "base"
    cache_dir = output / "cache" / tag

    preds, coefs = [], []
    for label in labels:
        dates = grid.loc[grid["quarter"] == label, ["quarter", "ref_date"]]
        sig = _signature(cfg, groups, exclude, dates, data_sha, first_release)
        path = cache_dir / f"{label}.pkl"
        hit = _load_cache(path, sig)
        if hit is None:
            hit = replay_quarter(label, dates, inputs, cfg, first_release, exclude)
            if not (hit[0]["status"] == "error").any():  # a failed quarter is retried next run
                _atomic_write(path, pickle.dumps({"signature": sig, "predictions": hit[0], "coefs": hit[1]},
                                                 protocol=pickle.HIGHEST_PROTOCOL))
        preds.append(hit[0])
        coefs.append(hit[1])

    # Scoring columns are attached after the cache, so they never go stale.
    pred = pd.concat(preds, ignore_index=True).drop(columns=["days_to_release", "actual_advance"], errors="ignore")
    pred = pred.merge(grid[["quarter", "ref_date", "days_to_release", "actual_advance"]],
                      on=["quarter", "ref_date"], how="left", validate="one_to_one")
    known = first_release.assign(target_quarter=pd.to_datetime(first_release["target_quarter"]))
    actual = known.pivot_table(index="target_quarter", columns="component", values="actual_first", aggfunc="first")
    q = pred["quarter"].map(_quarter)
    for key in cfg.rows:
        pred[f"{key}_actual"] = q.map(actual[key]).astype(float) if key in actual else np.nan
    pred = _order(pred, cfg.rows)
    coef = pd.concat(coefs, ignore_index=True) if any(len(c) for c in coefs) else pd.DataFrame(
        columns=["quarter", "row", "feature", "coef", "kind", "n_obs", "train_end"])

    output.mkdir(parents=True, exist_ok=True)
    sfx = suffix(groups)
    _atomic_write(output / f"predictions{sfx}.csv", pred.to_csv(index=False).encode())
    _atomic_write(output / f"coefs{sfx}.csv", coef.to_csv(index=False).encode())
    return pred


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--disable", nargs="*", default=[], choices=GATEABLE_GROUPS,
                        help="input groups to disable (one counterfactual run)")
    parser.add_argument("--max-quarters", type=int, default=None)
    args = parser.parse_args(argv)
    start = time.time()
    pred = run_nowcast_replay(args.output, disable_groups=frozenset(args.disable), max_quarters=args.max_quarters)
    print(json.dumps({"disable": sorted(args.disable), "rows": len(pred),
                      "status": pred["status"].value_counts().to_dict(),
                      "wall_seconds": round(time.time() - start, 1), "pid": os.getpid()}))


if __name__ == "__main__":
    main()
