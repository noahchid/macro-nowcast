"""Release-causal inflation probability validation on first-release targets (item #28).

Replaces the legacy target-clock screen (`probability_validation.py`) with
evidence that respects publication timing end to end:

  * predictors come from archived ALFRED release events (`released_panel`),
    so a forecast on day *d* sees only values published before *d*;
  * outcomes are first-release CPI YoY, not the revised series;
  * an error may train a calibrator only once its own first release has
    actually been published (the legacy screen used a target-date proxy);
  * forecasts carry the model/config identity returned by `fit_with_policy`.

Two panels are produced, and they are not interchangeable:

  * ``production_frozen`` mirrors what the system emits today (frozen December
    2022 coefficients, monthly refit on the 15th), covering the post-cutoff
    window only;
  * ``causal_expanding`` refits causally before every cadence date so that
    high-threshold (rare-event) periods are covered at all. It is a policy
    contrast, not production evidence.

Neither panel includes the intra-month daily-refresh nowcast (energy, airfares,
transport), because the daily high-frequency caches have no release vintages;
the validation therefore covers the monthly-cadence emission path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inflation.data.released_panel import (build_asof_macro,
                                           first_release_series,
                                           first_release_item_values,
                                           first_release_targets, panel_coverage)
from inflation.data.vintage_fetch import load_cached
from inflation.forecast.forecaster import Forecaster
from inflation.models.aggregator import Aggregator
from inflation.models.model_registry import build_item_configs, load_config
from inflation.models.training_policy import fit_with_policy, policy_spec, training_window
from inflation.nowcast.calibration_store import COVID_EXCLUDE, PROB_THRESHOLDS
from inflation.nowcast.probability import compute_threshold_probs
from shared.calibration import (ErrorStore, IsotonicLayer, conformal_interval,
                                MIN_ISOTONIC_N, fit_student_t, tail_floor,
                                threshold_probability)
from shared.paths import BACKTEST_DIR, ROOT
from shared.signal import _json_safe

CONFIDENCES = (0.90, 0.80)
COVERAGE_GATES = {0.90: (0.80, 0.98), 0.80: (0.68, 0.92)}
REFIT_DAY = 15          # production refit runs on the 15th of each month
MAX_HORIZON = 3         # production clamps the reported horizon to 1..3
MIN_PROB_N = 12         # shared functional-path probability floor
N_BOOT = 1000
MANHEIM_REASON = ("Manheim used-vehicle index ships as a master spreadsheet with no "
                  "retrieval vintages; used_vehicles falls back to its configured AR(1) fit")

PANELS = {
    "production_frozen": {
        "label": "Production policy (frozen 2022-12 coefficients), monthly refit cadence",
        "spec": None,          # None -> config meta['live_training']
        "start": "2023-01-01",
        "end": "2026-08-31",
        "production_matcher": True,
    },
    "causal_expanding": {
        "label": "Causal expanding refit before every cadence date (rare-event coverage)",
        "spec": {"policy": "expanding"},
        "start": "2019-01-01",
        "end": "2026-08-31",
        "production_matcher": False,
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Cadence and forecast replay
# ─────────────────────────────────────────────────────────────────────────────

def cadence_dates(start, end, day: int = REFIT_DAY) -> list[pd.Timestamp]:
    """Production refit cadence: the `day`-th of each month."""
    months = pd.date_range(pd.Timestamp(start).to_period("M").to_timestamp(),
                           pd.Timestamp(end).to_period("M").to_timestamp(), freq="MS")
    dates = [month + pd.Timedelta(days=day - 1) for month in months]
    return [d for d in dates if pd.Timestamp(start) <= d <= pd.Timestamp(end)]


def _bootstrap_draws(forecaster: Forecaster, fc: pd.DataFrame,
                     n_boot: int = N_BOOT) -> dict[pd.Timestamp, dict[str, np.ndarray]]:
    """Headline/core bootstrap draws, mirroring `forecast_with_intervals` exactly."""
    rng = np.random.default_rng(42)
    draws = {}
    for fd in fc.index:
        item_fcs = {key: fc.loc[fd, f"{key}_fc"] for key in forecaster.models
                    if f"{key}_fc" in fc.columns}
        samples = {key: model.bootstrap_samples(item_fcs.get(key, np.nan),
                                                n_boot=n_boot, rng=rng)
                   for key, model in forecaster.models.items()}
        draws[fd] = {
            "headline": forecaster.aggregator.aggregate_samples(samples, include_energy=True),
            "core": forecaster.aggregator.aggregate_samples(samples, include_energy=False),
        }
    return draws


def _last_released_month(targets: pd.DataFrame, series: str, asof) -> pd.Timestamp | None:
    table = targets[(targets.series == series) & targets.certified_first_release]
    known = table[table.available_at <= pd.Timestamp(asof)]
    if known.empty:
        return None
    return pd.Timestamp(known.target_month.max())


def run_panel(frames: dict[str, pd.DataFrame], panel: dict,
              config: dict | None = None, targets: pd.DataFrame | None = None,
              item_targets: dict[str, pd.DataFrame] | None = None,
              n_boot: int = N_BOOT, extra_draws=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Replay one panel at the production refit cadence.

    `extra_draws(models, aggregator, fc, macro, target, n_boot)` may return
    {name: {"headline": draws, "core": draws}}; each adds `{name}_*` interval and
    probability columns computed exactly like the bootstrap baseline's.
    """
    config = config if config is not None else load_config()
    targets = targets if targets is not None else first_release_targets(frames)
    item_targets = item_targets or {}
    spec = panel["spec"] or policy_spec(config, "live")
    item_configs = build_item_configs(config)
    groups = config.get("groups", {})

    rows, item_rows, skipped = [], [], []
    for cadence in cadence_dates(panel["start"], panel["end"]):
        macro = build_asof_macro(frames, cadence, config=config,
                                 missing_external_predictors={"manheim_yoy": MANHEIM_REASON})
        if macro.empty:
            skipped.append({"cadence": str(cadence.date()), "reason": "empty as-of panel"})
            continue
        models, receipt = fit_with_policy(config, macro, cadence, spec)
        aggregator = Aggregator(item_configs, groups)
        forecaster = Forecaster(models, aggregator)
        fc = forecaster.forecast(macro, horizon=MAX_HORIZON)
        if fc.empty:
            skipped.append({"cadence": str(cadence.date()), "reason": "no forecast path"})
            continue
        draws = _bootstrap_draws(forecaster, fc, n_boot=n_boot)

        target = pd.Timestamp(cadence).to_period("M").to_timestamp()
        if target not in fc.index:
            skipped.append({"cadence": str(cadence.date()), "reason": "target month not forecastable"})
            continue
        last_released = _last_released_month(targets, "headline", cadence)
        horizon = MAX_HORIZON
        if last_released is not None:
            months = ((target.year - last_released.year) * 12 + target.month - last_released.month)
            horizon = int(np.clip(months, 1, MAX_HORIZON))

        # Production-equivalent trailing observations for persistence baselines.
        item_persist = {}
        for key, model in models.items():
            history = macro.get(model.target_col, pd.Series(dtype=float)).dropna()
            item_persist[key] = float(history.iloc[-1]) if len(history) else np.nan
        headline_history = macro.get("cpi_yoy", pd.Series(dtype=float)).dropna()
        core_history = macro.get("core_cpi_yoy", pd.Series(dtype=float)).dropna()

        target_draws = draws.get(target, {"headline": np.array([np.nan]),
                                          "core": np.array([np.nan])})
        headline_draws = target_draws["headline"]
        point = float(fc.loc[target, "headline_fc"])
        row = {
            "panel": None,  # filled by caller
            "forecast_date": pd.Timestamp(cadence),
            "target_month": target,
            "horizon": horizon,
            "last_released_month": last_released,
            "policy_id": receipt["policy_id"],
            "model_version": receipt["model_version"],
            "n_items_fitted": sum(1 for m in models.values() if not m._using_fallback),
            "n_items_fallback": sum(1 for m in models.values() if m._using_fallback),
            "headline_fc": point,
            "core_fc": float(fc.loc[target, "core_fc"]),
            "headline_persistence": float(headline_history.iloc[-1]) if len(headline_history) else np.nan,
            "core_persistence": float(core_history.iloc[-1]) if len(core_history) else np.nan,
            "item_persistence_headline": aggregator.headline(item_persist),
            "item_persistence_core": aggregator.core(item_persist),
            "bootstrap_std": float(np.nanstd(headline_draws)),
        }
        for conf in CONFIDENCES:
            alpha = (1 - conf) / 2
            row[f"bootstrap_lower_{conf}"] = float(np.nanpercentile(headline_draws, alpha * 100))
            row[f"bootstrap_upper_{conf}"] = float(np.nanpercentile(headline_draws, (1 - alpha) * 100))
            row[f"core_bootstrap_lower_{conf}"] = float(np.nanpercentile(target_draws["core"], alpha * 100))
            row[f"core_bootstrap_upper_{conf}"] = float(np.nanpercentile(target_draws["core"], (1 - alpha) * 100))
        row.update(compute_threshold_probs(headline_draws, PROB_THRESHOLDS))
        if extra_draws is not None:
            for name, extra in extra_draws(models, aggregator, fc, macro, target, n_boot).items():
                for conf in CONFIDENCES:
                    alpha = (1 - conf) / 2
                    for series, prefix in (("headline", ""), ("core", "core_")):
                        values = extra[series]
                        row[f"{prefix}{name}_lower_{conf}"] = float(np.nanpercentile(values, alpha * 100))
                        row[f"{prefix}{name}_upper_{conf}"] = float(np.nanpercentile(values, (1 - alpha) * 100))
                row.update({f"{name}_{k}": v for k, v in
                            compute_threshold_probs(extra["headline"], PROB_THRESHOLDS).items()})
                row[f"{name}_diagnostics"] = json.dumps(extra.get("info", {}), sort_keys=True)
        rows.append(row)

        for key, model in models.items():
            item_table = item_targets.get(key)
            actual = np.nan
            available_at = pd.NaT
            if item_table is not None and not item_table.empty:
                hit = item_table[item_table.target_month == target]
                if len(hit) and bool(hit.iloc[0].certified_first_release):
                    actual = float(hit.iloc[0].first_release_yoy)
                    available_at = hit.iloc[0].available_at
            item_rows.append({
                "forecast_date": pd.Timestamp(cadence),
                "target_month": target,
                "horizon": horizon,
                "item": key,
                "weight": float(model.config.weight),
                "group": model.config.group,
                "using_fallback": bool(model._using_fallback),
                "forecast": float(fc.loc[target, f"{key}_fc"]),
                "persistence": item_persist[key],
                "actual_first_release": actual,
                "available_at": available_at,
                "model_version": getattr(model, "model_version", None),
            })
    meta = {"panel": panel, "spec": spec, "skipped": skipped,
            "training_bounds": {"requested": [str(training_window(spec, pd.Timestamp(panel["end"]))[0]),
                                              str(training_window(spec, pd.Timestamp(panel["end"]))[1])]}}
    return pd.DataFrame(rows), pd.DataFrame(item_rows), meta


# ─────────────────────────────────────────────────────────────────────────────
# Release-causal calibration
# ─────────────────────────────────────────────────────────────────────────────

def _error_frame(rows: pd.DataFrame, targets: pd.DataFrame, series: str) -> pd.DataFrame:
    """One row per forecast: realized first-release error and when it was usable."""
    table = targets[targets.series == series].set_index("target_month")
    out = []
    for row in rows.itertuples():
        if row.target_month not in table.index:
            continue
        info = table.loc[row.target_month]
        actual = float(info.first_release_yoy)
        forecast = float(getattr(row, f"{series}_fc"))
        if not (np.isfinite(actual) and np.isfinite(forecast)):
            continue
        out.append({
            "forecast_date": row.forecast_date,
            "target_month": row.target_month,
            "horizon": int(row.horizon),
            "forecast": forecast,
            "actual": actual,
            "available_at": pd.Timestamp(info.available_at),
            "certified": bool(info.certified_first_release),
        })
    return pd.DataFrame(out)


def _causal_store(errors: pd.DataFrame, asof) -> ErrorStore:
    visible = errors[errors.available_at <= pd.Timestamp(asof)]
    frame = visible.rename(columns={"target_month": "date"})[["date", "horizon", "error"]]
    return ErrorStore(frame, exclude_windows=COVID_EXCLUDE)


def expanding_release_probs(rows: pd.DataFrame, errors: pd.DataFrame,
                            thresholds=PROB_THRESHOLDS,
                            min_n: int = MIN_PROB_N) -> pd.DataFrame:
    """Raw (pre-isotonic) probabilities using only errors already published.

    For every row the visible error set is bounded by each error's own first
    release date, not by the target month — the leak the legacy screen carried.
    """
    out = rows.copy().reset_index(drop=True)
    out["n_errors"] = np.nan
    out["vol_scale"] = np.nan
    for c in thresholds:
        out[f"prob_{c}"] = np.nan
        out[f"outcome_{c}"] = (out["actual"] > c).astype(float)
    for i, row in out.iterrows():
        store = _causal_store(errors, row["forecast_date"])
        errs = store.select(int(row["horizon"]))
        if len(errs) < min_n or not np.isfinite(row["forecast"]):
            continue
        t_params = fit_student_t(errs)
        out.loc[i, "n_errors"] = len(errs)
        out.loc[i, "vol_scale"] = store.vol_scale()
        for c in thresholds:
            out.loc[i, f"prob_{c}"] = threshold_probability(
                row["forecast"], errs, c, t_params=t_params)
    return out


def causal_calibration(rows: pd.DataFrame, errors: pd.DataFrame,
                       thresholds=PROB_THRESHOLDS,
                       confidences=CONFIDENCES) -> pd.DataFrame:
    """Conformal intervals + isotonic probabilities fit only on released pairs."""
    keys = ["forecast_date", "target_month", "horizon"]
    source = (rows[keys + ["forecast"]]
              .merge(errors[keys + ["actual", "available_at"]], on=keys, how="inner")
              .sort_values("target_month").reset_index(drop=True))
    if source.empty:
        return source
    raw = expanding_release_probs(source, errors, thresholds=thresholds)
    records = []
    for _, row in raw.iterrows():
        store = _causal_store(errors, row["forecast_date"])
        errs = store.select(int(row["horizon"]))
        if len(errs) < MIN_PROB_N or not np.isfinite(row["forecast"]):
            continue
        scale = store.vol_scale()
        rec = {k: row[k] for k in ("forecast_date", "target_month", "horizon", "forecast",
                                   "actual", "available_at", "n_errors")}
        rec["vol_scale"] = scale
        for conf in confidences:
            lo, hi = conformal_interval(row["forecast"], errs, level=conf, scale=scale,
                                        method="rank")
            rec[f"lower_{conf}"] = lo
            rec[f"upper_{conf}"] = hi
            rec[f"width_{conf}"] = hi - lo
            rec[f"covered_{conf}"] = float(lo <= row["actual"] <= hi)
        visible = raw[(raw.available_at <= row["forecast_date"])
                      & (raw.target_month < row["target_month"])]
        pairs = {c: (visible[f"prob_{c}"].values, visible[f"outcome_{c}"].values)
                 for c in thresholds}
        iso = IsotonicLayer().fit(pairs)
        # IsotonicLayer needs MIN_ISOTONIC_N finite pairs; below that it is the
        # identity, so "isotonic" reduces to the raw t-blend and must be reported
        # as inactive rather than as a fitted recalibration.
        rec["n_isotonic_pairs"] = int(min(np.isfinite(pairs[c][0]).sum() for c in thresholds))
        for c in thresholds:
            p_raw = row[f"prob_{c}"]
            rec[f"iso_pairs_{c}"] = int(np.isfinite(pairs[c][0]).sum())
            rec[f"raw_t_blend_{c}"] = p_raw
            rec[f"isotonic_{c}"] = (tail_floor(iso.transform(c, p_raw), len(errs))
                                    if np.isfinite(p_raw) else np.nan)
            observed = visible[visible.horizon == row["horizon"]]
            rec[f"empirical_residual_{c}"] = (
                float((row["forecast"] + errs > c).mean()) if len(errs) else np.nan)
            rec[f"prior_frequency_{c}"] = (
                float((observed["actual"] > c).mean()) if len(observed) else np.nan)
            rec[f"outcome_{c}"] = row[f"outcome_{c}"]
        records.append(rec)
    detail = pd.DataFrame(records)
    if not detail.empty:
        detail["isotonic_active"] = detail.n_isotonic_pairs >= MIN_ISOTONIC_N
    return detail


def attach_bootstrap(rows: pd.DataFrame, detail: pd.DataFrame) -> pd.DataFrame:
    """Bring the in-sample bootstrap baseline (the pre-calibration system) in."""
    cols = ([f"prob_gt_{c:.2f}" for c in PROB_THRESHOLDS]
            + [f"bootstrap_lower_{c}" for c in CONFIDENCES]
            + [f"bootstrap_upper_{c}" for c in CONFIDENCES]
            + [f"core_bootstrap_lower_{c}" for c in CONFIDENCES]
            + [f"core_bootstrap_upper_{c}" for c in CONFIDENCES]
            + ["headline_fc", "headline_persistence", "item_persistence_headline",
               "core_fc", "core_persistence", "item_persistence_core",
               "policy_id", "model_version", "n_items_fitted", "n_items_fallback"])
    base = rows[["forecast_date", "target_month", "horizon"] + cols].copy()
    base = base.rename(columns={f"prob_gt_{c:.2f}": f"bootstrap_{c}" for c in PROB_THRESHOLDS})
    merged = detail.merge(base, on=["forecast_date", "target_month", "horizon"], how="left")
    for c in PROB_THRESHOLDS:
        merged[f"blend50_{c}"] = 0.5 * merged[f"isotonic_{c}"] + 0.5 * merged[f"bootstrap_{c}"]
    return merged


def summarize(detail: pd.DataFrame, thresholds=PROB_THRESHOLDS) -> pd.DataFrame:
    """Per-threshold Brier comparison on one finite common cohort."""
    policies = ["bootstrap", "isotonic", "raw_t_blend", "empirical_residual",
                "prior_frequency", "blend50"]
    rows = []
    for threshold in thresholds:
        columns = [f"{p}_{threshold}" for p in policies]
        finite = detail[np.isfinite(detail[columns + [f"outcome_{threshold}"]]).all(axis=1)]
        finite = finite[finite[columns].ge(0).all(axis=1) & finite[columns].le(1).all(axis=1)]
        outcome = finite[f"outcome_{threshold}"]
        events = int(outcome.sum())
        row = {"threshold": threshold, "n": len(finite),
               "events": events, "nonevents": int(len(finite) - events),
               "targets": int(finite.target_month.nunique()) if len(finite) else 0,
               "has_events": events > 0, "has_nonevents": events < len(finite)}
        for policy in policies:
            row[f"brier_{policy}"] = (float(((finite[f"{policy}_{threshold}"] - outcome) ** 2).mean())
                                      if len(finite) else np.nan)
            row[f"mean_{policy}"] = float(finite[f"{policy}_{threshold}"].mean()) if len(finite) else np.nan
        row["passes_isotonic_vs_bootstrap"] = bool(
            len(finite) and row["brier_isotonic"] <= row["brier_bootstrap"] + 1e-12)
        row["passes_blend_vs_bootstrap"] = bool(
            len(finite) and row["brier_blend50"] <= row["brier_bootstrap"] + 1e-12)
        # Fail closed where the evaluation window cannot speak to tail reliability.
        row["rare_event_evidence"] = bool(events > 0 and events < len(finite))
        row["isotonic_active_share"] = (float(finite.isotonic_active.mean())
                                       if len(finite) else np.nan)
        # A near-zero probability is only meaningful with an event-bearing window.
        row["near_zero_probability"] = bool(
            len(finite) and row["mean_isotonic"] is not None
            and np.isfinite(row["mean_isotonic"]) and row["mean_isotonic"] < 0.02)
        if row["near_zero_probability"] and not row["rare_event_evidence"]:
            row["fails_closed"] = True
        else:
            row["fails_closed"] = bool(not row["passes_isotonic_vs_bootstrap"]
                                       or not row["rare_event_evidence"])
        rows.append(row)
    return pd.DataFrame(rows)


def interval_summary(detail: pd.DataFrame, series: str = "headline",
                     confidences=CONFIDENCES) -> pd.DataFrame:
    rows = []
    for conf in confidences:
        lower, upper = COVERAGE_GATES[conf]
        for label, prefix in (("release_causal", ""), ("bootstrap", "bootstrap_")):
            if prefix:
                head = "bootstrap" if series == "headline" else "core_bootstrap"
                covered = ((detail[f"{head}_lower_{conf}"] <= detail["actual"])
                           & (detail["actual"] <= detail[f"{head}_upper_{conf}"]))
                width = detail[f"{head}_upper_{conf}"] - detail[f"{head}_lower_{conf}"]
            else:
                covered = detail[f"covered_{conf}"]
                width = detail[f"width_{conf}"]
            valid = covered.notna()
            rows.append({
                "series": series, "interval": label, "confidence": conf, "n": int(valid.sum()),
                "coverage": float(covered[valid].mean()) if valid.any() else np.nan,
                "mean_width": float(width[valid].mean()) if valid.any() else np.nan,
                "gate_lower": lower, "gate_upper": upper,
                "passes_coverage_gate": bool(valid.any() and lower <= covered[valid].mean() <= upper),
            })
    return pd.DataFrame(rows)


def item_summary(item_rows: pd.DataFrame) -> pd.DataFrame:
    frame = item_rows.dropna(subset=["actual_first_release", "forecast", "persistence"])
    if frame.empty:
        return pd.DataFrame()
    frame = frame.assign(model_err=(frame.forecast - frame.actual_first_release),
                         persist_err=(frame.persistence - frame.actual_first_release))
    grouped = frame.groupby(["item", "weight", "group", "using_fallback"], dropna=False)
    out = grouped.agg(n=("model_err", "size"),
                      model_mae=("model_err", lambda s: float(np.abs(s).mean())),
                      persistence_mae=("persist_err", lambda s: float(np.abs(s).mean())),
                      model_bias=("model_err", "mean"),
                      persistence_bias=("persist_err", "mean")).reset_index()
    out["model_beats_persistence"] = out.model_mae < out.persistence_mae
    return out.sort_values("weight", ascending=False).reset_index(drop=True)


def point_summary(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, column in (("model", "forecast"), ("headline_persistence", "headline_persistence"),
                          ("item_persistence", "item_persistence_headline")):
        values = detail[column].astype(float)
        valid = values.notna() & detail["actual"].notna()
        error = values[valid] - detail.loc[valid, "actual"]
        rows.append({"baseline": label, "n": int(valid.sum()),
                     "mae": float(error.abs().mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                     "bias": float(error.mean())})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────────────

def _hash_paths(paths) -> dict[str, str]:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run(output: Path = BACKTEST_DIR / "release_causal_probability" / "inflation",
        panels: list[str] | None = None, n_boot: int = N_BOOT) -> dict:
    output = Path(output)
    frames, receipts = load_cached()
    config = load_config()
    targets = first_release_targets(frames)
    selected = panels or list(PANELS)

    item_targets = {}
    derived = first_release_item_values(frames, config)
    release_clock = (targets[targets.series == "headline"]
                     .set_index("target_month")["available_at"])
    for key, cfg in build_item_configs(config).items():
        if cfg.fred_id and cfg.fred_id != "residual":
            item_targets[key] = first_release_series(frames.get(cfg.fred_id), key)
        elif cfg.target_col in derived.columns:
            # Requested residual items have no standalone release; the production
            # residual identity is applied to first-release levels instead.
            table = (derived[[cfg.target_col]]
                     .rename(columns={cfg.target_col: "first_release_yoy"})
                     .reset_index().rename(columns={"date": "target_month"}))
            table["available_at"] = table.target_month.map(release_clock)
            item_targets[key] = table.assign(certified_first_release=True,
                                             source="derived_identity")

    report = {"panels": {}, "limitations": [
        "Monthly-cadence emission path only: the intra-month daily-refresh nowcast "
        "(energy, airfares, transport services) has no vintage archive and is excluded.",
        "Manheim used-vehicle data has no retrieval vintages, so used_vehicles falls "
        "back to its configured AR(1) fit in every replayed date.",
        "ALFRED release stamps are date-only for most history; those values become "
        "available the following New York day. Exact timezone-aware BLS timestamps are "
        "used where the verified schedule covers the month.",
        "One row per current-month target at each cadence date; horizons are measured "
        "against the last first-release CPI available on that date.",
        "The calibration gate is evaluated on a single development panel. It is "
        "release-causal but not an untouched holdout, and no policy is promoted.",
    ], "thresholds": list(PROB_THRESHOLDS)}
    output.mkdir(parents=True, exist_ok=True)

    for name in selected:
        panel = PANELS[name]
        rows, item_rows, meta = run_panel(frames, panel, config=config, targets=targets,
                                          item_targets=item_targets, n_boot=n_boot)
        if rows.empty:
            report["panels"][name] = {"label": panel["label"], "rows": 0,
                                      "skipped": meta["skipped"]}
            continue
        rows = rows.assign(panel=name)
        if not item_rows.empty:
            item_rows.to_csv(output / f"items_{name}.csv", index=False)
        results = {}
        summaries, intervals, points, items = {}, {}, {}, {}
        keys = rows[["forecast_date", "target_month", "horizon"]]
        panel_items = item_rows.merge(keys, on=["forecast_date", "target_month", "horizon"]) \
            if not item_rows.empty else item_rows
        for series in ("headline", "core"):
            errors = _error_frame(rows, targets, series)
            errors["error"] = errors.actual - errors.forecast
            detail = causal_calibration(rows.rename(columns={f"{series}_fc": "forecast"}),
                                        errors)
            if detail.empty:
                continue
            detail = attach_bootstrap(rows, detail)
            detail.to_csv(output / f"predictions_{name}_{series}.csv", index=False)
            summaries[series] = summarize(detail)
            intervals[series] = interval_summary(detail, series=series)
            points[series] = point_summary(detail)
        items["all"] = item_summary(panel_items) if not panel_items.empty else pd.DataFrame()
        # Gate: coverage + Brier + rare-event evidence, all fail closed.
        gate = {}
        for series, interval_table in intervals.items():
            gate[f"{series}_coverage"] = bool(interval_table.passes_coverage_gate.all())
        table = summaries.get("headline")
        if table is not None:
            gate["headline_brier_isotonic"] = bool(table.passes_isotonic_vs_bootstrap.all())
            gate["headline_brier_blend"] = bool(table.passes_blend_vs_bootstrap.all())
            gate["headline_rare_event_evidence"] = bool(table.rare_event_evidence.all())
        gate["promoted"] = False  # nothing is promoted by this screen
        gate["passes_all_promotion_requirements"] = all(
            v for k, v in gate.items() if k != "promoted")
        results = {
            "rows": int(len(rows)),
            "target_months": int(rows.target_month.nunique()),
            "date_range": [str(rows.target_month.min().date()), str(rows.target_month.max().date())],
            "horizon_counts": {str(k): int(v) for k, v in rows.horizon.value_counts().items()},
            "model_compatibility": {
                "policy_id": rows.policy_id.iloc[0],
                "distinct_policy_ids": int(rows.policy_id.nunique()),
                "distinct_model_versions": int(rows.model_version.nunique()),
                "note": ("Errors are pooled across refits with the same policy/implementation "
                         "identity. Only the frozen policy re-trains on later vintages of the "
                         "same window, which is exactly what production does."),
            },
            "first_release_targets": {
                "certified": int(targets.certified_first_release.sum()),
                "total": int(len(targets)),
                "verified_schedule_timestamps": int((targets.timestamp_provenance == "verified_schedule").sum()),
                "missing_first_release": int(targets.first_release_yoy.isna().sum()),
            },
            "gate": gate,
            "summaries": {k: v.to_dict("records") for k, v in summaries.items()},
            "intervals": {k: v.to_dict("records") for k, v in intervals.items()},
            "points": {k: v.to_dict("records") for k, v in points.items()},
            "items": {k: v.to_dict("records") for k, v in items.items() if not v.empty},
            "skipped": meta["skipped"],
        }
        report["panels"][name] = {"label": panel["label"], "production_matcher": panel["production_matcher"],
                                  **results}
        (pd.DataFrame(results["points"]["headline"])
         .to_csv(output / f"points_{name}.csv", index=False))

    report["vintage_coverage"] = panel_coverage(receipts, frames, pd.Timestamp(PANELS[selected[-1]]["end"]))
    report["input_sha256"] = _hash_paths([
        Path(__file__), ROOT / "src/shared/calibration.py",
        ROOT / "src/inflation/data/released_panel.py",
        ROOT / "src/inflation/data/vintage_fetch.py",
        ROOT / "src/inflation/nowcast/calibration_store.py",
        ROOT / "src/inflation/models/training_policy.py",
    ])
    (output / "report.json").write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", default=None,
                        help="Comma-separated panel names (default: all)")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()
    result = run(panels=args.panels.split(",") if args.panels else None, n_boot=args.n_boot)
    for name, panel in result["panels"].items():
        print(f"\n== {name}: {panel.get('rows')} rows, {panel.get('target_months')} targets "
              f"{panel.get('date_range')}")
        for series, table in (panel.get("summaries") or {}).items():
            if series != "headline":
                continue
            for row in table:
                print(f"   >{row['threshold']:.2f}: n={row['n']} events={row['events']} "
                      f"bootstrap={row['brier_bootstrap']:.5f} isotonic={row['brier_isotonic']:.5f} "
                      f"blend50={row['brier_blend50']:.5f}")
        print("   gate:", panel.get("gate"))
