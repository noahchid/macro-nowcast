from __future__ import annotations

"""
nowcast_trajectory.py — Intra-Quarter Real-Time Nowcast Backtest (Workstream A3)
=================================================================================
For each target quarter Q, replay reference dates from Q-start to Q's advance
release, computing the nowcast at each using only data "published" by that date
(publication-lag approximation, A2 v0). Scores against the ADVANCE release.

Output: results/backtest/nowcast_trajectory.csv with one row per (quarter, ref_date)
and an MAE-by-horizon summary (the curve we compare to GDPNow in A4).

    PYTHONPATH=src python src/backtest/nowcast_trajectory.py --start 2019-01-01
"""

import argparse
import json
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd

from gdp.models.bridge_model import BridgeModel, ComponentConfig
from gdp.data.transforms import build_bridge_quarterly
from gdp.models.factor_model import FactorModel
from gdp.models.kalman_dfm import KalmanDFM
from gdp.models.ensemble import EnsembleCombiner
from gdp.models.aggregator import GDPAggregator
from gdp.nowcast.daily_engine import DailyNowcastEngine

from shared.paths import ROOT

# Publication-lag approximation (A2): a monthly indicator for month M is treated as
# available ~MONTHLY_LAG_DAYS after month-end; daily/weekly series after DAILY_LAG.
# A2b sensitivity (lag 30/21/14, with consistent threading) showed the near-release
# bucket is FLAT (~1.76) across lags — the gap to GDPNow is NOT a lag artifact but
# genuine model deficiency. 30d kept (shorter lags only add noisier early ref_dates).
MONTHLY_LAG_DAYS = 30
DAILY_LAG_DAYS = 2


def _quarter_label(ts: pd.Timestamp) -> str:
    return f"{ts.year}-Q{(ts.month - 1) // 3 + 1}"


def _mask_monthly(monthly: pd.DataFrame, ref_date: pd.Timestamp,
                  lag_days: int = MONTHLY_LAG_DAYS, source_config=None) -> pd.DataFrame:
    """Monthly lag approximation plus native quarterly release-block masking.

    Quarterly sources use quarter END plus their configured conservative lag;
    the 120-day FGEXPND default is a modeling assumption, not a BEA calendar.
    Actual vintage snapshots bypass this approximation entirely.
    """
    from gdp.data.fred_fetcher import prepare_gdp_inputs, quarterly_source_specs
    monthly = prepare_gdp_inputs(monthly, source_config, compute_monthly=False)
    published = monthly.index + MonthEnd(0) + pd.Timedelta(days=lag_days)
    masked = monthly[published <= ref_date].copy()
    for name, spec in quarterly_source_specs(source_config).items():
        lag = int(spec.get('release_lag_days', 120))
        if lag < 0:
            raise ValueError('Quarterly source release lag must be nonnegative')
        released = masked.index.to_period('Q').end_time.normalize()+pd.Timedelta(days=lag)
        columns = [c for c in masked if c == name or c.startswith(name+'_')]
        masked.loc[released > pd.Timestamp(ref_date), columns] = np.nan
    return masked


def _mask_daily(daily: pd.DataFrame, ref_date: pd.Timestamp,
                lag_days: int = DAILY_LAG_DAYS) -> pd.DataFrame:
    if daily is None or daily.empty:
        return daily
    return daily[daily.index + pd.Timedelta(days=lag_days) <= ref_date]


def _bridge_panel(monthly, quarterly, quarter, ref_date=None, release_dates=None):
    """Include prior component targets, never the unreleased target quarter."""
    targets = quarterly[[c for c in quarterly if c.endswith("_growth")]].copy()
    targets.loc[targets.index >= quarter, :] = np.nan
    if ref_date is not None and release_dates is not None:
        known = release_dates.reindex(targets.index) < ref_date
        targets.loc[~known, :] = np.nan
    return build_bridge_quarterly(monthly).join(targets, how="left")


def _released_mses(history, ref_date, window):
    """Use outcomes released strictly before reference day, avoiding intraday ambiguity."""
    return {name: float(np.mean(values[-window:]))
            for name in ("bridge", "factor", "kalman")
            if (values := [errors[name] for released, errors in history
                           if released < ref_date and name in errors])}


def snapshot_fit_key(*frames):
    """Content-aware fit identity, including revisions at unchanged dates."""
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(str(tuple(frame.columns)).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def run_trajectory(
    quarterly_merged: pd.DataFrame,
    monthly_indicators: pd.DataFrame,
    daily_hf: pd.DataFrame,
    component_configs: dict[str, ComponentConfig],
    groups: dict,
    advance: pd.Series,
    release_dates: pd.Series,
    oos_start: str = "2019-01-01",
    n_factors: int = 3,
    n_boot: int = 200,
    exclude_quarters: list[str] = None,
    kalman_config: dict = None,
    ref_step_days: int = 7,
    monthly_lag_days: int = MONTHLY_LAG_DAYS,
    daily_lag_days: int = DAILY_LAG_DAYS,
    ens_power: int = 1,
    ens_window: int = 12,
    use_hf: bool = True,
    daily_config: dict = None,
    snapshot_provider=None,
    reference_grid: pd.DataFrame | None = None,
    fit_snapshot_provider=None,
    source_config: dict | None = None,
) -> pd.DataFrame:
    if ref_step_days <= 0:
        raise ValueError("ref_step_days must be positive")
    if fit_snapshot_provider is not None and snapshot_provider is None:
        raise ValueError("Scheduled fitting requires dated vintage inference snapshots")
    if source_config is None:
        # Alternate component screens must use their own native source contracts.
        source_config = {'components': {key: {'model': {
            'predictors': getattr(cfg, 'predictors', []),
            'release_fallback_predictors': getattr(cfg, 'release_fallback_predictors', []),
        }} for key, cfg in component_configs.items()}}
    # Match the caller's eligible training start for every model, including DFM.
    if not quarterly_merged.empty:
        monthly_indicators = monthly_indicators.loc[quarterly_merged.index.min():]
    gdp_col = "gdp_growth"
    kalman_cfg = kalman_config or {}
    exclude_ts = [pd.Timestamp(q) for q in (exclude_quarters or [])]

    # Precompute the quarterly HF feature panel + component map once (full
    # history; per-quarter fitting slices it to <= train_end to avoid lookahead).
    hf_quarterly_full = None
    comp_feat_map = None
    if use_hf and daily_config is not None and daily_hf is not None and not daily_hf.empty:
        from gdp.nowcast.hf_adjust import build_hf_quarterly, component_feature_map
        hf_quarterly_full = build_hf_quarterly(daily_hf, daily_config)
        comp_feat_map = component_feature_map(daily_config)

    target_quarters = [q for q in quarterly_merged.index
                       if q >= pd.Timestamp(oos_start) and q in advance.index
                       and q in release_dates.index]

    rows = []
    released_errors = []
    t0 = time.time()
    fitted_key = None

    for qi, Q in enumerate(target_quarters):
        q_loc = quarterly_merged.index.get_loc(Q)
        if q_loc < 9:
            continue
        train_end = quarterly_merged.index[q_loc - 1]
        actual = float(advance.loc[Q])
        release = pd.Timestamp(release_dates.loc[Q])
        Qlabel = _quarter_label(Q)

        if fit_snapshot_provider is None:
            fitted_key = None
        # --- Replay reference dates within the quarter, up to the advance release ---
        ref = Q
        last_components = {}
        references = (pd.to_datetime(reference_grid.loc[reference_grid.quarter == Qlabel, 'ref_date']).sort_values()
                      if reference_grid is not None else pd.date_range(Q, release, freq=f'{ref_step_days}D'))
        for ref in references:
            source_audit = {}
            q_snapshot = quarterly_merged
            if snapshot_provider is not None:
                m_mask, q_snapshot, d_mask, source_audit = snapshot_provider(ref)
                m_mask = m_mask.loc[quarterly_merged.index.min():]
                q_snapshot = q_snapshot.loc[quarterly_merged.index.min():]
            else:
                m_mask = _mask_monthly(monthly_indicators, ref, lag_days=monthly_lag_days, source_config=source_config)
                d_mask = _mask_daily(daily_hf, ref, lag_days=daily_lag_days)
            m_mask = m_mask.loc[m_mask.index < Q + pd.offsets.QuarterBegin(startingMonth=1)]
            if len(m_mask) == 0 or (snapshot_provider is None and _quarter_label(m_mask.index[-1]) != Qlabel):
                ref = ref + pd.Timedelta(days=ref_step_days)
                continue  # Q not yet the latest-data quarter -> no Q nowcast yet
            # Unknown headline release dates stay unavailable. In vintage mode,
            # each component additionally retains its own source availability mask.
            available = release_dates.reindex(q_snapshot.index)
            eligible = (available < ref) & (q_snapshot.index < Q)
            if snapshot_provider is not None:
                eligible = eligible & q_snapshot[gdp_col].notna()
            training_panel = build_bridge_quarterly(m_mask).join(
                q_snapshot[[c for c in q_snapshot if c.endswith("_growth")]], how="left")
            training_panel.loc[~eligible.reindex(training_panel.index, fill_value=False),
                               [c for c in training_panel if c.endswith("_growth")]] = np.nan
            known = q_snapshot.index[eligible]
            if len(known) < 9:
                ref += pd.Timedelta(days=ref_step_days)
                continue
            train_end = known.max()
            fit_monthly = m_mask
            fit_receipt = {}
            fit_key = (tuple(known), m_mask.index.max())
            if snapshot_provider is not None:
                # Revisions can change training values without extending any date.
                fit_end = train_end + pd.offsets.QuarterEnd()
                fit_key = snapshot_fit_key(m_mask.loc[:fit_end], training_panel.loc[:train_end], d_mask.loc[:fit_end])
                from gdp.nowcast.hf_adjust import build_hf_quarterly, component_feature_map
                hf_quarterly_full = build_hf_quarterly(d_mask, daily_config or {}) if use_hf else None
                comp_feat_map = component_feature_map(daily_config or {})
            if fit_snapshot_provider is not None:
                fit_monthly, fit_targets, fit_daily, fit_receipt = fit_snapshot_provider(ref, Q)
                train_end = pd.Timestamp(fit_receipt['training_metadata']['train_end'])
                training_panel = build_bridge_quarterly(fit_monthly).join(fit_targets, how='left')
                fit_key = fit_receipt['fit_key']
                hf_quarterly_full = build_hf_quarterly(fit_daily, daily_config or {}) if use_hf else None
            if fit_key != fitted_key:
                # --- Fit models on data strictly before Q (expanding window) ---
                bridge_models = {}
                for key, cfg in component_configs.items():
                    m = BridgeModel(cfg, exclude_quarters=exclude_quarters)
                    if m.fit(training_panel, train_end=str(train_end)):
                        bridge_models[key] = m
                agg = GDPAggregator(component_configs, groups)

                quarterly_ind = fit_monthly.resample("QS").mean()
                fm = FactorModel(n_factors=n_factors, exclude_quarters=exclude_quarters)
                factor_ok = fm.fit(quarterly_ind.loc[:train_end], training_panel.loc[:train_end, gdp_col])

                import warnings as _w
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    kfm = KalmanDFM(
                        n_factors=kalman_cfg.get("n_factors", 2),
                        factor_orders=kalman_cfg.get("factor_orders", 2),
                        indicator_cols=kalman_cfg.get("indicators"),
                        exclude_quarters=exclude_quarters,
                    )
                    kalman_ok = kfm.fit(fit_monthly.loc[:train_end + pd.offsets.QuarterEnd()],
                                        training_panel.loc[:train_end, gdp_col])

                ec = EnsembleCombiner()

                # --- Fit HF adjuster on data strictly before Q (expanding window) ---
                hf_adjuster = None
                if hf_quarterly_full is not None and not hf_quarterly_full.empty:
                    from gdp.nowcast.hf_adjust import HFAdjuster
                    resids = {k: m.residuals_clean for k, m in bridge_models.items()}
                    hf_adjuster = HFAdjuster.from_config(daily_config).fit(
                        hf_quarterly_full, resids, comp_feat_map,
                        exclude_quarters=exclude_quarters, train_end=str(train_end))

                engine = DailyNowcastEngine(
                    bridge_models, fm, ec, agg, daily_config or {},
                    kalman_model=kfm if kalman_ok else None, hf_adjuster=hf_adjuster,
                )
                fitted_key = fit_key
            mses = _released_mses(released_errors, ref, ens_window)
            if mses:
                ec.set_weights_skill(mses, power=ens_power)
            merged_mask = _bridge_panel(m_mask, q_snapshot, Q, ref, release_dates)
            try:
                res = engine.compute_nowcast(merged_mask, m_mask, d_mask, ref, n_boot=n_boot, target_quarter=Q)
                fc = float(res.ensemble_headline)
                b_h, f_h, k_h = res.bridge_headline, res.factor_headline, res.kalman_headline
                ci_lo, ci_hi = res.ci_lower, res.ci_upper
            except Exception as exc:
                raise RuntimeError(f"GDP replay failed for {Qlabel} at {ref.date()}") from exc
            if ref < release:
                last_components = {"bridge": b_h, "factor": f_h, "kalman": k_h}
            rows.append({
                    "quarter": Qlabel,
                    "training_last_released_quarter": train_end,
                    "provenance": "input_vintage_replay" if snapshot_provider is not None else "publication_lag_replay",
                    "source_audit": json.dumps(source_audit),
                    "fit_receipt": json.dumps(fit_receipt),
                    "coefficient_cadence": "scheduled_target_gate" if fit_snapshot_provider is not None else "changed_training_inputs",
                    "production_target_match": bool(ref.to_period('Q') == Q.to_period('Q')),
                    "production_default_target": _quarter_label(ref),
                    "fit_status": json.dumps({"missing_bridges": [k for k in component_configs if k not in bridge_models],
                                              "factor_fitted": bool(factor_ok), "kalman_fitted": bool(kalman_ok),
                                              "bridge_ar_fallbacks": [k for k,m in bridge_models.items() if getattr(m, '_using_fallback', False)],
                                              "bridge_features": {k:getattr(m, 'feature_cols', []) for k,m in bridge_models.items()}}),
                    "forecast_degradations": json.dumps(getattr(res, "degradations", [])),
                    "input_alignment": json.dumps(getattr(res, "input_alignment", {})),
                    "ensemble_audit": json.dumps(getattr(res, "ensemble_audit", {})),
                    "kalman_fit_diagnostics": json.dumps(getattr(kfm, "fit_diagnostics", {})),
                    "release_fallbacks": json.dumps(getattr(res, "release_fallbacks", {}), sort_keys=True),
                    "ref_date": ref,
                    "days_to_release": int((release - ref).days),
                    "nowcast": fc,
                    "bridge": float(b_h) if b_h is not None else np.nan,
                    "factor": float(f_h) if f_h is not None else np.nan,
                    "kalman": float(k_h) if k_h is not None else np.nan,
                    "ci_lower": float(ci_lo) if ci_lo is not None else np.nan,
                    "ci_upper": float(ci_hi) if ci_hi is not None else np.nan,
                    "actual_advance": actual,
                    "error": fc - actual,
                    "component_forecasts": json.dumps({k: float(v) if np.isfinite(v) else None for k, v in res.component_forecasts.items()}),
                    "hf_diagnostics": json.dumps(getattr(res, "hf_diagnostics", {}), allow_nan=False),
                    "hf_adjustments": json.dumps({k: float(v) if np.isfinite(v) else None for k, v in getattr(res, "hf_adjustments", {}).items()}),
                    "bridge_components_available": sum(np.isfinite(v) for v in res.component_forecasts.values()),
                    "bridge_components_expected": len(component_configs),
                    "bridge_missing_components": json.dumps([k for k in component_configs if not np.isfinite(res.component_forecasts.get(k, np.nan))]),
                    "bridge_weight": ec.bridge_weight,
                    "factor_weight": ec.factor_weight,
                    "kalman_weight": getattr(ec, "kalman_weight", 0.0),
                })
            ref = ref + pd.Timedelta(days=ref_step_days)

        # Learn only from forecasts actually emitted on the masked replay grid.
        # The old proxy read full target-quarter and future data for the bridge.
        if Q not in exclude_ts:
            errors = {name: (actual - value) ** 2 for name, value in last_components.items()
                      if value is not None and np.isfinite(value) and np.isfinite(actual)}
            released_errors.append((release, errors))

        if (qi + 1) % 5 == 0 or qi == len(target_quarters) - 1:
            print(f"  [{qi+1}/{len(target_quarters)}] {Qlabel}  ({time.time()-t0:.0f}s)")

    return pd.DataFrame(rows)


def horizon_summary(traj: pd.DataFrame, exclude_quarters: list[str] = None) -> pd.DataFrame:
    """MAE bucketed by days-to-release (the curve compared to GDPNow)."""
    df = traj.copy()
    if exclude_quarters:
        exq = {_quarter_label(pd.Timestamp(q)) for q in exclude_quarters}
        df = df[~df["quarter"].isin(exq)]
    bins = [-1, 7, 21, 45, 75, 1000]
    labels = ["0-7d (≈release)", "8-21d", "22-45d", "46-75d", ">75d (early)"]
    df["bucket"] = pd.cut(df["days_to_release"], bins=bins, labels=labels)
    g = df.groupby("bucket", observed=True).agg(
        mae=("error", lambda e: e.abs().mean()),
        rmse=("error", lambda e: np.sqrt((e ** 2).mean())),
        n=("error", "size"),
    )
    return g


def main():
    parser = argparse.ArgumentParser(description="Intra-quarter nowcast trajectory backtest")
    parser.add_argument("--advance-path", type=Path, help="Explicit first-release target snapshot")
    parser.add_argument("--component-config", type=Path, help="Explicit component specification for controlled experiments")
    parser.add_argument("--daily-config", type=Path, help="Explicit HF policy for controlled experiments")
    parser.add_argument("--start", type=str, default="2019-01-01")
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument("--monthly-lag", type=int, default=MONTHLY_LAG_DAYS)
    parser.add_argument("--daily-lag", type=int, default=DAILY_LAG_DAYS)
    parser.add_argument("--out", type=str, default="gdp_nowcast_trajectory.csv")
    parser.add_argument("--no-hf", action="store_true",
                        help="Disable the high-frequency component adjuster (A/B baseline)")
    parser.add_argument("--ens-power", type=int, default=1,
                        help="Ensemble skill-concentration power (lower = more balanced)")
    args = parser.parse_args()

    dp = ROOT / "data" / "processed"
    macro = pd.read_csv(dp / "gdp_monthly.csv", index_col="date", parse_dates=True)
    quarterly = pd.read_csv(dp / "gdp_quarterly.csv", index_col="date", parse_dates=True)
    from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates
    advance = load_advance_gdp(args.advance_path)
    release_dates = load_advance_release_dates(args.advance_path)
    try:
        daily_hf = pd.read_parquet(dp / "gdp_daily_hf.parquet")
    except Exception:
        daily_hf = pd.DataFrame()

    import yaml
    component_path = (args.component_config or ROOT / "src/gdp/config/gdp_components.yaml").resolve()
    with open(component_path) as f:
        config = yaml.safe_load(f)
    daily_path = (args.daily_config or ROOT / "src/gdp/config/daily_sources.yaml").resolve()
    with open(daily_path) as f:
        daily_config = yaml.safe_load(f)
    component_configs = {k: ComponentConfig.from_yaml(k, c)
                         for k, c in config.get("components", {}).items()}
    groups = config.get("groups", {})
    exclude_quarters = config.get("meta", {}).get("exclude_quarters", [])
    kalman_config = config.get("meta", {}).get("kalman_dfm", {})

    quarterly_merged = build_bridge_quarterly(macro).join(quarterly, how="inner")
    train_start = pd.Period(config.get("meta", {}).get("train_start", "2005-Q1"), freq="Q").start_time
    quarterly_merged = quarterly_merged.loc[train_start:]

    print(f"Intra-Quarter Nowcast Trajectory — target=ADVANCE, start={args.start}")
    print(f"  publication lag: monthly {args.monthly_lag}d, daily {args.daily_lag}d; step {args.step_days}d")
    traj = run_trajectory(
        quarterly_merged, macro, daily_hf, component_configs, groups,
        advance, release_dates, oos_start=args.start, n_boot=args.n_boot,
        exclude_quarters=exclude_quarters, kalman_config=kalman_config,
        ref_step_days=args.step_days,
        monthly_lag_days=args.monthly_lag, daily_lag_days=args.daily_lag,
        use_hf=not args.no_hf, daily_config=daily_config, ens_power=args.ens_power,
        source_config=config,
    )
    # Conditional interval (confident baseline, widen on model disagreement)
    from gdp.nowcast.calibration import conditional_interval
    traj = conditional_interval(traj)

    out = ROOT / "results" / "backtest" / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    traj.to_csv(out, index=False)
    inputs = [dp / name for name in ("gdp_monthly.csv", "gdp_quarterly.csv", "gdp_quarterly_advance.csv", "gdp_daily_hf.parquet")]
    if args.advance_path:
        inputs = [p for p in inputs if p.name != "gdp_quarterly_advance.csv"] + [args.advance_path.resolve()]
    inputs += [component_path, daily_path]
    out.with_suffix(".manifest.json").write_text(json.dumps({
        "schema": "gdp-replay-release-cutoff-v2",
        "data_policy": "revised inputs with publication-lag approximation; advance outcomes",
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "sha256_inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs if p.exists()},
        "trajectory_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "sha256_code": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [Path(__file__), *sorted((ROOT/"src/gdp/models").glob("*.py")),
                                  ROOT/"src/gdp/nowcast/daily_engine.py", ROOT/"src/gdp/nowcast/hf_adjust.py"]},
        "rows": len(traj),
        "missing": {c: int(traj[c].isna().sum()) for c in ("bridge", "factor", "kalman", "nowcast")},
    }, indent=2))
    print(f"\nSaved {len(traj)} (quarter,ref_date) rows -> {out}")

    print("\n=== MAE by horizon (ex-COVID) — our nowcast vs ADVANCE ===")
    print(horizon_summary(traj, exclude_quarters=exclude_quarters).round(2).to_string())


if __name__ == "__main__":
    main()
