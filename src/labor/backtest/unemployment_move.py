"""Release-causal evaluation of the unemployment move and ΔUNRATE challengers.

Research only: no production model, calibration store, signal or email is
changed. Every forecast uses ALFRED values released strictly before the
forecast date (``asof_series``), the production current-month claims-proxy
rule, and models refit at each cutoff on that snapshot. Outcomes are first
prints; the move label is the published change, i.e. first-print U-3 for month
M minus month M-1 in the *same* release vintage (BLS's reported change).

Grids
  release_horizons  28/14/7/1 days before each release (cadence/vintage grid).
  weekday_emissions every weekday of the target month before its release,
                    i.e. the dates on which the daily report emits a forecast
                    for the calendar-current month.
``production_comparable`` = weekday and forecast date in the target month.
Rows whose M-1 level is not yet released are kept with status
``anchor_unreleased`` and never scored: the move is relative to M-1.

Comparators on identical rows
  move_logit           ported multinomial move model
  delta_ridge          ported ΔUNRATE ridge; probabilities from its in-sample
                       change-residual bootstrap rounded to the 0.1 grid
  production           current bridge refit at the cutoff. Probabilities follow
                       the live policy: reconstructed pooled OOS calibrator
                       (t-blend, floor) on released production-comparable final
                       receipts when >= 30 exist, otherwise the raw bootstrap
  production_bootstrap the bridge's raw in-sample residual bootstrap
  climatology          expanding down/flat/up frequency, as-of U-3 history
  markov_lag1          expanding transition frequency given last month's move
  no_change            P(flat)=1 (Brier only; its log score is infinite)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labor.backtest.cadence_replay import inference_monthly, weekly_snapshot
from labor.backtest.release_vintage_replay import monthly_snapshot
from labor.data.fred_fetcher import _collect_fred_series, _load_config
from labor.data.release_outcomes import release_table
from labor.models.bridge_model import BridgeModel
from labor.models.model_registry import build_target_configs
from labor.models.unemployment_change_features import COVID_END, COVID_START
from labor.models.unemployment_delta_model import UnemploymentDeltaModel, delta_config
from labor.models.unemployment_move_model import (CLASSES, NAMES, UnemploymentMoveModel,
                                                  label_move, label_moves, move_config)
from labor.training import fit_available
from shared.calibration import MIN_PER_BUCKET, OOSCalibrator
from shared.paths import ROOT
from shared.signal import _json_safe
from shared.vintage import asof_series, read_cache

OUTPUT = ROOT / 'results/backtest/labor_unemployment_move'
EVIDENCE = ROOT / 'docs/labor-validation'
HALF_TICK = 0.05
LOG_FLOOR = 1e-3
PROB_METHODS = ['move_logit', 'delta_ridge', 'production', 'production_bootstrap',
                'climatology', 'markov_lag1', 'no_change']
POINT_METHODS = ['delta_ridge', 'move_logit', 'production', 'no_change']
COLS = {name: f'p_{name}' for name in NAMES.values()}


# --------------------------------------------------------------------------- outcomes / grid
def move_outcomes(unrate: pd.DataFrame, as_of: str, start: str) -> pd.DataFrame:
    """First print and the same-vintage prior month (the published change)."""
    table = release_table(unrate, 'unemployment', as_of, start=start)
    rows = []
    for r in table.itertuples():
        period, release = pd.Timestamp(r.target_period), pd.Timestamp(r.release_date)
        vintage = asof_series(unrate, release + pd.Timedelta(days=1))
        prior = vintage.get(period - pd.DateOffset(months=1), np.nan)
        change = r.actual_first - prior if np.isfinite(prior) else np.nan
        rows.append(dict(target_period=period, release_date=release, actual_first=r.actual_first,
                         prior_same_vintage=prior, actual_change=change, actual_move=label_move(change)))
    return pd.DataFrame(rows)


def build_tasks(outcomes: pd.DataFrame, grid: str, horizons=(28, 14, 7, 1)) -> pd.DataFrame:
    tasks = []
    for r in outcomes.itertuples():
        if grid == 'release_horizons':
            dates = [r.release_date - pd.Timedelta(days=h) for h in horizons]
        elif grid == 'weekday_emissions':
            month = pd.date_range(r.target_period, r.target_period + pd.offsets.MonthEnd(0), freq='B')
            dates = [d for d in month if d < r.release_date]
        else:
            raise ValueError(f'Unknown grid {grid}')
        for d in dates:
            tasks.append(dict(target_period=r.target_period, release_date=r.release_date,
                              forecast_date=d, days_to_release=(r.release_date - d).days))
    frame = pd.DataFrame(tasks)
    frame['production_comparable'] = ((frame.forecast_date.dt.dayofweek < 5) &
                                      (frame.forecast_date.dt.to_period('M') == frame.target_period.dt.to_period('M')))
    return frame.sort_values(['forecast_date', 'target_period']).reset_index(drop=True)


# --------------------------------------------------------------------------- baselines
def _history_labels(unrate_asof: pd.Series, through: pd.Timestamp) -> pd.Series:
    levels = unrate_asof.loc[:through].asfreq('MS')
    labels = label_moves(levels.diff())
    labels = labels[~((labels.index >= COVID_START) & (labels.index <= COVID_END))]
    return labels


def climatology(labels: pd.Series) -> dict:
    labels = labels.dropna()
    return {NAMES[c]: float((labels == c).mean()) for c in CLASSES} if len(labels) else {}


def markov_lag1(labels: pd.Series, last_move: float, alpha: float = 1.0) -> dict:
    """P(move_t | move_{t-1}) with additive smoothing; consecutive months only."""
    if not np.isfinite(last_move):
        return {}
    pairs = pd.concat([labels.shift(1).rename('prev'), labels.rename('cur')], axis=1).dropna()
    pairs = pairs[pairs.prev == last_move]
    counts = np.array([(pairs.cur == c).sum() for c in CLASSES], dtype=float) + alpha
    return {NAMES[c]: float(v) for c, v in zip(CLASSES, counts / counts.sum())}


def level_move_probs(samples=None, forecast=None, anchor=None, calibrator=None) -> dict:
    """Map a level distribution to rounded moves relative to the M-1 anchor."""
    if not np.isfinite(anchor):
        return {}
    lo, hi = anchor - HALF_TICK, anchor + HALF_TICK
    if calibrator is not None:
        up = calibrator.prob_above(forecast, hi)
        down = 1.0 - calibrator.prob_above(forecast, lo)
    else:
        samples = np.asarray(samples, dtype=float)
        if not len(samples) or not np.isfinite(samples).all():
            return {}
        up, down = float(np.mean(samples >= hi)), float(np.mean(samples < lo))
    if not (np.isfinite(up) and np.isfinite(down)):
        return {}
    flat = max(0.0, 1.0 - up - down)
    total = up + down + flat
    return {'down': down / total, 'flat': flat / total, 'up': up / total}


# --------------------------------------------------------------------------- replay
def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def replay(frames: dict, tasks: pd.DataFrame, n_boot: int = 2000, progress: bool = True) -> pd.DataFrame:
    base_cfg = build_target_configs()['unemployment']
    rows = []
    for i, (day, group) in enumerate(tasks.groupby('forecast_date', sort=True)):
        monthly = monthly_snapshot(frames, day)
        weekly = weekly_snapshot(frames, day)
        inference, proxy = inference_monthly(monthly, weekly, day)
        unrate = asof_series(frames['UNRATE'], day)
        bridge = BridgeModel(base_cfg)
        bridge_ok = _quiet(fit_available, bridge, monthly, as_of=day)
        move = UnemploymentMoveModel(move_config(base_cfg))
        move_ok = _quiet(fit_available, move, monthly, as_of=day)
        delta = UnemploymentDeltaModel(delta_config(base_cfg))
        delta_ok = _quiet(fit_available, delta, monthly, as_of=day)
        for task in group.itertuples():
            period = task.target_period
            anchor_month = period - pd.DateOffset(months=1)
            anchor = float(unrate.get(anchor_month, np.nan))
            row = dict(task._asdict())
            row.pop('Index')
            row.update(anchor=anchor, anchor_released=bool(np.isfinite(anchor)),
                       claims_proxy=json.dumps(proxy))
            labels = _history_labels(unrate, anchor_month)
            last_move = labels.get(anchor_month, np.nan)
            probs = {'climatology': climatology(labels), 'markov_lag1': markov_lag1(labels, last_move),
                     'no_change': {'down': 0.0, 'flat': 1.0, 'up': 0.0}}
            # Production bridge point and raw bootstrap.
            fc = bridge.forecast_one(inference, period) if bridge_ok else np.nan
            row['production_status'] = ('fit_failed' if not bridge_ok else 'fallback' if bridge._using_fallback
                                        else 'ok' if np.isfinite(fc) else 'missing_features')
            # Production emits AR-fallback forecasts too; keep them, flagged.
            fc = fc if row['production_status'] in ('ok', 'fallback') else np.nan
            row['production_forecast'] = fc
            samples = bridge.bootstrap_samples(fc, n_boot=n_boot, rng=np.random.default_rng(42)) if np.isfinite(fc) else []
            probs['production_bootstrap'] = level_move_probs(samples=samples, anchor=anchor)
            # Ported challengers.
            mp = move.move_probabilities(inference, period) if move_ok else {}
            row['move_status'] = ('fit_failed' if not move_ok else 'fallback' if move._using_fallback
                                  else 'ok' if np.isfinite(list(mp.values())).all() else 'missing_features')
            probs['move_logit'] = mp if row['move_status'] == 'ok' else {}
            row['move_logit_forecast'] = move.forecast_one(inference, period) if row['move_status'] == 'ok' else np.nan
            row['move_n_train'] = move.n_train
            dfc = delta.forecast_one(inference, period) if delta_ok else np.nan
            row['delta_status'] = ('fit_failed' if not delta_ok else 'fallback' if delta._using_fallback
                                   else 'ok' if np.isfinite(dfc) else 'missing_features')
            dfc = dfc if row['delta_status'] == 'ok' else np.nan
            row['delta_ridge_forecast'] = dfc
            row['delta_alpha'] = delta.model.alpha if delta.model is not None else np.nan
            dsamp = delta.bootstrap_samples(dfc, n_boot=n_boot, rng=np.random.default_rng(42)) if np.isfinite(dfc) else []
            probs['delta_ridge'] = level_move_probs(samples=dsamp, anchor=anchor)
            row['no_change_forecast'] = anchor
            row['move_feature_audit'] = json.dumps(_json_safe(move.last_feature_audit))
            for method, p in probs.items():
                for name in NAMES.values():
                    row[f'{method}_{name}'] = p.get(name, np.nan) if p else np.nan
            rows.append(row)
        if progress and i % 100 == 0:
            print(f'  replay {day.date()}: {len(rows)} rows', flush=True)
    return pd.DataFrame(rows)


def attach_outcomes(pred: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    keep = ['target_period', 'actual_first', 'prior_same_vintage', 'actual_change', 'actual_move']
    frame = pred.merge(outcomes[keep], on='target_period', how='left', validate='many_to_one')
    frame['anchor_matches_vintage'] = np.isclose(frame.anchor, frame.prior_same_vintage)
    return frame


def calibrated_production(pred: pd.DataFrame) -> pd.DataFrame:
    """Live policy: pooled OOS calibrator on released final production receipts.

    Error bank per row: one final production-comparable receipt per earlier
    target month whose first print was released strictly before the forecast
    date, ex-COVID, chosen before dropping failures (cadence_intervals rule).
    """
    frame = pred.copy()
    receipts = frame[frame.production_comparable].sort_values('forecast_date').groupby('target_period').tail(1)
    receipts = receipts[~((receipts.target_period >= COVID_START) & (receipts.target_period <= COVID_END))]
    receipts = receipts.assign(error=receipts.actual_first - receipts.production_forecast)
    receipts = receipts.sort_values(['release_date', 'target_period'])
    n_errors, source, values, cache = [], [], [], {}
    for row in frame.itertuples():
        bank = receipts[(receipts.release_date < row.forecast_date) & (receipts.target_period < row.target_period)]
        errors = bank.error.to_numpy(dtype=float)
        errors = errors[np.isfinite(errors)]
        n_errors.append(len(errors))
        probs, origin = {}, 'raw_bootstrap'
        if len(errors) >= MIN_PER_BUCKET and np.isfinite(row.production_forecast):
            key = tuple(np.round(errors, 12))
            calibrator = cache.setdefault(key, OOSCalibrator(errors))
            probs = level_move_probs(forecast=row.production_forecast, anchor=row.anchor, calibrator=calibrator)
            origin = 'reconstructed_pooled_oos'
        if not probs:
            probs = {n: getattr(row, f'production_bootstrap_{n}') for n in NAMES.values()}
            origin = 'raw_bootstrap'
        source.append(origin)
        values.append([probs.get(n, np.nan) for n in NAMES.values()])
    values = np.array(values, dtype=float).reshape(-1, len(NAMES))
    for j, name in enumerate(NAMES.values()):
        frame[f'production_{name}'] = values[:, j]
    frame['production_calibration_errors'] = n_errors
    frame['production_probability_source'] = source
    return frame


# --------------------------------------------------------------------------- scoring
def score(frame: pd.DataFrame) -> pd.DataFrame:
    """Long table of per-row Brier, log and ranked-probability scores."""
    out = []
    onehot = {c: (frame.actual_move == c).astype(float) for c in CLASSES}
    for method in PROB_METHODS:
        p = np.column_stack([frame[f'{method}_{NAMES[c]}'] for c in CLASSES]).astype(float)
        y = np.column_stack([onehot[c] for c in CLASSES])
        valid = np.isfinite(p).all(axis=1) & frame.actual_move.notna().to_numpy()
        brier = ((p - y) ** 2).sum(axis=1)
        observed = (p * y).sum(axis=1)
        log = -np.log(np.clip(observed, LOG_FLOOR, 1.0))
        rps = ((np.cumsum(p, axis=1) - np.cumsum(y, axis=1))[:, :2] ** 2).sum(axis=1)
        out.append(pd.DataFrame({'row': frame.index, 'method': method, 'valid': valid,
                                 'brier': np.where(valid, brier, np.nan),
                                 'log': np.where(valid, log, np.nan),
                                 'log_floored': np.where(valid, observed < LOG_FLOOR, False),
                                 'rps': np.where(valid, rps, np.nan)}))
    return pd.concat(out, ignore_index=True)


SUBSETS = {
    'all_2019_on': lambda f: f.target_period >= '2019-01-01',
    'ex_covid': lambda f: (f.target_period >= '2019-01-01') & ~f.target_period.between(COVID_START, COVID_END),
    'stress_2020_2021': lambda f: f.target_period.between('2020-01-01', '2021-12-01'),
    'pre_2023_ex_covid': lambda f: (f.target_period >= '2019-01-01') & (f.target_period < '2023-01-01')
                                   & ~f.target_period.between(COVID_START, COVID_END),
    'since_2023': lambda f: f.target_period >= '2023-01-01',
}


def _recent(frame: pd.DataFrame, months: int = 24) -> pd.Series:
    periods = sorted(frame.target_period.unique())[-months:]
    return frame.target_period.isin(periods)


def block_bootstrap(monthly: pd.Series, reps: int = 5000, block: int = 6, seed: int = 7) -> tuple:
    """Circular moving-block bootstrap of month-balanced mean differences."""
    values = monthly.to_numpy(dtype=float)
    n = len(values)
    if n < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n] % n
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float((means >= 0).mean())


def common_rows(frame: pd.DataFrame, scores: pd.DataFrame, methods) -> pd.Index:
    valid = scores[scores.method.isin(methods)].pivot(index='row', columns='method', values='valid')
    ok = valid[list(methods)].all(axis=1)
    return ok[ok].index.intersection(frame.index[frame.anchor_released & frame.actual_move.notna()])


def paired_table(frame, scores, cohort_mask, methods, challengers=('move_logit', 'delta_ridge')):
    rows = []
    for subset, rule in list(SUBSETS.items()) + [('recent_24_months', None)]:
        base = frame[cohort_mask]
        mask = _recent(base) if rule is None else rule(base)
        rows_idx = common_rows(base[mask], scores, methods)
        if not len(rows_idx):
            continue
        sel = scores[scores.row.isin(rows_idx)].merge(frame[['target_period']], left_on='row', right_index=True)
        for metric in ('brier', 'log', 'rps'):
            wide = sel.pivot(index='row', columns='method', values=metric).join(frame.target_period)
            monthly = wide.groupby('target_period').mean()
            for challenger in challengers:
                for other in methods:
                    if other == challenger or (metric == 'log' and 'no_change' in (other, challenger)):
                        continue
                    diff = monthly[challenger] - monthly[other]
                    lo, hi, share = block_bootstrap(diff)
                    rows.append(dict(subset=subset, metric=metric, challenger=challenger, baseline=other,
                                     n_rows=len(rows_idx), n_months=len(monthly),
                                     challenger_score=float(monthly[challenger].mean()),
                                     baseline_score=float(monthly[other].mean()),
                                     diff=float(diff.mean()), ci95_low=lo, ci95_high=hi,
                                     boot_share_not_better=share,
                                     skill_vs_baseline=float(1 - monthly[challenger].mean() / monthly[other].mean())
                                     if monthly[other].mean() > 0 else np.nan))
        for method in methods:
            ms = sel[sel.method == method]
            rows.append(dict(subset=subset, metric='log_floor_hits', challenger=method, baseline='',
                             n_rows=len(rows_idx), n_months=int(frame.loc[rows_idx].target_period.nunique()),
                             challenger_score=float(ms.log_floored.sum())))
    return pd.DataFrame(rows)


def reliability(frame, rows_idx, methods, bins=(0, .1, .2, .3, .4, .5, .6, .7, 1.0001)):
    out = []
    sub = frame.loc[rows_idx]
    for method in methods:
        for c in CLASSES:
            name = NAMES[c]
            p = sub[f'{method}_{name}'].astype(float)
            y = (sub.actual_move == c).astype(float)
            out.append(dict(method=method, outcome=name, bin='all', n=len(p), mean_prob=p.mean(), observed=y.mean()))
            cut = pd.cut(p, bins, right=False)
            for interval, g in y.groupby(cut, observed=True):
                out.append(dict(method=method, outcome=name, bin=str(interval), n=len(g),
                                mean_prob=float(p[g.index].mean()), observed=float(g.mean())))
    return pd.DataFrame(out)


def point_table(frame, cohort_mask):
    rows = []
    for subset, rule in list(SUBSETS.items()) + [('recent_24_months', None)]:
        base = frame[cohort_mask & frame.anchor_released & frame.actual_first.notna()]
        base = base[_recent(base)] if rule is None else base[rule(base)]
        cols = [f'{m}_forecast' for m in POINT_METHODS]
        base = base.dropna(subset=cols)
        if base.empty:
            continue
        err = {m: base[f'{m}_forecast'] - base.actual_first for m in POINT_METHODS}
        monthly_abs = pd.DataFrame({m: e.abs() for m, e in err.items()}).join(base.target_period).groupby('target_period').mean()
        monthly_sq = pd.DataFrame({m: e ** 2 for m, e in err.items()}).join(base.target_period).groupby('target_period').mean()
        for m in POINT_METHODS:
            row = dict(subset=subset, method=m, n_rows=len(base), n_months=len(monthly_abs),
                       mae=float(monthly_abs[m].mean()), rmse=float(np.sqrt(monthly_sq[m].mean())),
                       bias=float(err[m].mean()))
            for other in ('no_change', 'production'):
                if other != m:
                    lo, hi, _ = block_bootstrap(monthly_abs[m] - monthly_abs[other])
                    row[f'mae_diff_vs_{other}'] = float((monthly_abs[m] - monthly_abs[other]).mean())
                    row[f'mae_diff_vs_{other}_ci95'] = [lo, hi]
            rows.append(row)
    return pd.DataFrame(rows)


def revised_walkforward(monthly: pd.DataFrame, start='2019-01-01') -> pd.DataFrame:
    """Retired-repo style diagnostic, NOT release-causal: today's revised U-3
    and claims, full-month current claims, labels from revised levels. Used
    only to explain the gap to the retired +8.7% Brier-skill claim."""
    base_cfg = build_target_configs()['unemployment']
    rows = []
    for month in monthly.loc[start:].index:
        prev = month - pd.DateOffset(months=1)
        actual, anchor = monthly.unemployment.get(month, np.nan), monthly.unemployment.get(prev, np.nan)
        if not (np.isfinite(actual) and np.isfinite(anchor)):
            continue
        model = UnemploymentMoveModel(move_config(base_cfg))
        if not model.fit(monthly.loc[:prev], train_end=str(prev.date())):
            continue
        ctx = monthly.loc[:month].copy()
        ctx.loc[month, 'unemployment'] = np.nan
        probs = model.move_probabilities(ctx, month)
        clim = climatology(_history_labels(monthly.unemployment.dropna(), prev))
        row = dict(target_period=month, actual_move=label_move(actual - anchor))
        row.update({f'move_logit_{k}': v for k, v in probs.items()})
        row.update({f'climatology_{k}': v for k, v in clim.items()})
        rows.append(row)
    frame = pd.DataFrame(rows)
    for method in ('move_logit', 'climatology'):
        p = frame[[f'{method}_{NAMES[c]}' for c in CLASSES]].to_numpy(dtype=float)
        y = np.column_stack([(frame.actual_move == c).astype(float) for c in CLASSES])
        frame[f'{method}_brier'] = ((p - y) ** 2).sum(axis=1)
    return frame


# --------------------------------------------------------------------------- run
VINTAGE_DIR = ROOT / 'data/processed/fed_vintages'


def replay_series_ids():
    return sorted(set(_collect_fred_series(_load_config()).values()) | {'CCSA'})


def load_frames(folder=None):
    folder = Path(folder) if folder is not None else VINTAGE_DIR
    paths = {sid: folder / f'{sid}.parquet' for sid in replay_series_ids()}
    return {sid: read_cache(path, sid) for sid, path in paths.items()}, paths


def evaluate(frame: pd.DataFrame) -> dict:
    scores = score(frame)
    result = {}
    cohorts = {'production_comparable': frame.production_comparable,
               'all_grid_rows': pd.Series(True, index=frame.index)}
    for name, mask in cohorts.items():
        idx = common_rows(frame[mask & (frame.target_period >= '2019-01-01')], scores, PROB_METHODS)
        result[name] = {
            'paired': paired_table(frame, scores, mask, PROB_METHODS),
            'reliability': reliability(frame, idx, [m for m in PROB_METHODS if m != 'no_change']),
            'points': point_table(frame, mask),
        }
    return result


def run(grid='weekday_emissions', start='2016-01-01', score_start='2019-01-01', as_of='2026-09-12',
        output=OUTPUT, evidence=EVIDENCE):
    output = Path(output) / grid
    output.mkdir(parents=True, exist_ok=True)
    frames, paths = load_frames()
    outcomes = move_outcomes(frames['UNRATE'], as_of, start)
    tasks = build_tasks(outcomes, grid)
    pred = attach_outcomes(replay(frames, tasks), outcomes)
    pred = calibrated_production(pred)
    pred.to_csv(output / 'predictions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    scored = pred[pred.target_period >= score_start].copy()
    result = evaluate(scored)
    status = (pred[pred.target_period >= score_start]
              .groupby(['production_comparable', 'anchor_released', 'move_status', 'delta_status', 'production_status'])
              .size().reset_index(name='n'))
    manifest = {
        'grid': grid, 'replay_start': start, 'score_start': score_start, 'as_of': as_of,
        'input_sha256': {sid: hashlib.sha256(p.read_bytes()).hexdigest() for sid, p in paths.items()},
        'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            Path(__file__), ROOT / 'src/labor/models/unemployment_move_model.py',
            ROOT / 'src/labor/models/unemployment_delta_model.py',
            ROOT / 'src/labor/models/unemployment_change_features.py',
            ROOT / 'src/labor/models/bridge_model.py', ROOT / 'src/labor/config/targets.yaml']},
        'outcomes': {'target_months': int(outcomes.target_period.ge(score_start).sum()),
                     'missing_move_label': [str(p.date()) for p in outcomes[outcomes.actual_move.isna()].target_period
                                            if p >= pd.Timestamp(score_start)],
                     'class_counts': outcomes[outcomes.target_period >= score_start].actual_move
                     .map({-1: 'down', 0: 'flat', 1: 'up'}).value_counts().to_dict()},
        'status_counts': status.to_dict('records'),
        'anchor_vintage_mismatch_rows': int((scored.anchor_released & ~scored.anchor_matches_vintage).sum()),
        'production_probability_source': scored[scored.production_comparable].production_probability_source
        .value_counts().to_dict(),
        'policy': {'log_floor': LOG_FLOOR, 'bootstrap': 'circular moving-block over target months, block 6, 5000 reps; month-balanced means',
                   'cutoff': 'ALFRED realtime_start and observation date strictly before forecast date'},
    }
    for cohort, parts in result.items():
        for kind, table in parts.items():
            table.to_csv(output / f'{cohort}_{kind}.csv', index=False)
    (output / 'manifest.json').write_text(json.dumps(_json_safe(manifest), indent=2))
    if evidence is not None:
        evidence = Path(evidence)
        evidence.mkdir(parents=True, exist_ok=True)
        for cohort, parts in result.items():
            for kind, table in parts.items():
                table.to_csv(evidence / f'unemployment_move_{grid}_{cohort}_{kind}.csv', index=False, float_format='%.6g')
        (evidence / f'unemployment_move_{grid}_manifest.json').write_text(json.dumps(_json_safe(manifest), indent=2))
    return pred, result, manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--grid', choices=['weekday_emissions', 'release_horizons'], default='weekday_emissions')
    parser.add_argument('--start', default='2016-01-01')
    parser.add_argument('--score-start', default='2019-01-01')
    parser.add_argument('--as-of', default='2026-09-12')
    parser.add_argument('--no-evidence', action='store_true')
    args = parser.parse_args()
    run(args.grid, args.start, args.score_start, args.as_of, evidence=None if args.no_evidence else EVIDENCE)
