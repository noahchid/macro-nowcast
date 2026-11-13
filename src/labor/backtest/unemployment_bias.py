"""Pre-registered release-causal gate for the unemployment-bias candidates.

See docs/LABOR_UNEMPLOYMENT_BIAS.md for the candidates and gate (registered
before scoring). Grid: every weekday of target month M before M's first print.
Each candidate's 90/80% intervals and P(>4.0/4.5/5.0) use the live
``OOSCalibrator`` policy rebuilt on that candidate's OWN released ex-COVID
final receipts (>= 30). Research only: writes results/ and docs evidence.

    P production levels bridge     A differenced bridge (root-cause fix)
    B P - rolling 12-receipt bias  C L + w(P - L), causal w over 36 receipts
    D no change (latest released level L)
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
from labor.backtest.unemployment_move import (VINTAGE_DIR, block_bootstrap, build_tasks, load_frames,
                                              move_outcomes, replay_series_ids)
from labor.models.bridge_model import BridgeModel
from labor.models.differenced_bridge import DifferencedBridgeModel
from labor.models.model_registry import build_target_configs
from labor.nowcast.unemployment_adjustment import METHOD, STATE_PATH, WINDOW, MIN_RECEIPTS, shrinkage_weight
from labor.training import fit_available
from shared.calibration import MIN_PER_BUCKET, OOSCalibrator
from shared.paths import ROOT
from shared.signal import _json_safe
from shared.vintage import asof_series

OUTPUT = ROOT / 'results/backtest/labor_unemployment_bias'
# Monthly production refresh: isolated ALFRED re-fetch, so the Fed monitor's
# validated fed_vintages caches are never replaced by this job.
REFRESH_STAGE = ROOT / 'data/processed/unemployment_bias_vintages'
EVIDENCE = ROOT / 'docs/labor-validation'
METHODS = ['P', 'A', 'B', 'C', 'D']
LABELS = {'P': 'production levels bridge', 'A': 'differenced bridge', 'B': 'rolling bias correction',
          'C': 'causal shrinkage to no change', 'D': 'no change'}
THRESHOLDS = (4.0, 4.5, 5.0)
LOG_FLOOR = 1e-3
COVID = (pd.Timestamp('2020-03-01'), pd.Timestamp('2020-06-01'))


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def replay(frames, tasks, progress=True) -> pd.DataFrame:
    cfg = build_target_configs()['unemployment']
    rows = []
    for i, (day, group) in enumerate(tasks.groupby('forecast_date', sort=True)):
        monthly = monthly_snapshot(frames, day)
        inference, _ = inference_monthly(monthly, weekly_snapshot(frames, day), day)
        released = asof_series(frames['UNRATE'], day).dropna()
        models = {'P': BridgeModel(cfg), 'A': DifferencedBridgeModel(cfg)}
        fitted = {k: _quiet(fit_available, m, monthly, as_of=day) for k, m in models.items()}
        for task in group.itertuples():
            row = dict(task._asdict())
            row.pop('Index')
            row['L'] = float(released.iloc[-1]) if len(released) else np.nan
            row['L_period'] = released.index[-1] if len(released) else pd.NaT
            for key, model in models.items():
                fc = model.forecast_one(inference, task.target_period) if fitted[key] else np.nan
                row[f'{key}_forecast'] = float(fc) if np.isfinite(fc) else np.nan
                row[f'{key}_fallback'] = bool(getattr(model, '_using_fallback', False))
            rows.append(row)
        if progress and i % 200 == 0:
            print(f'  bias replay {day.date()}: {len(rows)} rows', flush=True)
    return pd.DataFrame(rows)


def final_receipts(frame, col):
    """One final receipt per target month (chosen before dropping failures), ex-COVID."""
    last = frame[frame.production_comparable].sort_values('forecast_date').groupby('target_period').tail(1)
    last = last[~last.target_period.between(*COVID)].sort_values(['release_date', 'target_period'])
    return last.assign(error=last.actual_first - last[col])


def _bank(receipts, row):
    return receipts[(receipts.release_date < row.forecast_date) & (receipts.target_period < row.target_period)]


def derive_corrections(frame, bias_window=12, bias_min=6, shrink_window=36, shrink_min=12):
    out = frame.copy()
    receipts = final_receipts(out, 'P_forecast')
    receipts = receipts[np.isfinite(receipts.error)]
    b, c, w_used, bias_used = [], [], [], []
    for row in out.itertuples():
        bank = _bank(receipts, row)
        recent = bank.tail(bias_window)
        bias = float(-(recent.error).mean()) if len(recent) >= bias_min else 0.0  # forecast - actual
        b.append(row.P_forecast - bias)
        bias_used.append(bias)
        # Same function the production adjustment uses.
        w = shrinkage_weight(bank.P_forecast, bank.L, bank.actual_first, window=shrink_window, min_n=shrink_min)
        c.append(row.L + w * (row.P_forecast - row.L))
        w_used.append(w)
    out['B_forecast'], out['B_bias'] = b, bias_used
    out['C_forecast'], out['C_weight'] = c, w_used
    out['D_forecast'] = out.L
    return out


def calibrate(frame, method):
    """Live OOSCalibrator policy on the method's own released final receipts."""
    col = f'{method}_forecast'
    receipts = final_receipts(frame, col)
    receipts = receipts[np.isfinite(receipts.error)]
    cache, rows = {}, []
    for row in frame.itertuples():
        bank = _bank(receipts, row)
        fc = getattr(row, col)
        rec = {'n_errors': len(bank)}
        if len(bank) >= MIN_PER_BUCKET and np.isfinite(fc):
            key = tuple(bank.target_period)
            cal = cache.get(key)
            if cal is None:
                cal = cache[key] = OOSCalibrator(bank.error.to_numpy(dtype=float))
            for level in (90, 80):
                rec[f'lo{level}'], rec[f'hi{level}'] = cal.interval(fc, level=level / 100)
            for t in THRESHOLDS:
                rec[f'p_gt_{t}'] = cal.prob_above(fc, t)
        rows.append(rec)
    result = pd.DataFrame(rows, index=frame.index)
    return result.add_prefix(f'{method}_')


def score_rows(frame):
    """Per-row metrics for each method (NaN where unavailable)."""
    out = {}
    y = frame.actual_first
    for m in METHODS:
        fc = frame[f'{m}_forecast']
        err = fc - y
        out[(m, 'abs')] = err.abs()
        out[(m, 'sq')] = err ** 2
        out[(m, 'err')] = err
        for level in (90, 80):
            lo, hi = frame[f'{m}_lo{level}'], frame[f'{m}_hi{level}']
            alpha = 1 - level / 100
            out[(m, f'cov{level}')] = ((lo <= y) & (y <= hi)).astype(float).where(lo.notna())
            out[(m, f'width{level}')] = hi - lo
            out[(m, f'is{level}')] = (hi - lo) + 2 / alpha * (lo - y).clip(lower=0) + 2 / alpha * (y - hi).clip(lower=0)
        briers, logs = [], []
        for t in THRESHOLDS:
            p = frame[f'{m}_p_gt_{t}']
            o = (y > t).astype(float)
            out[(m, f'brier_{t}')] = (p - o) ** 2
            observed = pd.Series(np.where(o == 1, p, 1 - p), index=frame.index)
            out[(m, f'log_{t}')] = (-np.log(observed.clip(LOG_FLOOR, 1.0))).where(p.notna())
            briers.append(out[(m, f'brier_{t}')])
            logs.append(out[(m, f'log_{t}')])
        out[(m, 'brier')] = sum(briers) / len(briers)
        out[(m, 'log')] = sum(logs) / len(logs)
    return pd.DataFrame(out, index=frame.index)


SUBSETS = {
    'all_2019_on': lambda f: f.target_period >= '2019-01-01',
    'ex_covid_2019_on': lambda f: (f.target_period >= '2019-01-01') & ~f.target_period.between(*COVID),
    'stress_2020_2021': lambda f: f.target_period.between('2020-01-01', '2021-12-01'),
    'since_2023': lambda f: f.target_period >= '2023-01-01',
}


def _subset_masks(frame):
    masks = {k: rule(frame) for k, rule in SUBSETS.items()}
    periods = sorted(frame[frame.target_period >= '2019-01-01'].target_period.unique())[-24:]
    masks['recent_24_months'] = frame.target_period.isin(periods)
    return masks


def summarize(frame, scores):
    metrics = ['abs', 'sq', 'err', 'cov90', 'width90', 'is90', 'cov80', 'width80', 'is80', 'brier', 'log'] + \
              [f'brier_{t}' for t in THRESHOLDS] + [f'log_{t}' for t in THRESHOLDS]
    complete = np.isfinite(scores[[(m, x) for m in METHODS for x in ('abs', 'is90', 'brier', 'log')]]).all(axis=1)
    rows, paired = [], []
    for subset, mask in _subset_masks(frame).items():
        idx = frame.index[mask & complete]
        if not len(idx):
            continue
        part = scores.loc[idx]
        monthly = part.groupby(frame.loc[idx, 'target_period']).mean()
        events = {t: int((frame.loc[idx].drop_duplicates('target_period').actual_first > t).sum()) for t in THRESHOLDS}
        for m in METHODS:
            row = dict(subset=subset, method=m, label=LABELS[m], n_rows=len(idx), n_months=len(monthly))
            for x in metrics:
                row[x] = float(monthly[(m, x)].mean())
            row['mae'], row['rmse'], row['bias'] = row.pop('abs'), float(np.sqrt(row.pop('sq'))), row.pop('err')
            row.update({f'events_gt_{t}': events[t] for t in THRESHOLDS})
            rows.append(row)
            for x in ('abs', 'is90', 'brier', 'log'):
                for base in ('P', 'D'):
                    if base == m:
                        continue
                    diff = monthly[(m, x)] - monthly[(base, x)]
                    lo, hi, share = block_bootstrap(diff)
                    paired.append(dict(subset=subset, method=m, baseline=base,
                                       metric={'abs': 'mae'}.get(x, x), n_months=len(monthly),
                                       diff=float(diff.mean()), ci95_low=lo, ci95_high=hi))
    return pd.DataFrame(rows), pd.DataFrame(paired)


def gate(summary, paired):
    """Apply the pre-registered gate exactly as written in the doc."""
    s = summary.set_index(['subset', 'method'])
    p = paired[paired.baseline == 'P'].set_index(['subset', 'method', 'metric'])
    results = {}
    for m in ['A', 'B', 'C', 'D']:
        checks = {
            'G1_mae_since2023_ci_below_0': p.loc[('since_2023', m, 'mae'), 'ci95_high'] < 0,
            'G1_mae_recent24_ci_below_0': p.loc[('recent_24_months', m, 'mae'), 'ci95_high'] < 0,
            'G1_abs_bias_since2023_le_0.10': abs(s.loc[('since_2023', m), 'bias']) <= 0.10,
            'G2_stress_mae_diff_le_0.05': p.loc[('stress_2020_2021', m, 'mae'), 'diff'] <= 0.05,
            'G2_excovid_mae_diff_le_0': p.loc[('ex_covid_2019_on', m, 'mae'), 'diff'] <= 0,
            'G3_is90_since2023_ci_below_0': p.loc[('since_2023', m, 'is90'), 'ci95_high'] < 0,
            'G3_is90_recent24_ci_below_0': p.loc[('recent_24_months', m, 'is90'), 'ci95_high'] < 0,
            'G3_cov90_since2023_ge_P': s.loc[('since_2023', m), 'cov90'] >= s.loc[('since_2023', 'P'), 'cov90'],
            'G3_stress_is90_le_1.10P': s.loc[('stress_2020_2021', m), 'is90'] <= 1.10 * s.loc[('stress_2020_2021', 'P'), 'is90'],
            'G4_brier_since2023_ci_below_0': p.loc[('since_2023', m, 'brier'), 'ci95_high'] < 0,
            'G4_brier_recent24_ci_below_0': p.loc[('recent_24_months', m, 'brier'), 'ci95_high'] < 0,
            'G4_log_since2023_below_P': s.loc[('since_2023', m), 'log'] < s.loc[('since_2023', 'P'), 'log'],
            'G4_stress_brier_diff_le_0.02': p.loc[('stress_2020_2021', m, 'brier'), 'diff'] <= 0.02,
            'G5_mae_since2023_le_D_plus_0.01': s.loc[('since_2023', m), 'mae'] <= s.loc[('since_2023', 'D'), 'mae'] + 0.01,
        }
        results[m] = {'checks': {k: bool(v) for k, v in checks.items()}, 'pass': bool(all(checks.values()))}
    passing = [m for m in results if results[m]['pass']]
    choice = None
    if passing:
        mae = {m: s.loc[('since_2023', m), 'mae'] for m in passing}
        best = min(mae, key=mae.get)
        choice = 'A' if 'A' in passing and mae['A'] <= mae[best] + 0.01 else best
    return {'candidates': results, 'passing': passing, 'selected': choice}


def write_production_state(pred, manifest_sha=None, state_path=STATE_PATH, store_path=None):
    """Versioned production state for the selected candidate (C).

    * Shrinkage weight from the bridge's last WINDOW released ex-COVID final
      receipts (exactly what candidate C used for a forecast after the newest
      release in the replay).
    * Calibrator error store from candidate C's OWN released final receipts.
    """
    from labor.nowcast.calibration_store import error_store_path, save_error_store
    receipts = final_receipts(pred, 'P_forecast')
    receipts = receipts[np.isfinite(receipts.error)]
    tail = receipts.tail(WINDOW)
    rows = [{'target_period': r.target_period.strftime('%Y-%m'), 'release_date': r.release_date.strftime('%Y-%m-%d'),
             'forecast_date': r.forecast_date.strftime('%Y-%m-%d'), 'bridge_forecast': round(float(r.P_forecast), 6),
             'latest_released': float(r.L), 'first_print': float(r.actual_first)} for r in tail.itertuples()]
    # Derive from the stored (rounded) receipts so load_adjuster's re-check is exact.
    weight = shrinkage_weight([r['bridge_forecast'] for r in rows], [r['latest_released'] for r in rows],
                              [r['first_print'] for r in rows])
    own = final_receipts(pred, 'C_forecast')
    own = own[np.isfinite(own.error)]
    store = pd.DataFrame({'date': own.target_period.dt.strftime('%Y-%m-%d'), 'forecast': own.C_forecast,
                          'actual': own.actual_first, 'error': own.error}).sort_values('date')
    # Round so a monthly refresh diff shows new receipts, not 1e-15 BLAS noise.
    store[['forecast', 'error']] = store[['forecast', 'error']].round(10)
    path = Path(store_path) if store_path else error_store_path('unemployment')
    if store_path:
        path.parent.mkdir(parents=True, exist_ok=True)
        store.to_csv(path, index=False)
    else:
        save_error_store('unemployment', store)
    state = {
        'method': METHOD,
        'description': 'Emitted unemployment point = L + weight*(levels bridge - L); L = latest released rate. '
                       'Selected by the pre-registered gate in docs/LABOR_UNEMPLOYMENT_BIAS.md. '
                       'Refreshed monthly by refit.yml: python -m labor.backtest.unemployment_bias --refresh-production',
        'weight': float(weight), 'window': WINDOW, 'min_receipts': MIN_RECEIPTS,
        'built_from': {'replay': 'labor.backtest.unemployment_bias weekday_emissions',
                       'replay_manifest_sha256': manifest_sha,
                       'error_store_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'error_store_rows': int(len(store))},
        'receipts': rows,
    }
    import yaml
    Path(state_path).write_text('# Generated; do not edit by hand (see description).\n' + yaml.safe_dump(state, sort_keys=False))
    return state


def run(start='2016-01-01', as_of='2026-09-12', output=OUTPUT, evidence=EVIDENCE, vintage_dir=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames, paths = load_frames(vintage_dir)
    outcomes = move_outcomes(frames['UNRATE'], as_of, start)
    tasks = build_tasks(outcomes, 'weekday_emissions')
    pred = replay(frames, tasks).merge(outcomes[['target_period', 'actual_first']], on='target_period', validate='many_to_one')
    pred = derive_corrections(pred)
    pred = pd.concat([pred] + [calibrate(pred, m) for m in METHODS], axis=1)
    pred.to_csv(output / 'predictions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    scored = pred[pred.target_period >= '2019-01-01']
    scores = score_rows(scored)
    summary, paired = summarize(scored, scores)
    verdict = gate(summary, paired)
    manifest = {'grid': 'weekday_emissions', 'replay_start': start, 'as_of': as_of,
                'input_sha256': {sid: hashlib.sha256(p.read_bytes()).hexdigest() for sid, p in paths.items()},
                'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                    Path(__file__), ROOT / 'src/labor/models/differenced_bridge.py',
                    ROOT / 'src/labor/models/bridge_model.py', ROOT / 'src/labor/config/targets.yaml']},
                'rows_scored': int(len(scored)), 'gate': verdict,
                'fallback_rows': {m: int(scored[f'{m}_fallback'].sum()) for m in ('P', 'A')},
                'missing_forecasts': {m: int(scored[f'{m}_forecast'].isna().sum()) for m in METHODS}}
    summary.to_csv(output / 'summary.csv', index=False)
    paired.to_csv(output / 'paired.csv', index=False)
    (output / 'manifest.json').write_text(json.dumps(_json_safe(manifest), indent=2))
    if evidence is not None:
        summary.to_csv(Path(evidence) / 'unemployment_bias_summary.csv', index=False, float_format='%.6g')
        paired.to_csv(Path(evidence) / 'unemployment_bias_paired.csv', index=False, float_format='%.6g')
        (Path(evidence) / 'unemployment_bias_manifest.json').write_text(json.dumps(_json_safe(manifest), indent=2))
    print(json.dumps(_json_safe(verdict), indent=2))
    return pred, summary, paired, verdict


def _move_cache(src: Path, dst: Path, copy=False):
    import shutil
    dst.parent.mkdir(parents=True, exist_ok=True)
    op = shutil.copy2 if copy else shutil.move
    src_manifest, dst_manifest = src.with_suffix('.manifest.json'), dst.with_suffix('.manifest.json')
    op(str(src), str(dst))
    if src_manifest.exists():
        op(str(src_manifest), str(dst_manifest))
    else:
        dst_manifest.unlink(missing_ok=True)


def stage_vintages(as_of, stage=REFRESH_STAGE, originals=VINTAGE_DIR, fetch=None):
    """Re-fetch every replay series' ALFRED history through ``as_of`` into ``stage``.

    Each series is compared against its current copy (the stage if it exists,
    else the shared ``fed_vintages`` cache, which is never modified). The new
    pull replaces the stage only if it keeps every first print the current copy
    holds, unchanged; otherwise, or if the fetch fails, the current copy stays,
    so a bad pull can make the state less fresh but never rewrites history.
    Returns a note for every series that was not refreshed.
    """
    from shared.vintage import read_cache
    from shared.vintage_refresh import first_release
    if fetch is None:
        from fed.data import fetch_vintages

        def fetch(sid, path):
            return fetch_vintages(sid, path, as_of, refresh=True)
    stage, originals = Path(stage), Path(originals)
    incoming = stage / '_incoming'
    notes = []
    for sid in replay_series_ids():
        staged = stage / f'{sid}.parquet'
        if not staged.exists():
            _move_cache(originals / f'{sid}.parquet', staged, copy=True)
        old = read_cache(staged, sid)
        candidate = incoming / f'{sid}.parquet'
        try:
            new = fetch(sid, candidate)
        except Exception as exc:
            notes.append(f'{sid}: re-fetch failed ({type(exc).__name__}); kept existing cache')
            continue
        old_fr, new_fr = first_release(old), first_release(new)
        lost = old_fr.index.difference(new_fr.index)
        common = old_fr.index.intersection(new_fr.index)
        changed = common[~np.isclose(old_fr[common].to_numpy(float), new_fr[common].to_numpy(float), equal_nan=True)]
        if len(lost) or len(changed):
            notes.append(f'{sid}: re-fetch lost {len(lost)} / changed {len(changed)} first prints; kept existing cache')
            continue
        _move_cache(candidate, staged)
    return notes


def refresh_production(as_of=None, stage=REFRESH_STAGE, output=OUTPUT, fetch=None):
    """Monthly CI refresh: re-fetch vintages, rerun the pre-registered gate, and
    rewrite the production state only if the gate still selects candidate C."""
    as_of = as_of or pd.Timestamp.today().strftime('%Y-%m-%d')
    notes = stage_vintages(as_of, stage, fetch=fetch)
    pred, _, _, verdict = run(as_of=as_of, output=output, evidence=None, vintage_dir=stage)
    if verdict['selected'] != 'C':
        return {'updated': False, 'selected': verdict['selected'], 'notes': notes}
    state = write_production_state(pred, hashlib.sha256((Path(output) / 'manifest.json').read_bytes()).hexdigest())
    return {'updated': True, 'selected': 'C', 'notes': notes, 'weight': state['weight'],
            'receipts_through': state['receipts'][-1]['target_period'],
            'error_store_rows': state['built_from']['error_store_rows']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--start', default='2016-01-01')
    parser.add_argument('--as-of', default='2026-09-12')
    parser.add_argument('--no-evidence', action='store_true')
    parser.add_argument('--refresh-production', action='store_true',
                        help='CI monthly refresh: re-fetch vintages through --as-of (default today), rerun the '
                             'gate, and rewrite the production state only if it still selects C.')
    parser.add_argument('--write-production-state', action='store_true',
                        help='Write config/unemployment_adjustment.yaml and the unemployment OOS error store '
                             'from the saved replay (requires a gate that selected C); no replay is rerun.')
    args = parser.parse_args()
    if args.refresh_production:
        as_of = None if args.as_of == parser.get_default('as_of') else args.as_of
        outcome = refresh_production(as_of)
        for note in outcome['notes']:
            print(f'::warning::unemployment state refresh: {note}')
        if not outcome['updated']:
            raise SystemExit(f"::error::Unemployment gate now selects {outcome['selected']!r}, not C; production "
                             "state left unchanged. Review docs/LABOR_UNEMPLOYMENT_BIAS.md before re-promoting.")
        print(f"weight={outcome['weight']:.4f} receipts through {outcome['receipts_through']}; "
              f"error store rows={outcome['error_store_rows']}")
    elif args.write_production_state:
        manifest_path = OUTPUT / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest['gate']['selected'] != 'C':
            raise SystemExit(f"Gate selected {manifest['gate']['selected']!r}, not C; production state unchanged")
        pred = pd.read_csv(OUTPUT / 'predictions.csv.gz', parse_dates=['target_period', 'release_date', 'forecast_date'])
        state = write_production_state(pred, hashlib.sha256(manifest_path.read_bytes()).hexdigest())
        print(f"weight={state['weight']:.4f} receipts through {state['receipts'][-1]['target_period']}; "
              f"error store rows={state['built_from']['error_store_rows']}")
    else:
        run(args.start, args.as_of, evidence=None if args.no_evidence else EVIDENCE)
