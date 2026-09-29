"""#42 production-conditions gate: dated-index basket vs legacy on item 28's panels.

Pre-registered in docs/INFLATION_INDEX_BASKET.md ("Production-conditions gate").
Both arms use archived ALFRED release vintages at the 15th-of-month cadence, the
same training policy, first-release targets and release-causal calibration.
Research only: nothing here writes production state.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from inflation.backtest import release_causal_probability as rcp
from inflation.backtest.index_basket_forecasts import aggregate_forecast
from inflation.backtest.index_basket_validation import CANDIDATE, OUTPUT as INDEX_OUTPUT, catalog, reconstruct
from inflation.data.released_panel import build_asof_macro, first_release_targets
from inflation.data.vintage_fetch import OBSERVATION_START, load_cached
from inflation.forecast.forecaster import Forecaster
from inflation.models.aggregator import Aggregator
from inflation.models.model_registry import build_item_configs, load_config
from inflation.models.training_policy import fit_with_policy, policy_spec
from inflation.nowcast.calibration_store import PROB_THRESHOLDS
from shared.paths import BACKTEST_DIR, DATA_PROC, ROOT
from shared.signal import _json_safe
from shared.vintage import asof_series, cache_receipt, read_cache

EXTRA_DIR = DATA_PROC / 'inflation_index_vintages'
EXTRA_SERIES = ('CPIAPPSL', 'CUSR0000SACL1E', 'CUSR0000SASLE', 'CUSR0000SEEB')
LEVEL_START = '2012-12-01'   # December base of the first (2013) weight release
TIMEZONE = 'America/New_York'
KEYS = ['forecast_date', 'target_month', 'horizon']
SHOCK = ('2020-01-01', '2021-12-01')


def level_ids():
    manifest = json.loads((INDEX_OUTPUT / 'levels_manifest.json').read_text())
    ids = {s['series_id']: s['column'] for s in manifest['series'] if s['mode'] == 'sa'}
    return {sid: col for sid, col in ids.items() if not col.startswith('legacy_')}


def load_frames():
    frames, receipts = load_cached()
    for sid in EXTRA_SERIES:
        path = EXTRA_DIR / f'{sid}.parquet'
        frames[sid] = read_cache(path, sid, OBSERVATION_START)
        receipts[sid] = cache_receipt(path, sid)
    missing = [sid for sid in level_ids() if sid not in frames]
    if missing:
        raise ValueError(f'Missing vintage archives: {missing}')
    unverified = [sid for sid in level_ids() if receipts[sid].get('status') != 'verified']
    if unverified:
        raise ValueError(f'Unverified vintage archives: {unverified}')
    return frames, receipts


def asof_levels(frames, cutoff, ids=None):
    """Index levels published strictly before `cutoff`, month-start index from 2012-12."""
    ids = ids or level_ids()
    columns = {col: asof_series(frames[sid], cutoff).resample('MS').last() for sid, col in ids.items()}
    frame = pd.DataFrame(columns).sort_index()
    frame = frame.loc[LEVEL_START:]
    return frame.asfreq('MS') if len(frame) else frame


def months_between(later, earlier):
    return (pd.Timestamp(later).to_period('M') - pd.Timestamp(earlier).to_period('M')).n


def candidate_panel(frames, panel, targets, n_boot=rcp.N_BOOT):
    legacy_config, config = load_config(), load_config(CANDIDATE)
    spec = panel['spec'] or policy_spec(legacy_config, 'live')
    items = build_item_configs(config)
    releases = catalog()
    rows, skipped = [], []
    for cadence in rcp.cadence_dates(panel['start'], panel['end']):
        asof = pd.Timestamp(cadence).tz_localize(TIMEZONE)
        levels = asof_levels(frames, cadence)
        macro = build_asof_macro(frames, cadence, config=config,
                                 missing_external_predictors={'manheim_yoy': rcp.MANHEIM_REASON})
        target = pd.Timestamp(cadence).to_period('M').to_timestamp()
        try:
            history = reconstruct(levels, releases, config, asof)
        except ValueError as exc:
            skipped.append({'cadence': str(cadence.date()), 'reason': f'reconstruct: {exc}'})
            continue
        training = macro.copy()
        for key, item in items.items():
            training[item.target_col] = history[key].reindex(training.index)
        models, receipt = fit_with_policy(config, training, cadence, spec)
        fc = Forecaster(models, Aggregator(items, config['groups'])).forecast(training, horizon=rcp.MAX_HORIZON)
        observed = history[[f'{k}_index' for k in items]].join(levels[['headline', 'core']]).dropna()
        if fc.empty or target not in fc.index or observed.empty:
            skipped.append({'cadence': str(cadence.date()), 'reason': 'target month not forecastable'})
            continue
        origin = observed.index.max()
        points = {k: float(fc.loc[target, f'{k}_fc']) for k in items}
        rng = np.random.default_rng(42)
        samples = {k: m.bootstrap_samples(points[k], n_boot=n_boot, rng=rng) for k, m in models.items()}
        last_released = rcp._last_released_month(targets, 'headline', cadence)
        horizon = rcp.MAX_HORIZON if last_released is None else int(np.clip(months_between(target, last_released), 1, rcp.MAX_HORIZON))
        row = {'forecast_date': pd.Timestamp(cadence), 'target_month': target, 'horizon': horizon,
               'origin_month': origin, 'policy_id': receipt['policy_id'], 'model_version': receipt['model_version'],
               'n_items_fallback': sum(1 for m in models.values() if m._using_fallback)}
        try:
            for series in ('headline', 'core'):
                prefix = '' if series == 'headline' else 'core_'
                row[f'{series}_fc'] = float(aggregate_forecast(points, target, origin, asof, levels, history,
                                                               releases, config, series))
                draws = aggregate_forecast(samples, target, origin, asof, levels, history, releases, config, series)
                for conf in rcp.CONFIDENCES:
                    alpha = (1 - conf) / 2
                    row[f'{prefix}bootstrap_lower_{conf}'] = float(np.nanpercentile(draws, alpha * 100))
                    row[f'{prefix}bootstrap_upper_{conf}'] = float(np.nanpercentile(draws, (1 - alpha) * 100))
        except (ValueError, KeyError) as exc:
            skipped.append({'cadence': str(cadence.date()), 'reason': f'aggregate: {exc}'})
            continue
        rows.append(row)
    return pd.DataFrame(rows), skipped


def calibrated(rows, targets):
    """Item 28's release-causal calibration, per series, using this arm's own errors."""
    out = {}
    for series in ('headline', 'core'):
        errors = rcp._error_frame(rows, targets, series)
        errors['error'] = errors.actual - errors.forecast
        detail = rcp.causal_calibration(rows.rename(columns={f'{series}_fc': 'forecast'}), errors)
        out[series] = (errors, detail)
    return out


def compare(legacy, candidate, panel):
    """Paired point, interval and probability comparison for one panel."""
    records = []
    for series in ('headline', 'core'):
        (lerr, ldet), (cerr, cdet) = legacy[series], candidate[series]
        points = lerr.merge(cerr, on=KEYS + ['actual'], suffixes=('_legacy', '_candidate'))
        windows = {'all': points.target_month.notna()}
        if panel == 'causal_expanding':
            windows['shock2020_2021'] = points.target_month.between(*SHOCK)
        for window, mask in windows.items():
            part = points[mask]
            for arm in ('legacy', 'candidate'):
                err = part[f'forecast_{arm}'] - part.actual
                records.append(dict(panel=panel, series=series, metric='mae', window=window, arm=arm,
                                    n=len(part), value=float(err.abs().mean()) if len(part) else np.nan,
                                    bias=float(err.mean()) if len(part) else np.nan))
        both = ldet.merge(cdet, on=KEYS + ['actual'], suffixes=('_legacy', '_candidate'))
        for arm in ('legacy', 'candidate'):
            lo, hi = both[f'lower_0.9_{arm}'], both[f'upper_0.9_{arm}']
            y = both.actual
            score = (hi - lo) + 20 * ((lo - y).clip(lower=0) + (y - hi).clip(lower=0))
            records.append(dict(panel=panel, series=series, metric='interval_score_90', window='all', arm=arm,
                                n=len(both), value=float(score.mean()) if len(both) else np.nan,
                                coverage=float(y.between(lo, hi).mean()) if len(both) else np.nan,
                                width=float((hi - lo).mean()) if len(both) else np.nan))
        if series == 'headline':
            briers = {'legacy': [], 'candidate': []}
            used = []
            for c in PROB_THRESHOLDS:
                cols = [f'isotonic_{c}_legacy', f'isotonic_{c}_candidate']
                part = both[np.isfinite(both[cols]).all(axis=1)]
                event = (part.actual > c).astype(float)
                if not (0 < event.sum() < len(event)):
                    continue
                used.append(c)
                for arm in briers:
                    briers[arm].append(float(((part[f'isotonic_{c}_{arm}'] - event) ** 2).mean()))
            for arm, values in briers.items():
                records.append(dict(panel=panel, series=series, metric='mean_brier', window='all', arm=arm,
                                    n=len(both), value=float(np.mean(values)) if values else np.nan,
                                    thresholds=len(used)))
    return pd.DataFrame(records)


def gate(summary):
    table = summary.set_index(['panel', 'series', 'metric', 'window', 'arm']).value
    def ok(panel, series, metric, window='all', tolerance=1.0):
        cand, leg = table[(panel, series, metric, window, 'candidate')], table[(panel, series, metric, window, 'legacy')]
        return bool(np.isfinite(cand) and np.isfinite(leg) and cand <= tolerance * leg)
    series = ('headline', 'core')
    checks = {
        '1_point_production_frozen': all(ok('production_frozen', s, 'mae') for s in series),
        '2_point_causal_expanding': all(ok('causal_expanding', s, 'mae') for s in series),
        '3_shock_2020_2021_within_10pct': all(ok('causal_expanding', s, 'mae', 'shock2020_2021', 1.10) for s in series),
        '4_interval_score': all(ok(p, s, 'interval_score_90') for p in ('production_frozen', 'causal_expanding') for s in series),
        '5_brier': all(ok(p, 'headline', 'mean_brier') for p in ('production_frozen', 'causal_expanding')),
    }
    checks['promote'] = all(checks.values())
    return checks


def run(output=BACKTEST_DIR / 'inflation_index_release_causal', n_boot=rcp.N_BOOT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames, receipts = load_frames()
    targets = first_release_targets(frames)
    summaries, report = [], {'panels': {}}
    for name in ('production_frozen', 'causal_expanding'):
        panel = rcp.PANELS[name]
        legacy_rows, _, meta = rcp.run_panel(frames, panel, targets=targets, n_boot=n_boot)
        candidate_rows, skipped = candidate_panel(frames, panel, targets, n_boot=n_boot)
        legacy_rows.to_csv(output / f'legacy_{name}.csv', index=False)
        candidate_rows.to_csv(output / f'candidate_{name}.csv', index=False)
        summary = compare(calibrated(legacy_rows, targets), calibrated(candidate_rows, targets), name)
        summaries.append(summary)
        report['panels'][name] = {'legacy_rows': len(legacy_rows), 'candidate_rows': len(candidate_rows),
                                  'legacy_skipped': meta['skipped'], 'candidate_skipped': skipped}
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(output / 'summary.csv', index=False)
    report['gate'] = gate(summary)
    report['summary'] = summary.to_dict('records')
    report['vintage_receipts'] = {sid: receipts[sid].get('sha256') for sid in level_ids()}
    sources = [Path(__file__), ROOT / 'src/inflation/backtest/release_causal_probability.py',
               ROOT / 'src/inflation/backtest/index_basket_forecasts.py',
               ROOT / 'src/inflation/backtest/index_basket_validation.py', CANDIDATE,
               INDEX_OUTPUT / 'weight_catalog.json']
    report['input_sha256'] = {str(Path(p).relative_to(ROOT)): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources}
    report['limitations'] = [
        'Monthly-cadence emission path only (item 28): no intra-month daily-refresh items.',
        'Manheim has no vintages; used_vehicles falls back in both arms.',
        'Both panels overlap in 2023-26; this is development evidence, not an untouched holdout.',
        'Bootstrap bands keep independent item draws (item 40); gated bands are release-causal conformal.']
    (output / 'report.json').write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    result = run()
    print(json.dumps(result['gate'], indent=2))
    print(pd.DataFrame(result['summary']).round(4).to_string(index=False))
