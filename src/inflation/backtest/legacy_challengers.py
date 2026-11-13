"""Legacy fed-inflation-forecast challengers on the release-causal harness.

Pre-registered in docs/INFLATION_LEGACY_CHALLENGERS.md. Each candidate swaps one
item specification (or, for energy, the month aggregation of two daily inputs)
into the production config and is replayed with item 28's
`release_causal_probability.run_panel`. Item forecasts are independent across
items, so several candidates for *different* items share one replay ("run"), and
the isolated headline/core effect of each candidate is recomputed exactly by
substituting its item forecasts into the baseline basket.

Research only: nothing here writes production state.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from inflation.backtest import release_causal_probability as rcp
from inflation.data.released_panel import (first_release_item_values, first_release_series,
                                           first_release_targets)
from inflation.data.vintage_fetch import load_cached
from inflation.models.aggregator import Aggregator
from inflation.models.model_registry import build_item_configs, load_config
from shared.paths import BACKTEST_DIR, DATA_PROC, ROOT
from shared.signal import _json_safe
from shared.vintage import asof_series

KEYS = ['forecast_date', 'target_month', 'horizon']
TSA_PATH = DATA_PROC / 'tsa_throughput.csv'
OUTPUT = BACKTEST_DIR / 'inflation_legacy_challengers'
EVIDENCE = ROOT / 'docs' / 'inflation-legacy-challengers'

PANELS = {
    'production_frozen': rcp.PANELS['production_frozen'],
    'causal_expanding': rcp.PANELS['causal_expanding'],
    'causal_expanding_long': {
        'label': 'Causal expanding refit, long window (item-level power only)',
        'spec': {'policy': 'expanding'}, 'start': '2016-01-01', 'end': '2026-08-31',
        'production_matcher': False,
    },
}
GATE_PANELS = ('production_frozen', 'causal_expanding')
MIN_ITEM_GAIN = 0.05
MAX_P = 0.10
MIN_YEAR_SHARE = 2 / 3
MIN_YEAR_N = 6
BLOCK = 6
N_BLOCK_BOOT = 5000

AR1 = {'name': '_ar1', 'lag': 1, 'source': 'self'}
AR3 = {'name': '_ar3', 'lag': 3, 'source': 'self'}


def _p(name, lag, source='fred'):
    return {'name': name, 'lag': lag, 'source': source}


def _mv(*predictors):
    return {'type': 'multivariate', 'predictors': list(predictors), 'fallback': 'ar1'}


def _ar1_only():
    return {'type': 'ar1_only', 'predictors': [], 'fallback': 'ar1'}


def _champion_plus(*extra):
    """Champion predictors plus `extra` (legacy challenger semantics)."""
    def build(model):
        return _mv(*copy.deepcopy(model['predictors']), *extra)
    return build


# name -> item, run, model (dict, callable(champion model) or None for a macro-only
# change), primary (pre-registered legacy spec) or check_of (lag/structure check).
CANDIDATES = {
    # c946dba promotions
    'food_home_ppi_fd_l3': dict(item='food_home', run='R1', primary=True,
                                model=_mv(AR1, _p('ppi_fd_yoy', 3))),
    'food_home_ppi_fd_l1': dict(item='food_home', run='R2', check_of='food_home_ppi_fd_l3',
                                model=_mv(AR1, _p('ppi_fd_yoy', 1))),
    'food_home_ppi_fd_l2': dict(item='food_home', run='R3', check_of='food_home_ppi_fd_l3',
                                model=_mv(AR1, _p('ppi_fd_yoy', 2))),
    'food_home_ppi_fd_l6': dict(item='food_home', run='R4', check_of='food_home_ppi_fd_l3',
                                model=_mv(AR1, _p('ppi_fd_yoy', 6))),
    'mv_ins_used12_new12': dict(item='mv_insurance', run='R1', primary=True,
                                model=_mv(_p('cpi_used_mv_yoy', 12), _p('cpi_new_mv_yoy', 12), AR1)),
    'mv_ins_used12_new6': dict(item='mv_insurance', run='R3', check_of='mv_ins_used12_new12',
                               model=_mv(_p('cpi_used_mv_yoy', 12), _p('cpi_new_mv_yoy', 6), AR1)),
    'mv_ins_used12_new18': dict(item='mv_insurance', run='R4', check_of='mv_ins_used12_new12',
                                model=_mv(_p('cpi_used_mv_yoy', 12), _p('cpi_new_mv_yoy', 18), AR1)),
    # ddbbdbe final legacy spec (selected on the direct BLS target)
    'mv_ins_used24_new12': dict(item='mv_insurance', run='R2', primary=True,
                                model=_mv(_p('cpi_used_mv_yoy', 24), _p('cpi_new_mv_yoy', 12), AR1)),
    # ddbbdbe services simplification
    'medical_ar1_ar3': dict(item='medical_services', run='R1', primary=True, model=_mv(AR1, AR3)),
    'medical_ar1': dict(item='medical_services', run='R3', check_of='medical_ar1_ar3', model=_ar1_only()),
    'recreation_ar1_ar3': dict(item='recreation_services', run='R1', primary=True, model=_mv(AR1, AR3)),
    'recreation_ar1': dict(item='recreation_services', run='R2', check_of='recreation_ar1_ar3',
                           model=_ar1_only()),
    'food_away_ar1_ar3': dict(item='food_away', run='R1', primary=True, model=_mv(AR1, AR3)),
    'food_away_ar1': dict(item='food_away', run='R2', check_of='food_away_ar1_ar3', model=_ar1_only()),
    'education_ar1': dict(item='education_comm', run='R1', primary=True, model=_ar1_only()),
    'education_ar1_ar3': dict(item='education_comm', run='R2', check_of='education_ar1', model=_mv(AR1, AR3)),
    'other_services_ar1': dict(item='other_services', run='R1', primary=True, model=_ar1_only()),
    'other_services_ar1_ar3': dict(item='other_services', run='R2', check_of='other_services_ar1',
                                   model=_mv(AR1, AR3)),
    # legacy shadow candidates
    'medical_ppi_physician_l6': dict(item='medical_services', run='R2', primary=True,
                                     model=_champion_plus(_p('ppi_physician_yoy', 6))),
    'airfares_tsa_vs2019_l1': dict(item='airfares', run='R1', primary=True, tsa=True,
                                   model=_champion_plus(_p('tsa_pax_vs_2019', 1, 'external'))),
    'airfares_tsa_vs2019_l2': dict(item='airfares', run='R2', check_of='airfares_tsa_vs2019_l1', tsa=True,
                                   model=_champion_plus(_p('tsa_pax_vs_2019', 2, 'external'))),
    'airfares_tsa_vs2019_l3': dict(item='airfares', run='R3', check_of='airfares_tsa_vs2019_l1', tsa=True,
                                   model=_champion_plus(_p('tsa_pax_vs_2019', 3, 'external'))),
    # ddbbdbe energy resampling: a macro change, not an item spec change
    'energy_month_last': dict(item='energy', run='R1', primary=True, model=None, energy_last=True),
}
RUNS = ('R1', 'R2', 'R3', 'R4')
REAL_TIME = {
    'airfares_tsa_vs2019_l1': 'TSA posts each day the next morning; production has no TSA fetcher '
                              '(legacy tsa_fetcher.py scrapes tsa.gov HTML)',
}


def _item_spec_key(config, item):
    meta = config.get('meta', {})
    v2 = f'{item}_v2'
    if v2 in config['items'] and meta.get(f'{item}_model_version') == 'v2':
        return v2
    return item


def run_config(base_config, run):
    """Production config with every item candidate assigned to `run` swapped in."""
    config = copy.deepcopy(base_config)
    seen = set()
    for name, cand in CANDIDATES.items():
        if cand['run'] != run or cand['model'] is None:
            continue
        if cand['item'] in seen:
            raise ValueError(f'Two candidates for {cand["item"]} in run {run}')
        seen.add(cand['item'])
        key = _item_spec_key(config, cand['item'])
        model = cand['model']
        config['items'][key]['model'] = model(base_config['items'][key]['model']) if callable(model) \
            else copy.deepcopy(model)
    return config


def run_flags(run):
    members = [c for c in CANDIDATES.values() if c['run'] == run]
    return {'energy_last': any(c.get('energy_last') for c in members)}


# ─────────────────────────────────────────────────────────────────────────────
# Release-causal inputs that the as-of builder does not produce on its own
# ─────────────────────────────────────────────────────────────────────────────

DAILY_LAST = {'GASREGW': 'gasoline_retail', 'DHHNGSP': 'nat_gas'}


def daily_monthly(frame, cutoff, how):
    series = asof_series(frame, cutoff)
    return series.resample('MS').last() if how == 'last' else series.resample('MS').mean()


def replace_daily_aggregation(macro, frames, cutoff, how='last'):
    """Rebuild gasoline/nat-gas levels and YoY/MoM with month-`how` aggregation."""
    out = macro.copy()
    for series_id, column in DAILY_LAST.items():
        if series_id not in frames or column not in out.columns:
            continue
        level = daily_monthly(frames[series_id], cutoff, how)
        out[column] = level.reindex(out.index)
        out[f'{column}_yoy'] = (level.pct_change(12, fill_method=None) * 100).reindex(out.index)
        out[f'{column}_mom'] = (level.pct_change(1, fill_method=None) * 100).reindex(out.index)
    return out


def load_tsa(path=TSA_PATH):
    if not Path(path).exists():
        return None
    frame = pd.read_csv(path, parse_dates=['date']).set_index('date')
    return frame['tsa_pax'].sort_index()


def tsa_features(daily, cutoff):
    """Monthly TSA features known before `cutoff`.

    A day's count is posted the next morning, so days strictly before the cutoff
    day are known; a month's mean is used only once the month is complete. The
    2019 baseline is the legacy definition (same calendar month of 2019).
    """
    cutoff = pd.Timestamp(cutoff).normalize()
    known = daily[daily.index < cutoff]
    monthly = known.resample('MS').mean()
    complete = monthly.index + pd.offsets.MonthEnd(0) < cutoff
    monthly = monthly[complete]
    base = monthly[monthly.index.year == 2019]
    by_month = {d.month: v for d, v in base.items()}
    vs_2019 = pd.Series([(v / by_month[d.month] - 1) * 100 if d.month in by_month else np.nan
                         for d, v in monthly.items()], index=monthly.index)
    return pd.DataFrame({'tsa_pax': monthly, 'tsa_pax_vs_2019': vs_2019})


@contextmanager
def macro_variant(energy_last=False, tsa_daily=None):
    """Patch the replay's as-of builder for one run; restored on exit."""
    original = rcp.build_asof_macro

    def build(frames, cutoff, config=None, missing_external_predictors=None):
        macro = original(frames, cutoff, config=config,
                         missing_external_predictors=missing_external_predictors)
        if macro.empty:
            return macro
        if energy_last:
            macro = replace_daily_aggregation(macro, frames, cutoff, 'last')
        if tsa_daily is not None:
            feats = tsa_features(tsa_daily, cutoff)
            for column in feats.columns:
                macro[column] = feats[column].reindex(macro.index)
        return macro

    rcp.build_asof_macro = build
    try:
        yield
    finally:
        rcp.build_asof_macro = original


# ─────────────────────────────────────────────────────────────────────────────
# Tests on paired losses
# ─────────────────────────────────────────────────────────────────────────────

def dm_test(loss_base, loss_cand, h=1):
    """One-sided Diebold–Mariano: H1 = candidate loss is lower.

    Newey–West (Bartlett) long-run variance with lag floor(4 (n/100)^(2/9)) and
    the Harvey–Leybourne–Newbold small-sample correction; t(n-1) reference.
    """
    d = np.asarray(loss_base, float) - np.asarray(loss_cand, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 8:
        return {'n': n, 'mean_diff': float(d.mean()) if n else np.nan, 'stat': np.nan, 'p': np.nan}
    u = d - d.mean()
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    var = u @ u / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    if var <= 0:
        return {'n': n, 'mean_diff': float(d.mean()), 'stat': np.nan, 'p': np.nan}
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {'n': n, 'mean_diff': float(d.mean()), 'stat': float(stat),
            'p': float(1 - stats.t.cdf(stat, df=n - 1))}


def block_bootstrap_p(loss_base, loss_cand, block=BLOCK, n_boot=N_BLOCK_BOOT, seed=7):
    """Circular block bootstrap one-sided p for mean(base - cand) <= 0."""
    d = np.asarray(loss_base, float) - np.asarray(loss_cand, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2 * block:
        return np.nan
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n] % n
    centered = d[idx].mean(axis=1) - d.mean()
    return float(np.mean(centered >= d.mean()))


# ─────────────────────────────────────────────────────────────────────────────
# Replay and scoring
# ─────────────────────────────────────────────────────────────────────────────

def item_target_tables(frames, config, targets):
    tables = {}
    derived = first_release_item_values(frames, config)
    clock = targets[targets.series == 'headline'].set_index('target_month')['available_at']
    for key, cfg in build_item_configs(config).items():
        if cfg.fred_id and cfg.fred_id != 'residual':
            tables[key] = first_release_series(frames.get(cfg.fred_id), key)
        elif cfg.target_col in derived.columns:
            table = (derived[[cfg.target_col]].rename(columns={cfg.target_col: 'first_release_yoy'})
                     .reset_index().rename(columns={'date': 'target_month'}))
            table['available_at'] = table.target_month.map(clock)
            tables[key] = table.assign(certified_first_release=True)
    return tables


def replay(frames, base_config, targets, item_targets, panels, n_boot, output, tsa_daily):
    """Run base + every candidate run on every panel; cache item/row CSVs."""
    out = {}
    for run in ('R0',) + RUNS:
        config = base_config if run == 'R0' else run_config(base_config, run)
        flags = {'energy_last': False} if run == 'R0' else run_flags(run)
        for panel in panels:
            with macro_variant(energy_last=flags['energy_last'], tsa_daily=tsa_daily):
                rows, items, meta = rcp.run_panel(frames, PANELS[panel], config=config, targets=targets,
                                                  item_targets=item_targets, n_boot=n_boot)
            rows.to_csv(output / f'{run}_{panel}_rows.csv', index=False)
            items.to_csv(output / f'{run}_{panel}_items.csv', index=False)
            (output / f'{run}_{panel}_skipped.json').write_text(json.dumps(meta['skipped']))
            out[(run, panel)] = (rows, items, meta)
    return out


def load_replay(output, panels):
    """Re-read cached replay CSVs so scoring can be rerun without refitting."""
    out = {}
    for run in ('R0',) + RUNS:
        for panel in panels:
            rows = pd.read_csv(output / f'{run}_{panel}_rows.csv',
                               parse_dates=['forecast_date', 'target_month'])
            items = pd.read_csv(output / f'{run}_{panel}_items.csv',
                                parse_dates=['forecast_date', 'target_month'])
            skipped_path = output / f'{run}_{panel}_skipped.json'
            skipped = json.loads(skipped_path.read_text()) if skipped_path.exists() else []
            out[(run, panel)] = (rows, items, {'skipped': skipped})
    return out


def substituted_aggregates(base_items, cand_items, item, config):
    """Headline/core per forecast with only `item` replaced by the candidate's forecast."""
    aggregator = Aggregator(build_item_configs(config), config.get('groups', {}))
    wide = base_items.set_index(KEYS + ['item'])['forecast'].unstack('item')
    cand = cand_items[cand_items.item == item].set_index(KEYS)['forecast']
    swapped = wide.copy()
    swapped[item] = cand.reindex(swapped.index)
    records = []
    for frame, arm in ((wide, 'base'), (swapped, 'cand')):
        for key, row in frame.iterrows():
            values = {k: float(v) for k, v in row.items()}
            records.append(dict(zip(KEYS, key), arm=arm, headline_fc=aggregator.headline(values),
                                core_fc=aggregator.core(values)))
    return pd.DataFrame(records)


def actual_map(targets, series):
    table = targets[(targets.series == series) & targets.certified_first_release]
    return table.set_index('target_month').first_release_yoy


def baseline_scores(rows, targets):
    out = {}
    for series in ('headline', 'core'):
        err = (rows[f'{series}_fc'] - rows.target_month.map(actual_map(targets, series))).dropna()
        out[series] = {'n': int(len(err)), 'mae': float(err.abs().mean()), 'bias': float(err.mean())}
    return out


def persistence_filled(items, item):
    """Hold a candidate item at its last observed rate where its forecast is missing.

    Production (#41) holds an item with unusable model inputs at its own last
    rate; the replay instead drops it and renormalizes the basket. The October
    2025 CPI gap leaves AR(3) terms undefined at the 2026-01-15 cadence.
    """
    out = items.copy()
    gap = (out.item == item) & out.forecast.isna()
    out.loc[gap, 'forecast'] = out.loc[gap, 'persistence']
    return out


def aggregate_scores(base_rows, base_items, cand_items, item, config, targets):
    agg = substituted_aggregates(base_items, cand_items, item, config)
    check = agg[agg.arm == 'base'].merge(base_rows[KEYS + ['headline_fc', 'core_fc']], on=KEYS,
                                         suffixes=('', '_run'))
    drift = float(np.nanmax(np.abs(check.headline_fc - check.headline_fc_run))) if len(check) else 0.0
    if drift > 1e-9:
        raise AssertionError(f'Substituted baseline does not reproduce the replay ({drift})')
    out = {}
    for series in ('headline', 'core'):
        actual = actual_map(targets, series)
        wide = agg.pivot_table(index=KEYS, columns='arm', values=f'{series}_fc').reset_index()
        wide['actual'] = wide.target_month.map(actual)
        wide = wide.dropna(subset=['base', 'cand', 'actual'])
        eb, ec = wide.base - wide.actual, wide.cand - wide.actual
        out[series] = {'n': int(len(wide)), 'base_mae': float(eb.abs().mean()), 'cand_mae': float(ec.abs().mean()),
                       'base_rmse': float(np.sqrt((eb ** 2).mean())), 'cand_rmse': float(np.sqrt((ec ** 2).mean())),
                       'dm_p_abs': dm_test(eb.abs(), ec.abs())['p']}
    return out


def paired_items(base_items, cand_items, item, fitted_only=False):
    base = base_items[base_items.item == item]
    cand = cand_items[cand_items.item == item]
    both = base[KEYS + ['forecast', 'actual_first_release', 'persistence']].merge(
        cand[KEYS + ['forecast', 'using_fallback']], on=KEYS, suffixes=('_base', '_cand'))
    both = both.dropna(subset=['forecast_base', 'forecast_cand', 'actual_first_release'])
    if fitted_only:
        both = both[~both.using_fallback.astype(bool)]
    both = both.sort_values('target_month').reset_index(drop=True)
    both['err_base'] = both.forecast_base - both.actual_first_release
    both['err_cand'] = both.forecast_cand - both.actual_first_release
    both['err_persist'] = both.persistence - both.actual_first_release
    return both


def item_scores(both):
    if both.empty:
        return {'n': 0}
    ab, ac = both.err_base.abs(), both.err_cand.abs()
    half = len(both) // 2
    first, second = both.iloc[:half], both.iloc[half:]
    years = []
    for year, g in both.groupby(both.target_month.dt.year):
        years.append({'year': int(year), 'n': int(len(g)), 'base_mae': float(g.err_base.abs().mean()),
                      'cand_mae': float(g.err_cand.abs().mean())})
    eligible = [y for y in years if y['n'] >= MIN_YEAR_N]
    dm = dm_test(ab, ac)
    return {
        'n': int(len(both)), 'base_mae': float(ab.mean()), 'cand_mae': float(ac.mean()),
        'gain_pct': float(1 - ac.mean() / ab.mean()) if ab.mean() > 0 else np.nan,
        'base_rmse': float(np.sqrt((both.err_base ** 2).mean())),
        'cand_rmse': float(np.sqrt((both.err_cand ** 2).mean())),
        'persistence_mae': float(both.err_persist.abs().mean()),
        'base_bias': float(both.err_base.mean()), 'cand_bias': float(both.err_cand.mean()),
        'dm_stat': dm['stat'], 'dm_p_abs': dm['p'],
        'dm_p_sq': dm_test(both.err_base ** 2, both.err_cand ** 2)['p'],
        'block_boot_p_abs': block_bootstrap_p(ab, ac),
        'half1_gain_pp': float(first.err_base.abs().mean() - first.err_cand.abs().mean()) if half else np.nan,
        'half2_gain_pp': float(second.err_base.abs().mean() - second.err_cand.abs().mean()),
        'years': years,
        'years_improved': int(sum(y['cand_mae'] < y['base_mae'] for y in eligible)),
        'years_eligible': int(len(eligible)),
    }


def significance_panel(name, cand, panels):
    if cand.get('tsa') or cand.get('energy_last') or 'causal_expanding_long' not in panels:
        return 'causal_expanding'
    return 'causal_expanding_long'


def decide(name, cand, scores, aggregates, sig_panel):
    def gain(panel):
        return scores.get((name, panel), {}).get('gain_pct', np.nan)
    sig = scores.get((name, sig_panel), {})
    item_gain = all(np.isfinite(gain(p)) and gain(p) >= MIN_ITEM_GAIN for p in GATE_PANELS)
    significant = bool(np.isfinite(sig.get('dm_p_abs', np.nan)) and sig['dm_p_abs'] < MAX_P)
    stable = bool(sig.get('n') and sig['half1_gain_pp'] > 0 and sig['half2_gain_pp'] > 0
                  and sig['years_eligible'] and sig['years_improved'] / sig['years_eligible'] >= MIN_YEAR_SHARE)
    core_exempt = cand['item'] in {'food_home', 'food_away', 'energy'}
    aggregate = True
    for panel in GATE_PANELS:
        agg = aggregates.get((name, panel))
        if agg is None:
            aggregate = False
            continue
        aggregate &= agg['headline']['cand_mae'] <= agg['headline']['base_mae']
        if not core_exempt:
            aggregate &= agg['core']['cand_mae'] <= agg['core']['base_mae']
    real_time = True
    filled = True
    for panel in GATE_PANELS:
        agg = aggregates.get((name, panel, 'persistence_fill'))
        if agg is None:
            filled = None
            break
        filled &= agg['headline']['cand_mae'] <= agg['headline']['base_mae']
        if not core_exempt:
            filled &= agg['core']['cand_mae'] <= agg['core']['base_mae']
    checks = {'1_item_gain': bool(item_gain), '2_significance': significant, '3_stability': stable,
              '4_aggregate_not_worse': bool(aggregate), '5_real_time': real_time}
    checks['clears'] = all(checks.values())
    checks['significance_panel'] = sig_panel
    # Reported, not gated: requirement 4 with production's missing-item policy.
    checks['4_aggregate_not_worse_persistence_fill'] = None if filled is None else bool(filled)
    return checks


def _sha(paths):
    return {str(Path(p).relative_to(ROOT)): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in paths if Path(p).exists()}


def run(output=OUTPUT, panels=tuple(PANELS), n_boot=50, evidence=EVIDENCE, from_cache=False):
    output, evidence = Path(output), Path(evidence)
    output.mkdir(parents=True, exist_ok=True)
    frames, receipts = load_cached()
    unverified = sorted(k for k, v in receipts.items() if v.get('status') != 'verified')
    if unverified:
        raise ValueError(f'Unverified vintage caches: {unverified}')
    tsa_daily = load_tsa()
    if tsa_daily is None:
        raise FileNotFoundError(f'TSA daily throughput missing at {TSA_PATH}')
    base_config = load_config()
    targets = first_release_targets(frames)
    item_targets = item_target_tables(frames, base_config, targets)
    results = load_replay(output, panels) if from_cache else \
        replay(frames, base_config, targets, item_targets, panels, n_boot, output, tsa_daily)

    scores, aggregates, records, year_rows, agg_rows = {}, {}, [], [], []
    for name, cand in CANDIDATES.items():
        for panel in panels:
            base_rows, base_items, _ = results[('R0', panel)]
            _, cand_items, _ = results[(cand['run'], panel)]
            fitted_only = bool(cand.get('tsa')) and panel != 'production_frozen'
            both = paired_items(base_items, cand_items, cand['item'], fitted_only=fitted_only)
            s = item_scores(both)
            s['fitted_only'] = fitted_only
            if cand.get('tsa') and fitted_only:
                full = item_scores(paired_items(base_items, cand_items, cand['item']))
                s['all_rows_n'], s['all_rows_gain_pct'] = full.get('n'), full.get('gain_pct')
            scores[(name, panel)] = s
            records.append({'candidate': name, 'item': cand['item'], 'panel': panel,
                            'primary': bool(cand.get('primary')), 'check_of': cand.get('check_of'),
                            **{k: v for k, v in s.items() if k != 'years'}})
            year_rows += [{'candidate': name, 'panel': panel, **y} for y in s.get('years', [])]
            agg = aggregate_scores(base_rows, base_items, cand_items, cand['item'], base_config, targets)
            aggregates[(name, panel)] = agg
            filled = aggregate_scores(base_rows, base_items, persistence_filled(cand_items, cand['item']),
                                      cand['item'], base_config, targets)
            aggregates[(name, panel, 'persistence_fill')] = filled
            for policy, table in (('renormalize', agg), ('persistence_fill', filled)):
                for series, a in table.items():
                    agg_rows.append({'candidate': name, 'panel': panel, 'series': series,
                                     'missing_item_policy': policy, **a})
    decisions = {name: decide(name, cand, scores, aggregates, significance_panel(name, cand, panels))
                 for name, cand in CANDIDATES.items() if cand.get('primary')}
    for name, note in REAL_TIME.items():
        decisions[name]['real_time_note'] = note

    item_table = pd.DataFrame(records)
    year_table = pd.DataFrame(year_rows)
    agg_table = pd.DataFrame(agg_rows)
    for frame, fname in ((item_table, 'item_scores.csv'), (year_table, 'item_years.csv'),
                         (agg_table, 'aggregate_scores.csv')):
        frame.to_csv(output / fname, index=False)
    sources = [Path(__file__), ROOT / 'src/inflation/backtest/release_causal_probability.py',
               ROOT / 'src/inflation/config/cpi_items.yaml', TSA_PATH]
    report = {'decisions': decisions,
              'panels': {p: {k: str(v) for k, v in PANELS[p].items()} for p in panels},
              'skipped': {f'{r}/{p}': results[(r, p)][2]['skipped'] for (r, p) in results},
              'baseline': {p: baseline_scores(results[('R0', p)][0], targets) for p in panels},
              'vintage_receipts_sha256': {k: v.get('sha256') for k, v in sorted(receipts.items())},
              'tsa': {'first_day': str(tsa_daily.index.min().date()), 'last_day': str(tsa_daily.index.max().date())},
              'input_sha256': _sha(sources)}
    (output / 'report.json').write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    evidence.mkdir(parents=True, exist_ok=True)
    for fname in ('item_scores.csv', 'item_years.csv', 'aggregate_scores.csv', 'report.json'):
        (evidence / fname).write_bytes((output / fname).read_bytes())
    return report, item_table, agg_table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--panels', nargs='*', default=list(PANELS))
    parser.add_argument('--n-boot', type=int, default=50)
    parser.add_argument('--from-cache', action='store_true', help='rescore cached replay CSVs')
    args = parser.parse_args()
    report, items, aggs = run(panels=tuple(args.panels), n_boot=args.n_boot, from_cache=args.from_cache)
    print(json.dumps(report['decisions'], indent=1, default=str))
    cols = ['candidate', 'panel', 'n', 'base_mae', 'cand_mae', 'gain_pct', 'dm_p_abs', 'block_boot_p_abs',
            'half1_gain_pp', 'half2_gain_pp', 'years_improved', 'years_eligible']
    print(items[cols].round(4).to_string(index=False))
