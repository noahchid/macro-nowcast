"""Research-only publication-dated CPI index reconstruction; no production writes.

Run with --fetch once, then without arguments to replay saved inputs.
"""
import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

from inflation.backtest.basket_validation import CANDIDATE
from inflation.models.model_registry import build_item_configs, load_config
from shared.paths import ROOT

OUTPUT = ROOT / 'results/backtest/inflation_index_v1'
LABELS = {
    'goods': 'Commodities less food and energy commodities',
    'services': 'Services less energy services', 'shelter': 'Shelter',
    'transport': 'Transportation services', 'food_home': 'Food at home',
    'food_away': 'Food away from home', 'energy': 'Energy',
    'oer': "Owners' equivalent rent of residences", 'rent': 'Rent of primary residence',
    'medical_services': 'Medical care services', 'airfares': 'Airline fares',
    'education_comm': 'Tuition, other school fees, and childcare',
    'recreation_services': 'Club ', 'used_vehicles': 'Used cars and trucks',
    'new_vehicles': 'New vehicles', 'apparel': 'Apparel',
}
RELEASES = {2013:'02212013', 2014:'02202014', 2015:'02262015', 2016:'02192016',
            2017:'02152017', 2018:'02142018', 2019:'02132019', 2020:'02132020',
            2021:'02102021', 2022:'02102022', 2023:'02142023', 2024:'02132024',
            2025:'02122025', 2026:'02132026'}


def catalog():
    """Extract only three-decimal RI cells, never the one-decimal Table A changes."""
    releases = []
    for year, stamp in RELEASES.items():
        path = OUTPUT / 'weight_sources' / f'{year}.txt'
        raw = path.read_text()
        weights, evidence = {}, {}
        for key, label in LABELS.items():
            found = []
            for line in raw.splitlines():
                match = re.match(r'L\d+: (.*?)\s+\|\s+(\d+\.\d{3})\s+\|', line)
                if match:
                    name = re.sub(r'\(.*?\)', '', match[1]).strip()
                    if name == label or (key == 'airfares' and name == 'Airline fare') or (key == 'recreation_services' and name.startswith(label)):
                        found.append((float(match[2])/100, line))
            values = {v for v, _ in found}
            if len(values) != 1:
                raise ValueError(f'Ambiguous/missing CPI-U weight: {year} {key}: {values}')
            weights[key] = found[0][0]
            evidence[key] = found[0][1]
        # Published cells are rounded to .001 percentage point.
        if abs(sum(weights[k] for k in ['goods','services','food_home','food_away','energy'])-1) > 0.00003:
            raise ValueError(f'Top-level weight mismatch in {year}')
        published = pd.Timestamp(datetime.strptime(stamp, '%m%d%Y')).tz_localize('America/New_York') + pd.Timedelta(hours=8, minutes=30)
        expected_date = f"{published.strftime('%B')} {published.day}, {published.year}"
        publication_lines = [line for line in raw.splitlines() if '8:30' in line and re.sub(r'\s+', '', expected_date) in re.sub(r'\s+', '', line)]
        if not publication_lines:
            raise ValueError(f'Missing publication timestamp evidence: {year}')
        releases.append(dict(publication_evidence=publication_lines[0], effective=f'{year}-01-01', base=f'{year-1}-12-01',
                             available_at=published.isoformat(), weights=weights,
                             source_url=f'https://www.bls.gov/news.release/archives/cpi_{stamp}.htm',
                             source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), evidence=evidence))
    return releases


def select_release(releases, month, asof):
    """Effective date and verified publication timestamp must both be satisfied."""
    month, asof = pd.Timestamp(month), pd.Timestamp(asof)
    if asof.tzinfo is None:
        raise ValueError('asof must include a timezone')
    eligible = [r for r in releases if pd.Timestamp(r['effective']) <= month
                and pd.Timestamp(r['available_at']) <= asof]
    if not eligible:
        raise ValueError('No published weights available')
    return max(eligible, key=lambda r: (r['effective'], r['available_at']))


def positive(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Missing, nonfinite, or nonpositive index mass')
    return values


def partition_masses(levels, release, config):
    """Price-updated masses; residuals subtract index masses, not YoY rates.

    levels must include the release's December reference month. No filling or
    extrapolation: missing observations invalidate reconstruction.
    """
    base = pd.Timestamp(release['base'])
    weights = release['weights'].copy()
    masses = pd.DataFrame(index=levels.index)
    for key, weight in weights.items():
        positive([weight, levels.loc[base, key]])
        masses[key] = weight * levels[key] / levels.loc[base, key]
    for node, spec in config['partitions'].items():
        residual = spec.get('residual')
        if not residual:
            continue
        named = [k for k in spec['children'] if k != residual]
        weights[residual] = weights[node] - sum(weights[k] for k in named)
        positive([weights[residual]])
        masses[residual] = masses[node] - masses[named].sum(axis=1, min_count=len(named))
    return masses, weights


def link_ratio(current, previous, keys):
    """Complete-basket ratio: never silently renormalize missing components."""
    return positive(current[keys]).sum() / positive(previous[keys]).sum()


def fetch():
    load_dotenv(ROOT / '.env')
    config = load_config(CANDIDATE)
    ids = {k: v.fred_id for k, v in build_item_configs(config).items() if v.fred_id != 'residual'}
    ids.update(goods='CUSR0000SACL1E', services='CUSR0000SASLE', shelter='CUSR0000SAH1',
               transport='CUSR0000SAS4', headline='CPIAUCSL', core='CPILFESL')
    ids.update(legacy_education='CUSR0000SAE1', legacy_apparel='CUSR0000SAA1')
    special = {'CPIAUCSL':'CPIAUCNS', 'CPILFESL':'CPILFENS', 'CPIENGSL':'CPIENGNS', 'CPIAPPSL':'CPIAPPNS'}
    tasks = [(mode, key, sid if mode == 'sa' else special.get(sid, sid.replace('CUSR','CUUR')))
             for mode in ['sa','nsa'] for key, sid in ids.items()]
    start = datetime.now(timezone.utc).isoformat()
    def get(task):
        mode, key, sid = task
        fred = Fred(api_key=os.environ['FRED_API_KEY'])
        try:
            info = fred.get_series_info(sid)
            data = fred.get_series(sid, observation_start='2012-12-01')
        except Exception:
            raise RuntimeError(f'FRED fetch failed for {sid}') from None
        expected = 'Seasonally Adjusted' if mode == 'sa' else 'Not Seasonally Adjusted'
        if info.frequency != 'Monthly' or info.seasonal_adjustment != expected:
            raise ValueError(f'Unexpected metadata for {sid}')
        return mode, key, data, dict(series_id=sid, column=key, mode=mode, title=info.title,
                                    seasonal_adjustment=info.seasonal_adjustment,
                                    url=f'https://fred.stlouisfed.org/series/{sid}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(get, tasks))
    receipt = dict(retrieval_started_at=start, retrieval_finished_at=datetime.now(timezone.utc).isoformat(),
                   vintage='Latest revised FRED observations; common retrieval batch, not release vintages',
                   series=[r[3] for r in results], files={})
    for mode in ['sa','nsa']:
        frame = pd.DataFrame({k:s for m,k,s,_ in results if m == mode}).asfreq('MS')
        frame.index.name = 'date'
        path = OUTPUT / f'{mode}_levels.csv'
        frame.to_csv(path)
        receipt['files'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUTPUT / 'levels_manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')


def reconstruct(levels, releases, config, asof):
    """Chain monthly links, switching bases only to weights known at asof.

    Retrospective reconstruction is NOT a historical forecast. Caller must
    supply origin-limited observations for forecasting, including their vintages.
    """
    leaves = list(build_item_configs(config))
    core = [k for k,v in build_item_configs(config).items() if v.group not in {'food','energy'}]
    anchor = levels.index[0]
    chains = pd.DataFrame(index=levels.index, columns=['headline','core',*leaves], dtype=float)
    chains.loc[anchor] = 100.
    rows, cache = [], {}
    for month in levels.index[1:]:
        release = select_release(releases, month, asof)
        key = release['effective']
        if key not in cache:
            cache[key] = partition_masses(levels, release, config)
        masses, weights = cache[key]
        base = pd.Timestamp(release['base'])
        row = dict(date=month, weight_effective=key, weight_available_at=release['available_at'])
        for target, keys in [('headline', leaves), ('core', core), *[(k,[k]) for k in leaves]]:
            try:
                factor = link_ratio(masses.loc[month], masses.loc[base], keys)
            except ValueError:
                factor = np.nan
            chains.loc[month, target] = chains.loc[base, target] * factor
            row[target+'_index'] = chains.loc[month, target]
        row['minimum_residual_mass'] = masses.loc[month, [s['residual'] for s in config['partitions'].values() if 'residual' in s]].min(skipna=False)
        rows.append(row)
    result = pd.DataFrame(rows).set_index('date').reindex(levels.index)
    for column in chains:
        result[column+'_index'] = chains[column]
    # Include December reference anchor for first available 12-month change.
    for target in ['headline','core',*leaves]:
        chain = chains[target].asfreq('MS')
        result[target] = chain.pct_change(12, fill_method=None)*100
        if target in ['headline','core']:
            result['actual_'+target] = levels[target].pct_change(12, fill_method=None)*100
    return result


def run():
    config, releases = load_config(CANDIDATE), catalog()
    (OUTPUT/'weight_catalog.json').write_text(json.dumps(releases, indent=2)+'\n')
    receipt = json.loads((OUTPUT/'levels_manifest.json').read_text())
    rows, diagnostics = [], {}
    for mode in ['sa','nsa']:
        path = OUTPUT/f'{mode}_levels.csv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['files'][path.name]:
            raise ValueError('CPI input checksum mismatch')
        levels = pd.read_csv(path, index_col='date', parse_dates=True).asfreq('MS')
        frame = reconstruct(levels, releases, config, pd.Timestamp(receipt['retrieval_finished_at']))
        # Fixed-weight YoY control on identical sources and identical parent basket.
        fixed = next(r['weights'] for r in releases if r['base'] == '2024-12-01')
        for target, keys in [('headline',['goods','services','food_home','food_away','energy']), ('core',['goods','services'])]:
            rates = levels[keys].pct_change(12, fill_method=None)*100
            frame['fixed_'+target] = rates.mul(pd.Series({k:fixed[k] for k in keys})).sum(axis=1, min_count=len(keys))/sum(fixed[k] for k in keys)
        diagnostics[mode] = dict(minimum_residual_mass=float(frame.minimum_residual_mass.min()),
                                 nonpositive_residual_months=int(frame.minimum_residual_mass.le(0).sum()),
                                 missing_reconstruction_dates=[str(d.date()) for d in frame.index[frame.headline_index.isna()]])
        frame.to_csv(OUTPUT/f'{mode}_reconstruction.csv')
        for window, start in [('all','2013-12-01'),('since2023','2023-01-01')]:
            for target in ['headline','core']:
                data = frame.loc[start:, [target,'fixed_'+target,'actual_'+target]].dropna()
                for policy, column in [('dated_index',target),('fixed_2024_yoy','fixed_'+target)]:
                    errors = data[column]-data['actual_'+target]
                    rows.append(dict(mode=mode,window=window,target=target,policy=policy,n=len(errors),
                                     mae=errors.abs().mean(),bias=errors.mean(),max_abs=errors.abs().max()))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT/'reconstruction_summary.csv', index=False)
    report = dict(research_only=True, production_promoted=False, weight_years=list(RELEASES),
                  summary=rows, diagnostics=diagnostics, limitations=[
                      'RI cells are rounded. Residual identities are constructed; headline/core references are independent.',
                      'Seasonally adjusted components need not aggregate like unadjusted components.',
                      'Same retrieval batch removes mixed retrieval dates, not historical revision leakage.',
                      '2010-2012 excluded: incomplete detail and a corrected 2012 release need separate source validation.',
                      'Forecast, interval, probability and daily vintage gates remain required before promotion.'],
                  hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [CANDIDATE, ROOT/'src/inflation/backtest/index_basket_validation.py',
                                    OUTPUT/'weight_catalog.json', OUTPUT/'levels_manifest.json']})
    (OUTPUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.fetch:
        fetch()
    run()
