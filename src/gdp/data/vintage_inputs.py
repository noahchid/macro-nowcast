"""GDP input snapshots from dated ALFRED releases, never revised-cache fallback.

Legacy aliases intentionally match production (e.g. NEWORDER is called
cap_goods_shipments). Quarterly real levels are converted to QoQ SAAR *after*
vintage selection; inventory/net-export contributions are already annual pp.
Date-only policy excludes same-day releases. ALFRED availability is not an
intraday publisher archive; missing archival coverage remains missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT
from gdp.data.vintage_cache import load_releases
from gdp.data.transforms import SKIP_TRANSFORM, DERIVED_SUFFIXES, build_bridge_quarterly
from gdp.nowcast.hf_adjust import build_hf_quarterly

CACHE_DIR = ROOT / 'results/backtest/gdp_vintages/input_cache'
LEVEL_SERIES = {
    'gdp_growth': 'GDPC1',
    'pce_goods_growth': 'DGDSRX1Q020SBEA',
    'pce_services_growth': 'PCESVC96',
    'nonres_fixed_investment_growth': 'PNFIC1',
    'residential_investment_growth': 'PRFIC1',
    'government_growth': 'GCEC1',
}
CONTRIBUTION_SERIES = {
    'net_exports_growth': 'A019RY2Q224SBEA',
    'inventories_growth': 'A014RY2Q224SBEA',
}


from shared.vintage import PaginatedALFRED, normalize_releases


def source_mapping(config, daily_config):
    """Explicit alias mapping, including configured release fallback predictors."""
    mapping = {'monthly': {}, 'quarterly': dict(LEVEL_SERIES, **CONTRIBUTION_SERIES), 'daily': {}}
    uncovered = []
    def add(group, alias, sid):
        old = mapping[group].get(alias)
        if old is not None and old != sid:
            raise ValueError(f'Conflicting FRED identities for {group}/{alias}')
        mapping[group][alias] = sid
    for key, comp in config.get('components', {}).items():
        model = comp.get('model', {})
        for pred in model.get('predictors', []) + model.get('release_fallback_predictors', []):
            name = pred.get('name', '')
            if pred.get('fred_id') and not name.startswith('_'):
                add('monthly', name, pred['fred_id'])
            elif name and not name.startswith('_') and pred.get('source') != 'quarterly_release':
                uncovered.append({'group': 'monthly', 'alias': name, 'component': key, 'reason': 'no_fred_id'})
    for name, spec in config.get('additional_fred_series', {}).items():
        if spec.get('id'):
            add('monthly', name, spec['id'])
        else:
            uncovered.append({'group': 'monthly', 'alias': name, 'reason': 'no_fred_id'})
    for section in ('daily_fred', 'weekly_fred'):
        for name, spec in daily_config.get(section, {}).items():
            if spec.get('id'):
                add('daily', name, spec['id'])
            else:
                uncovered.append({'group': 'daily', 'alias': name, 'reason': 'no_fred_id'})
    return mapping, uncovered



def select_vintage(frame, cutoff, value_policy='asof'):
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert('America/New_York').tz_localize(None)
    cutoff = cutoff.normalize()
    if value_policy not in ('asof', 'latest_on_available_dates'):
        raise ValueError('Unknown vintage value policy')
    eligible = frame[(frame.realtime_start < cutoff) & (frame.date < cutoff)]
    selected = eligible.drop_duplicates('date', keep='last').set_index('date')
    if value_policy == 'latest_on_available_dates':
        latest = frame.drop_duplicates('date', keep='last').set_index('date').value
        selected = selected.copy()
        # A withdrawn/missing as-of observation must not become available.
        selected['value'] = latest.reindex(selected.index).where(selected.value.notna())
    return selected


class GDPVintageInputs:
    def __init__(self, config=None, daily_config=None, cache_dir=CACHE_DIR, frames=None):
        self.config = config if config is not None else yaml.safe_load((ROOT/'src/gdp/config/gdp_components.yaml').read_text())
        self.daily_config = daily_config if daily_config is not None else yaml.safe_load((ROOT/'src/gdp/config/daily_sources.yaml').read_text())
        self.cache_dir = Path(cache_dir)
        self.mapping, self.uncovered = source_mapping(self.config, self.daily_config)
        self.frames = {sid: normalize_releases(f) for sid, f in (frames or {}).items()}
        self.errors = {}
        for sid in self.series_ids:
            path = self.cache_dir/f'{sid}.csv'
            if sid not in self.frames and path.exists():
                try:
                    manifest = json.loads(path.with_suffix('.manifest.json').read_text())
                    if not manifest.get('pagination_complete') or not manifest.get('missing_values_preserved'):
                        raise ValueError('Cache completeness unverified; fetch refresh required')
                    if manifest.get('series_id') != sid or manifest.get('observation_start', '9999') > '2004-01-01':
                        raise ValueError('Cache source identity/history range mismatch')
                    if manifest.get('sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
                        raise ValueError('Cache hash mismatch')
                    self.frames[sid] = normalize_releases(pd.read_csv(path))
                except Exception as exc:
                    self.errors[sid] = type(exc).__name__

    @property
    def series_ids(self):
        return sorted({sid for group in self.mapping.values() for sid in group.values()})

    def fetch(self, refresh=False, fred=None):
        """Populate isolated cache; failures are reported without substituting values."""
        fred = fred or PaginatedALFRED()
        for sid in self.series_ids:
            if sid in self.frames and not refresh:
                continue
            try:
                self.frames[sid] = normalize_releases(load_releases(sid, self.cache_dir,
                    refresh=refresh or sid in self.errors, fred=fred))
                self.errors.pop(sid, None)
                print(f'{sid}: {len(self.frames[sid])} release rows', flush=True)
            except Exception as exc:
                # Exception URLs may include API keys. Persist only the class.
                self.errors[sid] = type(exc).__name__
                self.frames.pop(sid, None)
                print(f'{sid}: unavailable ({type(exc).__name__})', flush=True)
        return self.coverage()

    def coverage(self):
        rows = []
        for group, aliases in self.mapping.items():
            for alias, sid in aliases.items():
                frame = self.frames.get(sid)
                path = self.cache_dir/f'{sid}.csv'
                row = {'group': group, 'alias': alias, 'series_id': sid,
                       'source_url': f'https://fred.stlouisfed.org/series/{sid}',
                       'status': 'loaded' if frame is not None else 'missing',
                       'units_policy': 'qoq_saar_from_real_levels' if alias in LEVEL_SERIES else 'annual_pp_contribution' if alias in CONTRIBUTION_SERIES else 'configured_raw_units',
                       'cache_sha256': hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}
                manifest_path = path.with_suffix('.manifest.json')
                if manifest_path.exists():
                    manifest = json.loads(manifest_path.read_text())
                    for field in ('pagination_complete', 'api_pages', 'observation_start',
                                  'realtime_start', 'realtime_end', 'unavailable_realtime_ranges'):
                        row[field] = manifest.get(field)
                if frame is not None and len(frame):
                    row.update(rows=len(frame), first_vintage=str(frame.realtime_start.min().date()),
                               last_vintage=str(frame.realtime_start.max().date()),
                               first_observation=str(frame.date.min().date()), last_observation=str(frame.date.max().date()))
                if sid in self.errors:
                    row['error_type'] = self.errors[sid]
                rows.append(row)
        return {'sources': rows, 'uncovered': self.uncovered,
                'release_policy': 'strict_before_cutoff_date', 'revised_fallback': False}

    def snapshot(self, cutoff, value_policy='asof'):
        """Return transformed monthly, quarterly targets, raw HF, and source audit."""
        cutoff = pd.Timestamp(cutoff)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert('America/New_York').tz_localize(None)
        cutoff = cutoff.normalize()
        start = pd.Timestamp(self.config.get('meta', {}).get('observation_start', '2005-01-01'))
        # Keep one full year before model start for changes and HF transforms.
        history_start = min(start-pd.DateOffset(years=1), pd.Timestamp(self.daily_config.get('meta', {}).get('history_start', start)))
        selected = {sid: select_vintage(f, cutoff, value_policy) for sid, f in self.frames.items()}
        groups, audit = {}, []
        for group, aliases in self.mapping.items():
            values = {}
            for alias, sid in aliases.items():
                chosen = selected.get(sid)
                s = chosen.value.copy() if chosen is not None else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
                s = s.loc[history_start:]
                row = {'group': group, 'alias': alias, 'series_id': sid,
                       'status': 'available' if s.notna().any() else 'no_available_vintage',
                       'observations': int(s.notna().sum()),
                       'latest_observation': str(s.dropna().index.max().date()) if s.notna().any() else None,
                       'latest_release_used': str(chosen.realtime_start.max().date()) if chosen is not None and len(chosen) else None}
                audit.append(row)
                if group == 'monthly' and len(s):
                    if sid == 'FGEXPND':
                        row['native_frequency'] = 'quarterly'
                        row['expansion_policy'] = 'native_qoq_then_repeated_within_released_reference_quarter'
                    s = s.resample('MS').last()
                elif group == 'quarterly' and len(s):
                    s = s.resample('QS').last()
                    if alias in LEVEL_SERIES:
                        s = ((s/s.shift(1))**4-1)*100
                values[alias] = s
            frame = pd.DataFrame(values).sort_index()
            frame.index.name = 'date'
            groups[group] = frame
        monthly = groups['monthly']
        # Calendar alignment and no implicit forward-fill across unpublished gaps.
        if len(monthly):
            monthly = monthly.asfreq('MS')
        from gdp.data.fred_fetcher import prepare_gdp_inputs
        monthly = prepare_gdp_inputs(monthly, self.config, monthly_fill_method=None)
        monthly = monthly.loc[(monthly.index >= start) & (monthly.index < cutoff)]
        quarterly = groups['quarterly'].loc[start:]
        daily = groups['daily']
        return monthly, quarterly, daily, {'cutoff': str(cutoff.date()), 'value_policy': value_policy,
            'provenance': 'alfred_vintage_inputs' if value_policy == 'asof' else 'revised_values_on_vintage_available_dates',
            'release_policy': 'strict_before_cutoff_date', 'sources': audit, 'uncovered': self.uncovered,
            'monthly_transform_policy': 'calendar_pct_change_no_fill',
            'quarterly_target_policy': 'qoq_saar_real_levels_and_direct_annual_pp_contributions'}

    def derived_snapshot(self, cutoff, value_policy='asof'):
        """Convenience bridge/HF transforms using only the selected snapshot."""
        monthly, quarterly, daily, audit = self.snapshot(cutoff, value_policy)
        return build_bridge_quarterly(monthly).join(quarterly), build_hf_quarterly(daily, self.daily_config), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=CACHE_DIR)
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    provider = GDPVintageInputs(cache_dir=args.cache_dir)
    coverage = provider.fetch(refresh=args.refresh) if args.fetch else provider.coverage()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    (args.cache_dir.parent/'input_coverage.json').write_text(json.dumps(coverage, indent=2))


if __name__ == '__main__':
    main()
