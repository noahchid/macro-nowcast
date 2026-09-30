"""Item 33: staged refresh of legacy (receipt-less) vintage caches.

Stage: re-fetch every legacy cache into an isolated folder with the shared
bounded/paginated client (hash-bound receipts). Compare: within the original's
release window, report events the refresh lost, events the original omitted,
value conflicts on shared (observation, release) keys and resulting first-release
label changes. Nothing here replaces an original cache; `apply` does that only
for caches whose comparison validates, after snapshotting the original bytes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from shared.paths import ROOT
from shared.vintage import PaginatedALFRED, cache_receipt, normalize_releases, read_cache, write_cache

INVENTORY = ROOT / 'results/backtest/vintage_contract_audit/inventory.json'
STAGE = ROOT / 'data/processed/vintage_refresh'
REPORT = ROOT / 'results/backtest/vintage_refresh'
# Original retrieval bounds per folder (fed.data.fetch_vintages, gdp.data.vintage_cache).
BOUNDS = {'fed_vintages': ('2002-01-01', '2002-01-01'), 'input_cache': ('2002-01-01', '2002-01-01'),
          'gdp_vintages': ('1776-07-04', '1776-07-04')}
VALIDATED = ('identical_within_window', 'original_incomplete', 'original_later_availability')


def legacy_paths(inventory=INVENTORY):
    caches = json.loads(Path(inventory).read_text())['caches']
    return [ROOT / c['path'] for c in caches if c['status'] == 'legacy_unverified']


def first_release(frame):
    finite = frame.dropna(subset=['value']).sort_values(['date', 'realtime_start'])
    return finite.groupby('date').value.first()


def compact(frame):
    """Drop restatements that repeat the previous value for the same observation.

    Archives differ in whether an unchanged value is re-recorded at later releases
    (and range splitting can add boundary rows). Those rows never change an as-of
    lookup, so comparisons use the compacted change events. A value restated after
    a missing (withdrawn) release is a real change and is kept.
    """
    frame = frame.sort_values(['date', 'realtime_start'])
    previous = frame.groupby('date').value.shift()
    repeat = (frame.value == previous) | (frame.value.isna() & previous.isna() & frame.date.duplicated())
    return frame[~repeat].reset_index(drop=True)


def _key_diff(original, inside, detail=False):
    keys = ['date', 'realtime_start']
    merged = original.merge(inside, on=keys, how='outer', suffixes=('_orig', '_new'), indicator=True)
    both = merged[merged._merge == 'both']
    same = (both.value_orig == both.value_new) | (both.value_orig.isna() & both.value_new.isna())
    counts = int((merged._merge == 'left_only').sum()), int((merged._merge == 'right_only').sum()), int((~same).sum())
    return (counts, merged) if detail else counts


def _earlier_availability(merged):
    """Lost events whose same value appears in the refresh at an earlier release date."""
    lost = merged[merged._merge == 'left_only'][['date', 'realtime_start', 'value_orig']]
    added = merged[merged._merge == 'right_only'][['date', 'realtime_start', 'value_new']]
    pairs = lost.merge(added, on='date', suffixes=('_lost', '_added'))
    pairs = pairs[(pairs.value_orig == pairs.value_new) & (pairs.realtime_start_added < pairs.realtime_start_lost)]
    return pairs.drop_duplicates(['date', 'realtime_start_lost'])


def compare(original, refreshed):
    """Compare two release-event frames within the original's release window."""
    original, refreshed = normalize_releases(original), normalize_releases(refreshed)
    window = original.realtime_start.max()
    inside = refreshed[refreshed.realtime_start <= window]
    raw_lost, raw_omitted, _ = _key_diff(original, inside)
    (lost, omitted, conflicts), merged = _key_diff(compact(original), compact(inside), detail=True)
    earlier = _earlier_availability(merged) if lost else merged.iloc[:0]
    keys = ['date', 'realtime_start']
    labels_old, labels_new = first_release(original), first_release(inside)
    common = labels_old.index.union(labels_new.index)
    old, new = labels_old.reindex(common), labels_new.reindex(common)
    label_changes = int((~((old == new) | (old.isna() & new.isna()))).sum())
    if conflicts or (lost and len(earlier) < lost):
        status = 'conflict'
    elif lost:
        status = 'original_later_availability'
    elif omitted:
        status = 'original_incomplete'
    else:
        status = 'identical_within_window'
    return dict(status=status, original_events=len(original), window_end=str(window.date()),
                raw_lost_events=raw_lost, raw_omitted_by_original=raw_omitted,
                lost_events=lost, omitted_by_original=omitted, value_conflicts=conflicts,
                first_release_changes=label_changes, earlier_availability=int(len(earlier)),
                extension_events=int((refreshed.realtime_start > window).sum()))


def stage_one(path, stage_dir=STAGE, end=None, client_factory=PaginatedALFRED):
    path = Path(path)
    series_id = path.stem
    start, realtime = BOUNDS[path.parent.name]
    target = Path(stage_dir) / path.parent.name / path.name
    client = client_factory(observation_start=start, realtime_start=realtime, end=end)
    frame = client.get_series_all_releases(series_id)
    return write_cache(frame, target, series_id, client.last_audit), target


def run(end, stage_dir=STAGE, report_dir=REPORT, refetch=True):
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in legacy_paths():
        row = {'path': str(path.relative_to(ROOT)), 'series_id': path.stem,
               'original_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        try:
            if refetch:
                refreshed, target = stage_one(path, stage_dir, end)
            else:
                target = Path(stage_dir) / path.parent.name / path.name
                refreshed = read_cache(target, path.stem)
            row.update(compare(read_cache(path, path.stem), refreshed))
            row['staged'] = str(target.relative_to(ROOT))
            row['staged_receipt'] = cache_receipt(target, path.stem).get('status')
        except Exception as exc:  # one failed series must not hide the others
            row.update(status='fetch_failed', error=f'{type(exc).__name__}: {exc}')
        print(row['series_id'], row['status'], {k: row.get(k) for k in
              ('lost_events', 'omitted_by_original', 'value_conflicts', 'first_release_changes', 'extension_events')})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(report_dir / 'comparison.csv', index=False)
    (report_dir / 'comparison.json').write_text(json.dumps({'end': end, 'caches': rows}, indent=2, default=str))
    return table


def apply(report_dir=REPORT, snapshot_dir=None, root=ROOT):
    """Replace validated originals with staged caches, snapshotting original bytes first."""
    root = Path(root)
    report = json.loads((Path(report_dir) / 'comparison.json').read_text())
    snapshot_dir = Path(snapshot_dir or STAGE / 'originals')
    replaced = []
    for row in report['caches']:
        if row.get('status') not in VALIDATED or row.get('staged_receipt') != 'verified':
            continue
        original, staged = root / row['path'], root / row['staged']
        if hashlib.sha256(original.read_bytes()).hexdigest() != row['original_sha256']:
            raise ValueError(f"{row['path']} changed since comparison; rerun the stage")
        keep = snapshot_dir / row['path']
        keep.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, keep)
        shutil.copy2(staged.with_suffix('.manifest.json'), original.with_suffix('.manifest.json'))
        shutil.copy2(staged, original)
        if cache_receipt(original, original.stem).get('status') != 'verified':
            shutil.copy2(keep, original)
            original.with_suffix('.manifest.json').unlink(missing_ok=True)
            raise ValueError(f"{row['path']} did not verify after replacement; original restored")
        replaced.append(row['path'])
    return replaced


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--end', help='Realtime end for the staged refresh (YYYY-MM-DD)')
    parser.add_argument('--apply', action='store_true', help='Replace validated originals from the last stage')
    parser.add_argument('--compare-only', action='store_true', help='Re-compare existing staged caches without fetching')
    args = parser.parse_args()
    if args.apply:
        print('\n'.join(apply()) or 'Nothing replaced')
    else:
        run(args.end, refetch=not args.compare_only)
