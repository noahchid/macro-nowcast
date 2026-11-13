"""Monthly production refresh of the unemployment adjustment state."""
import hashlib

import pandas as pd
import pytest

from labor.backtest import unemployment_bias as ub
from shared.vintage import read_cache, write_cache

# Synthetic caches carry no ALFRED audit receipt.
pytestmark = pytest.mark.filterwarnings('ignore:Vintage cache')


def _frame(prints):
    """prints: {observation month: (release date, value)}."""
    return pd.DataFrame([{'date': pd.Timestamp(d), 'realtime_start': pd.Timestamp(r), 'value': v}
                         for d, (r, v) in prints.items()])


BASE = {'2026-07-01': ('2026-08-07', 4.1), '2026-08-01': ('2026-09-04', 4.1)}


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(ub, 'replay_series_ids', lambda: ['UNRATE'])
    originals, stage = tmp_path / 'fed_vintages', tmp_path / 'stage'
    write_cache(_frame(BASE), originals / 'UNRATE.parquet', 'UNRATE')
    return originals, stage


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetcher(prints):
    def fetch(sid, path):
        return write_cache(_frame(prints), path, sid)
    return fetch


def test_extending_pull_replaces_stage_and_never_touches_originals(folders):
    originals, stage = folders
    before = _digest(originals / 'UNRATE.parquet')
    newer = {**BASE, '2026-10-01': ('2026-11-06', 4.2)}
    notes = ub.stage_vintages('2026-11-13', stage, originals, fetch=_fetcher(newer))
    assert notes == []
    staged = read_cache(stage / 'UNRATE.parquet', 'UNRATE')
    assert pd.Timestamp('2026-10-01') in set(staged.date)
    assert _digest(originals / 'UNRATE.parquet') == before


def test_pull_that_rewrites_a_first_print_is_rejected(folders):
    originals, stage = folders
    rewritten = {**BASE, '2026-08-01': ('2026-09-04', 4.3), '2026-10-01': ('2026-11-06', 4.2)}
    notes = ub.stage_vintages('2026-11-13', stage, originals, fetch=_fetcher(rewritten))
    assert len(notes) == 1 and 'changed 1' in notes[0]
    staged = read_cache(stage / 'UNRATE.parquet', 'UNRATE')
    assert set(staged.date) == {pd.Timestamp(d) for d in BASE}


def test_pull_that_drops_history_is_rejected(folders):
    originals, stage = folders
    notes = ub.stage_vintages('2026-11-13', stage, originals,
                              fetch=_fetcher({'2026-08-01': ('2026-09-04', 4.1)}))
    assert len(notes) == 1 and 'lost 1' in notes[0]
    assert len(read_cache(stage / 'UNRATE.parquet', 'UNRATE')) == 2


def test_failed_fetch_keeps_previous_stage(folders):
    originals, stage = folders
    newer = {**BASE, '2026-10-01': ('2026-11-06', 4.2)}
    ub.stage_vintages('2026-11-13', stage, originals, fetch=_fetcher(newer))

    def broken(sid, path):
        raise RuntimeError('FRED down')
    notes = ub.stage_vintages('2026-12-13', stage, originals, fetch=broken)
    assert len(notes) == 1 and 'failed' in notes[0]
    assert pd.Timestamp('2026-10-01') in set(read_cache(stage / 'UNRATE.parquet', 'UNRATE').date)


def test_refresh_writes_state_only_when_gate_still_selects_c(tmp_path, monkeypatch):
    monkeypatch.setattr(ub, 'stage_vintages', lambda *a, **k: [])
    (tmp_path / 'manifest.json').write_text('{}')
    written = []
    monkeypatch.setattr(ub, 'write_production_state', lambda pred, sha: written.append(sha) or {
        'weight': 0.1, 'receipts': [{'target_period': '2026-10'}], 'built_from': {'error_store_rows': 124}})

    monkeypatch.setattr(ub, 'run', lambda **k: (None, None, None, {'selected': 'A'}))
    out = ub.refresh_production('2026-11-13', output=tmp_path)
    assert out == {'updated': False, 'selected': 'A', 'notes': []} and written == []

    monkeypatch.setattr(ub, 'run', lambda **k: (None, None, None, {'selected': 'C'}))
    out = ub.refresh_production('2026-11-13', output=tmp_path)
    assert out['updated'] and out['receipts_through'] == '2026-10' and len(written) == 1
