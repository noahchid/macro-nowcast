import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from desk.records import (load_all, load_record, merge_preview, merge_review,
                          new_record, save_record)

ET = ZoneInfo('America/New_York')
AT = datetime(2026, 12, 10, 8, 30, tzinfo=ET)


def _rec():
    return new_record('cpi', 'cpi-2026-11', 'CPI · November 2026', '2026-11', AT)


def test_new_record_shape():
    assert _rec() == {'schema_version': 1, 'kind': 'cpi', 'event_id': 'cpi-2026-11',
                      'title': 'CPI · November 2026', 'reference': '2026-11',
                      'release_at': AT.isoformat(), 'preview': None, 'review': None}


def test_preview_frozen_after_release():
    r = merge_preview(_rec(), {'headline_mom': 0.28, 'snapshot': {'headline_mom': 0.28}}, AT - timedelta(hours=1))
    r = merge_preview(r, {'headline_mom': 0.99, 'snapshot': {'headline_mom': 0.99}}, AT + timedelta(minutes=1))
    assert r['preview']['headline_mom'] == 0.28
    assert len(r['preview_history']) == 1


def test_preview_history_one_entry_per_et_date_latest_wins():
    r = _rec()
    for days, hours, v in [(3, 9, 0.1), (3, 15, 0.2), (2, 9, 0.3)]:
        now = AT - timedelta(days=days) + timedelta(hours=hours - 8)
        r = merge_preview(r, {'snapshot': {'v': v}}, now)
    assert [h['v'] for h in r['preview_history']] == [0.2, 0.3]
    assert r['preview']['as_of'] == (AT - timedelta(days=2) + timedelta(hours=1)).isoformat()


def test_review_kept_once_complete_and_closed_after_7_days():
    r = _rec()
    assert merge_review(r, {'x': 1, 'pending': []}, AT - timedelta(minutes=1))['review'] is None
    r = merge_review(r, {'x': 1, 'pending': ['detail']}, AT + timedelta(hours=1))
    assert r['review']['pending'] == ['detail'] and 'updated_at' in r['review']
    r = merge_review(r, {'x': 2, 'pending': []}, AT + timedelta(hours=2))
    assert r['review']['x'] == 2
    r = merge_review(r, {'x': 3, 'pending': ['late']}, AT + timedelta(hours=3))
    assert r['review']['x'] == 2
    r2 = merge_review(_rec(), {'x': 1, 'pending': ['d']}, AT + timedelta(days=8))
    assert r2['review'] is None


def test_save_load_roundtrip_and_load_all_skips_bad_json(tmp_path):
    r = _rec()
    p = save_record(r, tmp_path)
    assert p == tmp_path / 'cpi' / 'cpi-2026-11.json'
    assert load_record('cpi', 'cpi-2026-11', tmp_path) == r
    assert load_record('cpi', 'nope', tmp_path) is None
    (tmp_path / 'cpi' / 'bad.json').write_text('{oops')
    assert load_all(tmp_path) == [r]
    assert not list(tmp_path.rglob('*.tmp'))


def test_save_rejects_nan(tmp_path):
    import pytest
    r = _rec() | {'preview': {'v': float('nan')}}
    with pytest.raises(ValueError):
        save_record(r, tmp_path)
    assert not list(tmp_path.rglob('*.json'))


def test_desk_records_are_private_paths():
    root = Path(__file__).resolve().parents[2]
    assert 'data/desk/*/*.json' in (root / 'scripts' / 'private_data_paths.txt').read_text()
