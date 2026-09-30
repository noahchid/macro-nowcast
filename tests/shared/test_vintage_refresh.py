"""#33: comparing a refreshed vintage archive with its legacy original."""
import numpy as np
import pandas as pd
from shared.vintage_refresh import compare


def frame(rows):
    return pd.DataFrame([{'date': pd.Timestamp(d), 'realtime_start': pd.Timestamp(r), 'value': v} for d, r, v in rows])


ORIGINAL = frame([('2020-01-01', '2020-02-07', 100.), ('2020-01-01', '2020-03-06', 101.),
                  ('2020-02-01', '2020-03-06', 102.)])


def test_identical_within_window_with_later_extension():
    refreshed = frame([('2020-01-01', '2020-02-07', 100.), ('2020-01-01', '2020-03-06', 101.),
                       ('2020-02-01', '2020-03-06', 102.), ('2020-03-01', '2020-04-03', 103.)])
    result = compare(ORIGINAL, refreshed)
    assert result['status'] == 'identical_within_window'
    assert result['extension_events'] == 1 and result['first_release_changes'] == 0


def test_events_the_original_omitted_are_reported_with_label_changes():
    refreshed = frame([('2020-01-01', '2020-02-05', 99.5), ('2020-01-01', '2020-02-07', 100.),
                       ('2020-01-01', '2020-03-06', 101.), ('2020-02-01', '2020-03-06', 102.)])
    result = compare(ORIGINAL, refreshed)
    assert result['status'] == 'original_incomplete'
    assert result['omitted_by_original'] == 1
    assert result['first_release_changes'] == 1   # January's first print was 99.5, not 100


def test_lost_events_and_value_conflicts_fail_validation():
    lost = frame([('2020-01-01', '2020-02-07', 100.), ('2020-02-01', '2020-03-06', 102.)])
    assert compare(ORIGINAL, lost)['status'] == 'conflict'
    assert compare(ORIGINAL, lost)['lost_events'] == 1
    changed = frame([('2020-01-01', '2020-02-07', 100.), ('2020-01-01', '2020-03-06', 999.),
                     ('2020-02-01', '2020-03-06', 102.)])
    result = compare(ORIGINAL, changed)
    assert result['status'] == 'conflict' and result['value_conflicts'] == 1


def test_missing_values_compare_equal():
    original = frame([('2020-01-01', '2020-02-07', np.nan)])
    assert compare(original, original.copy())['status'] == 'identical_within_window'


def test_apply_replaces_only_validated_caches_and_keeps_originals(tmp_path):
    import hashlib, json
    from shared.vintage import write_cache
    from shared.vintage_refresh import apply
    rows = []
    for name, status in (('A', 'original_incomplete'), ('B', 'conflict')):
        original = tmp_path / 'data' / f'{name}.parquet'
        original.parent.mkdir(parents=True, exist_ok=True)
        ORIGINAL.to_parquet(original, index=False)
        staged = tmp_path / 'stage' / f'{name}.parquet'
        write_cache(ORIGINAL, staged, name, {'pagination_complete': True})
        rows.append(dict(path=f'data/{name}.parquet', staged=f'stage/{name}.parquet', status=status,
                         staged_receipt='verified', original_sha256=hashlib.sha256(original.read_bytes()).hexdigest()))
    (tmp_path / 'report').mkdir()
    (tmp_path / 'report' / 'comparison.json').write_text(json.dumps({'caches': rows}))
    replaced = apply(tmp_path / 'report', tmp_path / 'originals', root=tmp_path)
    assert replaced == ['data/A.parquet']
    assert (tmp_path / 'data' / 'A.manifest.json').exists() and not (tmp_path / 'data' / 'B.manifest.json').exists()
    assert (tmp_path / 'originals' / 'data' / 'A.parquet').exists()


def test_redundant_restatements_do_not_count_as_lost_events():
    # The original restates January's unchanged value at a later release; the refresh
    # records only changes. Every as-of value is identical, so the archives agree.
    original = frame([('2020-01-01', '2020-02-07', 100.), ('2020-01-01', '2020-03-06', 100.),
                      ('2020-01-01', '2020-04-03', 101.)])
    refreshed = frame([('2020-01-01', '2020-02-07', 100.), ('2020-01-01', '2020-04-03', 101.)])
    result = compare(original, refreshed)
    assert result['status'] == 'identical_within_window'
    assert result['raw_lost_events'] == 1 and result['lost_events'] == 0
    # A restatement after a withdrawal is not redundant.
    withdrawn = frame([('2020-01-01', '2020-02-07', 100.), ('2020-01-01', '2020-03-06', np.nan),
                       ('2020-01-01', '2020-04-03', 100.)])
    assert compare(withdrawn, refreshed)['status'] == 'conflict'


def test_same_values_known_earlier_validate_as_later_original_availability():
    original = frame([('2009-01-02', '2012-01-01', .25), ('2009-01-05', '2012-01-01', .25)])
    refreshed = frame([('2009-01-02', '2009-01-05', .25), ('2009-01-05', '2009-01-06', .25)])
    result = compare(original, refreshed)
    assert result['status'] == 'original_later_availability' and result['earlier_availability'] == 2
    later = frame([('2009-01-02', '2013-01-01', .25), ('2009-01-05', '2013-01-01', .25)])
    assert compare(original, later)['status'] == 'conflict'       # refresh would delay knowledge
