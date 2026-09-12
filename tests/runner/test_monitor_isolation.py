"""Operational monitoring catches corruption without touching real state."""
from datetime import datetime, timezone
import json

from runner.operational_monitor import monitor_run
from shared.forecast_archive import archive_signal, snapshot_files


def run(tmp_path, checks=()):
    return monitor_run({'inflation': {'warnings': []}}, {}, '2026-09-12',
        data_dir=tmp_path/'data', report_dir=tmp_path/'reports',
        archive_root=tmp_path/'archive', blob_root=tmp_path/'blobs', source_checks=list(checks))


def receipt(tmp_path, snapshots=None):
    return archive_signal({'system':'inflation_headline','date':'2026-09-11',
        'target_period':'2026-09','point_estimate':2.,'ci_lower':1.,'ci_upper':3.},
        snapshots=snapshots, archive_root=tmp_path/'archive',code={},
        emitted_at=datetime(2026,9,11,15,tzinfo=timezone.utc))


def test_corrupt_blob_is_reported_even_when_receipt_hash_is_valid(tmp_path):
    source=tmp_path/'source.csv';source.write_text('date,value\n2026-08-01,2\n')
    snapshots=snapshot_files({'monthly':source},blob_root=tmp_path/'blobs')
    receipt(tmp_path,snapshots)
    assert run(tmp_path)['archive_status']['status']=='ok'
    digest=snapshots['monthly']['sha256']
    (tmp_path/'blobs'/digest[:2]/digest).write_bytes(b'corrupt')
    status=run(tmp_path)
    assert status['archive_status']['status']=='incomplete_snapshots'
    assert status['archive_status']['issues'][0]['status']=='missing_or_corrupt_blob'
    assert any('exact replay' in item for item in status['notices']['inflation'])


def test_tampered_receipt_fails_validation_and_emits_notice(tmp_path):
    receipt(tmp_path)
    path=next((tmp_path/'archive/records').glob('*/*/*.json'))
    data=json.loads(path.read_text());data['signal']['point_estimate']=99.;path.write_text(json.dumps(data))
    result=run(tmp_path)
    assert result['archive_status']['status']=='invalid'
    assert any('could not be validated' in item for item in result['notices']['inflation'])


def test_ancillary_source_does_not_create_active_predictor_alert(tmp_path):
    ancillary={'system':'inflation','series':'zori','status':'overdue',
               'scope':'ancillary','active_predictor':False}
    result=run(tmp_path,[ancillary])
    assert result['source_checks']==[ancillary] and result['notices']['inflation']==[]
    active=dict(ancillary,series='cpi',scope='configured_source',active_predictor=True)
    result=run(tmp_path,[ancillary,active])
    notice=result['notices']['inflation'][0]
    assert '1 source checks' in notice and 'cpi' in notice and 'zori' not in notice
