"""No-network tests for release-triggered payroll vintage cache maintenance."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from labor.data import ensemble_outcomes as module


def vintages(latest='2026-07-01', release='2026-08-07'):
    return pd.DataFrame({'date': pd.to_datetime(['2002-01-01', '2026-06-01', latest]),
                         'realtime_start': pd.to_datetime(['2002-02-01', '2026-07-02', release]),
                         'value': [130000., 159000., 159100.]})


def monthly():
    return pd.DataFrame({'nfp': [100., 110., np.inf, 200.]},
                        index=pd.to_datetime(['2026-07-01', '2026-08-01', '2026-08-20', '2026-09-01']))


@pytest.fixture(autouse=True)
def prohibit_unmocked_network(monkeypatch):
    monkeypatch.setattr(module, '_today_ny', lambda: date(2026, 9, 12))
    def fail(*args, **kwargs):
        raise AssertionError('Unmocked network call')
    monkeypatch.setattr('fed.data.fetch_vintages', fail)


def test_cache_current_reuses_without_fetch_and_completed_target_excludes_current(tmp_path, monkeypatch):
    path = tmp_path/'PAYEMS.parquet'
    vintages('2026-08-01', '2026-09-04').to_parquet(path)
    calls=[]
    monkeypatch.setattr('fed.data.fetch_vintages', lambda *a, **k: calls.append(a))
    status=module.ensure_payroll_vintages(monthly(), '2026-09-12', path=path)
    assert status['expected']==status['cachelast']=='2026-08-01'
    assert not status['stale'] and not status['refreshed'] and calls==[]


def test_refresh_new_release_is_atomic_and_reused_on_next_run(tmp_path, monkeypatch):
    path=tmp_path/'PAYEMS.parquet';old=vintages();old.to_parquet(path)
    old_bytes=path.read_bytes();calls=[]
    new=pd.concat([old,pd.DataFrame({'date':[pd.Timestamp('2026-08-01')], 'realtime_start':[pd.Timestamp('2026-09-04')], 'value':[159200.]})])
    def fetch(sid, target, end, refresh):
        assert sid=='PAYEMS' and refresh and end=='2026-09-12'
        assert target != path and path.read_bytes()==old_bytes
        new.to_parquet(target,index=False);calls.append(target)
    monkeypatch.setattr('fed.data.fetch_vintages', fetch)
    status=module.ensure_payroll_vintages(monthly(),'2026-09-12',path=path)
    assert status['refreshed'] and not status['stale'] and status['cachelast']=='2026-08-01'
    again=module.ensure_payroll_vintages(monthly(),'2026-09-12',path=path)
    assert not again['refreshed'] and len(calls)==1
    assert not list(tmp_path.glob('.PAYEMS-refresh-*'))


@pytest.mark.parametrize('as_of,allowed', [('2026-09-12',False),('2026-09-03',True),('2026-10-01',True)])
def test_no_fetch_or_noncurrent_run_never_fetches(tmp_path,monkeypatch,as_of,allowed):
    path=tmp_path/'PAYEMS.parquet'
    vintages('2026-08-01','2026-09-04').to_parquet(path)
    calls=[];monkeypatch.setattr('fed.data.fetch_vintages',lambda *a,**k:calls.append(a))
    status=module.ensure_payroll_vintages(monthly(),as_of,fetch_allowed=allowed,path=path)
    assert calls==[]
    if as_of=='2026-09-03':
        assert status['cachelast']=='2026-06-01' and status['stale']
    if as_of=='2026-10-01':
        assert status['stale'] and status['expected']=='2026-09-01'


@pytest.mark.parametrize('failure', ['network','malformed','stale','unpaired'])
def test_failed_refresh_preserves_original_bytes_and_warns_without_credentials(tmp_path,monkeypatch,failure):
    path=tmp_path/'PAYEMS.parquet';vintages().to_parquet(path);before=path.read_bytes()
    def fetch(sid,target,end,refresh):
        if failure=='network':raise RuntimeError('https://example.test?api_key=PRIVATE')
        frame=pd.DataFrame({'bad':[1]}) if failure=='malformed' else vintages()
        if failure=='unpaired':frame=vintages('2026-08-01','2026-09-04')
        frame.to_parquet(target,index=False)
    monkeypatch.setattr('fed.data.fetch_vintages',fetch)
    status=module.ensure_payroll_vintages(monthly(),'2026-09-12',path=path)
    assert status['stale'] and not status['refreshed'] and status['warnings']
    assert 'PRIVATE' not in str(status) and path.read_bytes()==before
    assert not list(tmp_path.glob('.PAYEMS-refresh-*'))


def test_missing_cache_without_completed_target_does_not_fetch(tmp_path,monkeypatch):
    calls=[];monkeypatch.setattr('fed.data.fetch_vintages',lambda *a,**k:calls.append(a))
    status=module.ensure_payroll_vintages(pd.DataFrame(),'2026-09-12',path=tmp_path/'missing.parquet')
    assert status['expected'] is None and not status['stale'] and calls==[]


def test_missing_cache_rebuilt_only_when_fetch_allowed(tmp_path,monkeypatch):
    path=tmp_path/'new/PAYEMS.parquet';calls=[]
    frame=pd.concat([vintages(),pd.DataFrame({'date':[pd.Timestamp('2026-08-01')],
         'realtime_start':[pd.Timestamp('2026-09-04')], 'value':[159200.]})])
    def fetch(sid,target,end,refresh):
        calls.append(target);frame.to_parquet(target,index=False)
    monkeypatch.setattr('fed.data.fetch_vintages',fetch)
    unavailable=module.ensure_payroll_vintages(monthly(),'2026-09-12',fetch_allowed=False,path=path)
    assert unavailable['stale'] and calls==[] and not path.exists()
    repaired=module.ensure_payroll_vintages(monthly(),'2026-09-12',path=path)
    assert repaired['refreshed'] and len(calls)==1 and path.exists()


def test_refresh_cannot_replace_first_release_with_later_revision(tmp_path,monkeypatch):
    path=tmp_path/'PAYEMS.parquet';old=vintages();old.to_parquet(path);before=path.read_bytes()
    frame=pd.concat([old,pd.DataFrame({'date':[pd.Timestamp('2026-08-01')],
          'realtime_start':[pd.Timestamp('2026-09-04')], 'value':[159200.]})])
    frame.loc[frame.date==pd.Timestamp('2026-07-01'),'realtime_start']=pd.Timestamp('2026-09-04')
    monkeypatch.setattr('fed.data.fetch_vintages',lambda sid,target,end,refresh: frame.to_parquet(target,index=False))
    status=module.ensure_payroll_vintages(monthly(),'2026-09-12',path=path)
    assert status['stale'] and not status['refreshed'] and path.read_bytes()==before
