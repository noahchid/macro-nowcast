import json
import numpy as np
import pandas as pd
import pytest
from shared.vintage import PaginatedALFRED, write_cache, read_cache, cache_receipt


def frame():
    return pd.DataFrame({'date':['2024-01-01']*2,'realtime_start':['2024-02-01','2024-03-01'],'value':[1.,np.nan]})


def test_verified_roundtrip_missing_event_and_tamper_rejection(tmp_path):
    path=tmp_path/'TEST.parquet'
    write_cache(frame(),path,'TEST',{'pagination_complete':True,'observation_start':'2000-01-01','realtime_end':'2024-04-01'})
    back=read_cache(path,'TEST','2001-01-01','2024-04-01')
    assert len(back)==2 and np.isnan(back.value.iloc[-1])
    assert back.attrs['vintage_receipt']['status']=='verified'
    from fed.data import asof_series
    assert np.isnan(asof_series(back,pd.Timestamp('2024-03-02')).iloc[0])
    assert cache_receipt(path,'TEST',end='2025-01-01')['status']=='insufficient_range'
    with pytest.raises(ValueError,match='identity'):read_cache(path,'WRONG')
    path.write_bytes(b'bad')
    with pytest.raises(ValueError,match='hash'):read_cache(path,'TEST')


def test_legacy_is_readable_but_not_certified(tmp_path):
    path=tmp_path/'TEST.csv';frame().to_csv(path,index=False)
    with pytest.warns(RuntimeWarning,match='legacy_unverified'):
        loaded=read_cache(path,'TEST')
    assert not loaded.attrs['vintage_receipt']['pagination_complete']
    assert not path.with_suffix('.manifest.json').exists()


def test_failed_write_validation_keeps_previous_cache(tmp_path):
    path=tmp_path/'TEST.csv';write_cache(frame(),path,'TEST')
    before=path.read_bytes();receipt=path.with_suffix('.manifest.json').read_bytes()
    conflicting=pd.concat([frame(),frame().iloc[[0]].assign(value=9.)])
    with pytest.raises(ValueError,match='Conflicting'):write_cache(conflicting,path,'TEST')
    assert path.read_bytes()==before and path.with_suffix('.manifest.json').read_bytes()==receipt


def test_bounded_request_and_overfull_page_failure():
    seen=[]
    class Session:
        def get(self,url,params,timeout):
            seen.append(params)
            return type('Response',(),{'status_code':200,'json':lambda self:{'count':1,'observations':frame().fillna('.').to_dict('records')}})()
    client=PaginatedALFRED(session=Session(),api_key='private',end='2024-04-01',realtime_start='2020-01-01')
    with pytest.raises(ValueError,match='exceeds'):client.get_series_all_releases('TEST')
    assert seen[0]['realtime_end']=='2024-04-01'
    assert seen[0]['realtime_start']=='2020-01-01'
    assert client.last_audit=={}


def test_transport_error_never_exposes_key():
    class Session:
        def get(self,*a,**kw):raise OSError('url?api_key=private')
    with pytest.raises(RuntimeError) as exc:
        PaginatedALFRED(session=Session(),api_key='private').get_series_all_releases('TEST')
    assert 'private' not in str(exc.value)


def test_labor_latest_withdrawal_does_not_resurrect_old_value():
    from labor.data.release_outcomes import release_table
    result=release_table(frame(),'unemployment','2024-04-01','2024-01-01')
    assert result.actual_first.iloc[0]==1
    assert np.isnan(result.actual_revised.iloc[0])
