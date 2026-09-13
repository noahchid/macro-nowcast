import numpy as np
import pandas as pd
import pytest

from gdp.data.vintage_inputs import GDPVintageInputs, normalize_releases, select_vintage, source_mapping


def releases(rows):
    return normalize_releases(pd.DataFrame(rows, columns=['date','realtime_start','value']))


def provider(frames, tmp_path):
    config={'meta':{'observation_start':'2019-01-01'},'components':{
        'x':{'model':{'predictors':[{'name':'retail_sales','fred_id':'RSAFS'}],
                     'release_fallback_predictors':[{'name':'legacy_orders','fred_id':'NEWORDER'}]}}}}
    daily={'daily_fred':{'credit_spread':{'id':'SPREAD','transform':'level'}},
           'predictor_component_map':{'credit_spread':{'daily_series':'credit_spread','components':['x']}}}
    return GDPVintageInputs(config,daily,cache_dir=tmp_path,frames=frames)


def test_strict_dates_revisions_and_missing_no_revised_fallback(tmp_path):
    f=releases([('2019-01-01','2019-02-01',100),('2019-01-01','2019-04-01',120),
                ('2019-02-01','2019-03-01',110),('2019-03-01','2019-04-01',130)])
    p=provider({'RSAFS':f},tmp_path)
    m,q,h,a=p.snapshot('2019-04-01')
    assert m.loc['2019-01-01','retail_sales']==100
    assert m.loc['2019-02-01','retail_sales_mom']==pytest.approx(10)
    assert '2019-03-01' not in m.index
    assert m.legacy_orders.isna().all()
    latest=p.snapshot('2019-04-01',value_policy='latest_on_available_dates')[0]
    assert latest.loc['2019-01-01','retail_sales']==120
    assert latest.index.equals(m.index)
    assert p.snapshot('2019-04-02')[0].loc['2019-03-01','retail_sales']==130


def test_recompute_quarter_growth_from_same_vintage_and_keep_contributions(tmp_path):
    f=releases([('2018-10-01','2019-01-30',100),('2019-01-01','2019-04-26',102),
                ('2018-10-01','2019-05-30',101)])
    p=provider({'GDPC1':f,'A014RY2Q224SBEA':releases([('2019-01-01','2019-04-26',-1.2)])},tmp_path)
    assert p.snapshot('2019-04-26')[1].gdp_growth.dropna().empty
    q=p.snapshot('2019-04-27')[1]
    assert q.loc['2019-01-01','gdp_growth']==pytest.approx(((102/100)**4-1)*100)
    assert q.loc['2019-01-01','inventories_growth']==-1.2
    q=p.snapshot('2019-05-31')[1]
    assert q.loc['2019-01-01','gdp_growth']==pytest.approx(((102/101)**4-1)*100)


def test_missing_calendar_month_not_filled_and_daily_future_excluded(tmp_path):
    p=provider({'RSAFS':releases([('2019-01-01','2019-02-01',100),('2019-03-01','2019-04-01',120)]),
                'SPREAD':releases([('2019-02-03','2019-02-04',1),('2019-05-01','2019-02-04',999)])},tmp_path)
    m,q,h,a=p.snapshot('2019-04-02')
    assert np.isnan(m.loc['2019-03-01','retail_sales_mom'])
    assert h.credit_spread.tolist()==[1]
    assert all(r['latest_release_used'] is None or r['latest_release_used']<'2019-04-02' for r in a['sources'])


def test_duplicate_release_conflicts_rejected():
    with pytest.raises(ValueError,match='Conflicting duplicate'):
        releases([('2019-01-01','2019-02-01',1),('2019-01-01','2019-02-01',2)])
    assert len(releases([('2019-01-01','2019-02-01',1)]*2))==1


def test_missing_release_update_stays_missing_comparator():
    f=releases([('2019-01-01','2019-02-01',1),('2019-01-01','2019-03-01',np.nan),('2019-01-01','2019-05-01',5)])
    assert np.isnan(select_vintage(f,'2019-04-01','latest_on_available_dates').value.iloc[0])


def test_mapping_fallback_alias_and_no_id_inventory(tmp_path):
    p=provider({},tmp_path)
    assert p.mapping['monthly']['legacy_orders']=='NEWORDER'
    mapping,uncovered=source_mapping({'additional_fred_series':{'unknown':{}}},{})
    assert uncovered[0]['alias']=='unknown'
    assert not mapping['monthly']


def test_failed_fetch_does_not_substitute_existing_frame(monkeypatch,tmp_path):
    p=provider({'RSAFS':releases([('2019-01-01','2019-02-01',1)])},tmp_path)
    def fail(*args,**kwargs):raise RuntimeError('secret_url')
    monkeypatch.setattr('gdp.data.vintage_inputs.load_releases',fail)
    coverage=p.fetch(refresh=True)
    assert 'RSAFS' not in p.frames
    assert p.errors['RSAFS']=='RuntimeError'
    assert 'secret_url' not in str(coverage)


def test_quarterly_fiscal_block_expansion_is_release_gated(tmp_path):
    config={'meta':{'observation_start':'2019-01-01'},
            'additional_fred_series':{'federal_expenditures':{'id':'FGEXPND'}}}
    f=releases([('2018-10-01','2019-01-30',100),('2019-01-01','2019-04-26',110)])
    p=GDPVintageInputs(config,{},tmp_path,{'FGEXPND':f})
    assert p.snapshot('2019-04-26')[0].federal_expenditures.dropna().empty
    m,_,_,audit=p.snapshot('2019-04-27')
    assert m.federal_expenditures.tolist()==[110,110,110]
    assert m.federal_expenditures_qoq.tolist()==pytest.approx([10,10,10])
    assert 'federal_expenditures_mom' not in m
    row=next(r for r in audit['sources'] if r['series_id']=='FGEXPND')
    assert row['native_frequency']=='quarterly'
    assert 'repeated' in row['expansion_policy']


def test_paginated_client_consumes_declared_count_and_preserves_missing():
    from gdp.data.vintage_inputs import PaginatedALFRED
    calls=[]
    class Session:
        def get(self,url,params,timeout):
            calls.append(params.copy())
            offset=params['offset']
            rows=[{'date':'2019-01-01','realtime_start':'2019-02-01','value':'1'}] if offset==0 else [
                {'date':'2019-01-01','realtime_start':'2019-03-01','value':'.'}]
            return type('Response',(),{'status_code':200,'json':lambda self:{'count':2,'observations':rows}})()
    client=PaginatedALFRED(session=Session(),api_key='fake')
    f=client.get_series_all_releases('FAKE')
    assert [c['offset'] for c in calls]==[0,1]
    assert len(f)==2 and np.isnan(f.value.iloc[-1])
    assert client.last_audit['pagination_complete'] is True


def test_paginated_client_splits_vintage_limit():
    from gdp.data.vintage_inputs import PaginatedALFRED
    calls=[]
    class Session:
        def get(self,url,params,timeout):
            calls.append(params.copy())
            if len(calls)==1:
                status,body=400,{'error_message':'Too many vintage dates'}
            else:
                status,body=200,{'count':1,'observations':[{'date':'2004-01-01','realtime_start':params['realtime_start'],'value':'1'}]}
            return type('Response',(),{'status_code':status,'json':lambda self:body})()
    client=PaginatedALFRED(session=Session(),api_key='fake')
    assert len(client.get_series_all_releases('FAKE'))==2
    assert len(calls)==3
    assert pd.Timestamp(calls[1]['realtime_end'])+pd.Timedelta(days=1)==pd.Timestamp(calls[2]['realtime_start'])


def test_disk_cache_without_completeness_receipt_fails_closed(tmp_path):
    releases([('2019-01-01','2019-02-01',1)]).to_csv(tmp_path/'RSAFS.csv',index=False)
    p=provider({},tmp_path)
    assert 'RSAFS' not in p.frames
    assert 'RSAFS' in p.errors


@pytest.mark.parametrize('second', [
    {'count':2,'observations':[]},
    {'count':3,'observations':[{'date':'2019-02-01','realtime_start':'2019-03-01','value':'2'}]},
])
def test_pagination_inconsistent_or_short_pages_fail_closed(second):
    from gdp.data.vintage_inputs import PaginatedALFRED
    class Session:
        def get(self,url,params,timeout):
            body=second if params['offset'] else {'count':2,'observations':[{'date':'2019-01-01','realtime_start':'2019-02-01','value':'1'}]}
            return type('Response',(),{'status_code':200,'json':lambda self:body})()
    with pytest.raises(ValueError,match='pagination|count changed'):
        PaginatedALFRED(session=Session(),api_key='fake').get_series_all_releases('FAKE')


def test_vintage_split_missing_early_archive_does_not_discard_later_history():
    from gdp.data.vintage_inputs import PaginatedALFRED
    calls=[]
    class Session:
        def get(self,url,params,timeout):
            calls.append(params)
            if len(calls)==1:
                status,body=400,{'error_message':'Too many vintage dates'}
            elif len(calls)==2:
                status,body=400,{'error_message':'The series does not exist in ALFRED but may exist in FRED.'}
            else:
                status,body=200,{'count':1,'observations':[{'date':'2019-01-01','realtime_start':'2019-02-01','value':'1'}]}
            return type('Response',(),{'status_code':status,'json':lambda self:body})()
    client=PaginatedALFRED(session=Session(),api_key='fake')
    assert len(client.get_series_all_releases('FAKE'))==1
    assert len(client.last_audit['unavailable_realtime_ranges'])==1
