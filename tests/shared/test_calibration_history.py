import json
from copy import deepcopy
import pandas as pd
import pytest
from shared.calibration_history import (forecast_contract, pair_errors, ingest_errors,
                                        compatible_errors, record_refit_version)
from shared.calibration_state import update_disagreement


def record(day='2026-08-31', hour='15:00:00', version='v1', identity='r1'):
    return {'system':'labor_payrolls','run_date':day,'target_period':'2026-08',
            'emitted_at':day+'T'+hour+'Z','provenance':'observed_run','record_id':identity,
            'signal':{'point_estimate':100.},
            'calibration_contract':{'status':'versioned','compatibility_id':version}}


def outcomes(**kwargs):
    return pd.DataFrame([dict(target='nfp',target_period='2026-08',release_date='2026-09-04',actual_first=120.,**kwargs)])


def test_error_availability_and_same_day_timing():
    records=[record(),record('2026-09-04',identity='r2')]
    rows,excluded=pair_errors(records,outcomes(),'2026-09-04T23:00:00Z')
    assert not rows and excluded['outcome_not_yet_available']==1
    rows,excluded=pair_errors(records,outcomes(),'2026-09-05T12:00:00Z')
    assert len(rows)==1 and rows[0]['error']==20 and rows[0]['horizon_days']==4
    assert excluded['post_release_or_same_day_unverified']==1
    records=[record('2026-09-04','12:00:00'),record('2026-09-04','13:00:00',identity='r2')]
    rows,excluded=pair_errors(records,outcomes(release_at='2026-09-04T12:30:00Z'),'2026-09-04T14:00:00Z')
    assert len(rows)==1 and rows[0]['horizon']=='intraday_prerelease'


def test_legacy_restated_future_and_daily_duplicates():
    legacy=record(identity='legacy');legacy.pop('calibration_contract')
    restated=dict(record(identity='restated'),provenance='restated')
    later=record(hour='16:00:00',identity='later')
    rows,excluded=pair_errors([record(),later,legacy,restated],outcomes(),'2026-09-06T12:00:00Z')
    assert [r['record_id'] for r in rows]==['later']
    assert excluded['not_observed_and_versioned']==2
    with pytest.raises(ValueError,match='Duplicate'):
        pair_errors([],pd.concat([outcomes(),outcomes()]),'2026-09-06T12:00:00Z')


def test_ingestion_idempotent_strict_versions_horizons_and_recorded_time(tmp_path):
    path=tmp_path/'errors.json';args=dict(as_of='2026-09-06T12:00:00Z',path=path,recorded_at='2026-09-07T12:00:00Z')
    ingest_errors([record()],outcomes(),**args);before=path.read_bytes()
    ingest_errors([record()],outcomes(),**args);assert path.read_bytes()==before
    assert compatible_errors(path,'v1','nfp',4,'2026-09-07T12:00:00Z').empty
    assert len(compatible_errors(path,'v1','nfp',4,'2026-09-08T12:00:00Z'))==1
    assert compatible_errors(path,'v2','nfp',4,'2026-09-08T12:00:00Z').empty
    assert compatible_errors(path,'v1','nfp',7,'2026-09-08T12:00:00Z').empty
    changed=outcomes();changed['actual_first']=99
    assert ingest_errors([record()],changed,**args)['label_conflicts']==1
    assert path.read_bytes()==before


def test_version_tracks_model_calibrator_code_but_not_daily_inputs():
    snap={'model':{'sha256':'m'},'nfp_calibration':{'sha256':'c'},'monthly':{'sha256':'d'}}
    code={'source_sha256':'s'};first=forecast_contract('labor_payrolls',snap,code)
    changed=deepcopy(snap);changed['monthly']['sha256']='next'
    assert forecast_contract('labor_payrolls',changed,code)==first
    changed['nfp_calibration']['sha256']='next'
    assert forecast_contract('labor_payrolls',changed,code)!=first
    assert forecast_contract('gdp',{},code)['status']=='unversioned'


def test_refit_versions_keep_bytes_and_actual_availability(tmp_path):
    path=tmp_path/'models.pkl';path.write_bytes(b'first')
    first=record_refit_version('labor',path,kind='claims_weekly',now='2026-09-10T15:00:00Z')
    path.write_bytes(b'second')
    second=record_refit_version('labor',path,kind='claims_weekly',now='2026-09-17T15:00:00Z')
    assert first['version_id']!=second['version_id']
    assert len(list((tmp_path/'refit_versions/labor').glob('*.json')))==2
    digest=first['snapshots']['model']['sha256']
    assert (tmp_path/'forecast_archive_blobs'/digest[:2]/digest).read_bytes()==b'first'
    assert json.loads((tmp_path/'refit_versions/labor.json').read_text())==second


def test_ewma_daily_rerun_revision_rollover_and_backdated_isolation(tmp_path):
    path=tmp_path/'state.json'
    def update(raw,day,target='2026Q3',model='m',today=None):
        return update_disagreement(path,raw,day,model_version=model,target=target,today=today or day,alpha=.5)[0]
    assert update(2,'2026-09-10')==2
    assert update(4,'2026-09-11')==3
    assert update(4,'2026-09-11')==3
    assert update(6,'2026-09-11')==4 # same frozen base, not previous rerun
    before=path.read_bytes()
    assert update(8,'2026-09-09',today='2026-09-11')==8
    assert path.read_bytes()==before
    assert update(10,'2026-09-12',model='new')==10
    assert update(12,'2026-10-01',target='2026Q4',model='new')==12
    path.write_text('{"disagreement_ewma":999}')
    assert update(3,'2026-10-02')==3


def test_emission_grid_current_targets_weekdays_and_release_ambiguity():
    from shared.emission_validation import emission_grid, grid_coverage
    actuals=pd.DataFrame([{'target':'icsa','target_period':'2026-08-22','release_date':'2026-08-27'},
                          {'target':'icsa','target_period':'2026-08-29','release_date':'2026-09-03'}])
    grid=emission_grid(actuals,'2026-08-31','2026-09-06')
    assert len(grid)==20 and grid.forecast_date.dt.dayofweek.max()==4
    nfp=grid[grid.target=='nfp']
    assert nfp.target_period.iloc[0]==pd.Timestamp('2026-08-01')
    assert nfp.target_period.iloc[1]==pd.Timestamp('2026-09-01')
    claims=grid[grid.target=='icsa']
    assert 'ambiguous' in claims.iloc[3].grid_status
    assert claims.iloc[4].target_period==pd.Timestamp('2026-09-05')
    panel=grid.iloc[:1][['target','forecast_date','target_period']].assign(forecast=1.)
    coverage=grid_coverage(grid,panel)
    assert len(coverage)==20 and coverage.saved_finite_prediction.sum()==1
    assert not coverage.observed_email_validated.any()


def test_gdp_released_fit_cannot_use_future_actuals():
    from shared.emission_validation import reconstruct_gdp
    rows=[]
    for i,q in enumerate(pd.period_range('2016Q1',periods=12,freq='Q')):
        for k in range(3):
            ref=q.start_time+pd.Timedelta(days=30+k*7)
            rows.append({'quarter':str(q).replace('Q','-Q'),'ref_date':ref,
                         'days_to_release':(q.end_time.normalize()+pd.Timedelta(days=25)-ref).days,
                         'nowcast':1.5,'bridge':1.,'factor':2.,'kalman':3.,'actual_advance':float(i%3)})
    frame=pd.DataFrame(rows)
    first,_=reconstruct_gdp(frame)
    changed=frame.copy();changed.loc[changed.quarter=='2018-Q4','actual_advance']=1000
    second,_=reconstruct_gdp(changed)
    a=first[first.policy=='released_history_reconstruction']
    b=second[second.policy=='released_history_reconstruction']
    assert a.forecast.tolist()==b.forecast.tolist()
    assert a.width.fillna(-1).tolist()==b.width.fillna(-1).tolist()


def test_monitor_automatically_ingests_observed_errors_and_snapshots_ledger(tmp_path):
    from datetime import datetime, timezone
    from shared.forecast_archive import archive_signal, snapshot_files
    from runner.operational_monitor import monitor_run
    data=tmp_path/'data';data.mkdir();archive=tmp_path/'archive';blobs=tmp_path/'blobs'
    model=data/'gdp_models.pkl';model.write_bytes(b'opaque-model')
    snapshots=snapshot_files({'model':model},blob_root=blobs)
    archive_signal({'system':'gdp','date':'2026-03-31','target_period':'2026Q1','point_estimate':2.},
                   snapshots=snapshots,archive_root=archive,code={'source_sha256':'s'},
                   emitted_at=datetime(2026,3,31,15,tzinfo=timezone.utc))
    pd.DataFrame([{'date':'2026-01-01','advance_release_date':'2026-04-30',
                   'gdp_growth_advance':1.}]).to_csv(data/'gdp_quarterly_advance.csv',index=False)
    result=monitor_run({}, {}, '2026-05-01',data_dir=data,report_dir=tmp_path/'reports',
                       archive_root=archive,blob_root=blobs,source_checks=[])
    assert result['calibration_status']['n_errors']==1
    assert result['snapshots']['observed_calibration_errors']['status']=='captured'
    row=json.loads((data/'observed_calibration_errors.json').read_text())['rows'][0]
    assert row['error']==-1 and row['outcome_source']['source_sha256']
