import numpy as np
import pandas as pd
import pytest
from shared.scorecards import attach_outcomes, summarize


def sample():
    f = pd.DataFrame(dict(system=['labor']*5, target=['nfp']*5, target_period=['2025-01']*5,
        forecast_date=['2025-01-01','2025-02-01','2025-02-07','2025-02-08',None],
        model=['bridge']*5, provenance=['revised_cache_replay']*5, forecast=[100.]*5, ci_lower=[80.]*5, ci_upper=[120.]*5))
    o = pd.DataFrame(dict(target=['nfp'],target_period=['2025-01-01'],release_date=['2025-02-07'],actual_first=[110.],actual_revised=[150.]))
    return f,o


def test_first_and_revised_outcomes_and_horizons_are_separate():
    f,o=sample(); joined=attach_outcomes(f,o); result=summarize(joined)
    assert joined.horizon.tolist()==['22-45d','1-7d','release_day_unverified','post_release','unknown']
    assert joined.eligible.tolist()==[True,True,False,False,False]
    first=result.query('outcome == "first" and horizon == "1-7d"').iloc[0]
    revised=result.query('outcome == "revised" and horizon == "1-7d"').iloc[0]
    assert first.mae==10 and revised.mae==50
    assert first.coverage==1 and revised.coverage==0
    assert result.query('timing_status != "pre_release"').n_scored.sum()==0


def test_missing_outputs_and_releases_are_visible():
    f,o=sample();f.loc[0,'forecast']=np.nan
    result=summarize(attach_outcomes(f,o))
    assert result.query('horizon == "22-45d"').n_missing_forecast.sum()==2
    missing=attach_outcomes(f,o.iloc[:0]);assert len(missing)==5
    assert summarize(missing).n_scored.sum()==0


def test_provenance_never_pools_and_duplicate_run_rejected():
    f,o=sample(); copy=f.assign(provenance='vintage_replay')
    result=summarize(attach_outcomes(pd.concat([f,copy]),o))
    assert set(result.provenance)=={'vintage_replay','revised_cache_replay'}
    with pytest.raises(ValueError,match='Duplicate forecast'):
        attach_outcomes(pd.concat([f,f]),o)
    with pytest.raises(ValueError,match='Duplicate outcome'):
        attach_outcomes(f,pd.concat([o,o]))


def test_gdp_quarter_labels_and_period_balancing():
    f=pd.DataFrame(dict(system=['gdp']*3,target=['gdp']*3,target_period=['2025-Q1','2025-Q1','2025-Q2'], forecast_date=['2025-04-20','2025-04-21','2025-07-20'], model=['ensemble']*3,provenance=['publication_lag_replay']*3,forecast=[2.,2.,8.]))
    o=pd.DataFrame(dict(target=['gdp']*2,target_period=['2025-01-01','2025-04-01'],release_date=['2025-04-25','2025-07-25'],actual_first=[0.,0.],actual_revised=[1.,1.]))
    result=summarize(attach_outcomes(f,o)).query('outcome == "first"').iloc[0]
    assert result.n_scored==3 and result.n_periods==2
    assert result.mae==4 and result.period_balanced_mae==5


def test_missing_period_cannot_match_null_outcome_and_numeric_coercion():
    f,o=sample();f.loc[0,'target_period']=None
    joined=attach_outcomes(f,o)
    assert joined.loc[0,'timing_status']=='unknown_target_period'
    assert not joined.loc[0,'eligible']
    with pytest.raises(ValueError,match='Missing outcome identity'):
        attach_outcomes(f,o.assign(target_period=None))
    f['forecast']='unavailable'
    assert summarize(attach_outcomes(f,o)).n_scored.sum()==0
