"""Native quarterly source transformations and dated availability contracts."""
import numpy as np
import pandas as pd
import pytest

from gdp.data.fred_fetcher import prepare_gdp_inputs, collapse_quarterly_levels
from gdp.backtest.nowcast_trajectory import _mask_monthly


def config():
    return {'additional_fred_series':{'federal_expenditures':{
        'id':'FGEXPND','freq':'quarterly','release_lag_days':120}}}


def raw():
    frame=pd.DataFrame({'other':np.arange(9.)+100},index=pd.date_range('2019-10-01',periods=9,freq='MS'))
    frame['federal_expenditures']=np.nan
    frame.loc[pd.to_datetime(['2019-10-01','2020-01-01','2020-04-01']),'federal_expenditures']=[100.,110.,121.]
    return frame


def test_native_qoq_computed_before_expansion_and_helper_idempotent():
    initial=raw();initial['federal_expenditures_mom']=999.
    out=prepare_gdp_inputs(initial,config())
    assert 'federal_expenditures_mom' not in out
    assert out.loc['2020-01-01':'2020-06-01','federal_expenditures_qoq'].tolist()==pytest.approx([10.]*6)
    assert out.loc['2020-01-01':'2020-03-01','federal_expenditures'].tolist()==[110.]*3
    assert out.federal_expenditures_yoy.isna().all()
    pd.testing.assert_frame_equal(out,prepare_gdp_inputs(out,config()))


def test_missing_quarter_not_filled_or_compressed():
    frame=raw();frame.loc['2020-01-01','federal_expenditures']=np.nan
    out=prepare_gdp_inputs(frame,config())
    assert out.loc['2020-01-01':'2020-03-01','federal_expenditures'].isna().all()
    assert out.loc['2020-04-01':'2020-06-01','federal_expenditures_qoq'].isna().all()


def test_approximate_mask_releases_whole_quarter_only_after_quarter_end_lag():
    frame=raw()
    before=_mask_monthly(frame,pd.Timestamp('2020-07-28'),source_config=config())
    after=_mask_monthly(frame,pd.Timestamp('2020-07-29'),source_config=config())
    cols=['federal_expenditures','federal_expenditures_qoq','federal_expenditures_yoy']
    assert before.loc['2020-01-01':'2020-03-01',cols].isna().all().all()
    assert after.loc['2020-01-01':'2020-03-01','federal_expenditures_qoq'].tolist()==pytest.approx([10.]*3)
    assert after.loc['2020-04-01':,cols].isna().all().all()
    assert before.loc['2020-01-01':'2020-03-01','other'].notna().all()


def test_cache_repeated_levels_cannot_overwrite_new_quarter_revision():
    cached=prepare_gdp_inputs(raw(),config())
    levels=collapse_quarterly_levels(cached,config())[['federal_expenditures']]
    revised=raw();revised.loc['2020-01-01','federal_expenditures']=120.
    combined=revised.combine_first(levels)
    out=prepare_gdp_inputs(combined,config())
    assert out.loc['2020-01-01':'2020-03-01','federal_expenditures'].tolist()==[120.]*3
    assert out.loc['2020-01-01':'2020-03-01','federal_expenditures_qoq'].tolist()==pytest.approx([20.]*3)
    assert out.loc['2020-04-01','federal_expenditures_qoq']==pytest.approx((121/120-1)*100)


def test_unrelated_monthly_missing_observations_not_forward_filled():
    frame=raw();frame.loc['2020-01-01','other']=np.nan
    out=prepare_gdp_inputs(frame,config())
    assert np.isnan(out.loc['2020-02-01','other_mom'])
