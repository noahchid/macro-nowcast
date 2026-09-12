"""Calendar-quarter contracts independent of fitted coefficients."""
import numpy as np
import pandas as pd
import pytest
from gdp.models.bridge_model import BridgeModel, ComponentConfig


def model(preds):
    result=BridgeModel(ComponentConfig('x','X',1,1.,'test','multivariate',preds))
    result.model=object()
    result.predict_value=lambda features:features
    return result


def test_lagged_feature_is_relative_to_target_not_latest_available_row():
    m=model([{'name':'z','lag':1}])
    panel=pd.DataFrame({'z':[1.,2.]},index=pd.to_datetime(['2025-01-01','2025-04-01']))
    assert m.forecast_one(panel,pd.Timestamp('2025-07-01'))['z_lag1']==2.
    assert m.last_feature_audit[0]['status']=='exact'
    panel.loc['2025-10-01']=999.
    assert m.forecast_one(panel,pd.Timestamp('2025-07-01'))['z_lag1']==2.


def test_missing_quarter_carry_is_bounded_and_audited():
    m=model([{'name':'z','lag':0}])
    panel=pd.DataFrame({'z':[1.]},index=pd.to_datetime(['2025-01-01']))
    assert m.forecast_one(panel,pd.Timestamp('2025-04-01'))['z_lag0']==1.
    assert m.last_feature_audit[0]['status']=='carried'
    assert np.isnan(m.forecast_one(panel,pd.Timestamp('2025-07-01'))['z_lag0'])
    strict=model([{'name':'z','lag':0,'source':'quarterly_release'}])
    assert np.isnan(strict.forecast_one(panel,pd.Timestamp('2025-04-01'))['z_lag0'])


def test_training_does_not_shift_across_missing_calendar_quarter():
    m=model([{'name':'z','lag':1}])
    panel=pd.DataFrame({'z':[1.,3.,4.],'x_growth':[10.,30.,40.]},
                       index=pd.to_datetime(['2025-01-01','2025-07-01','2025-10-01']))
    features=m.prepare_features(panel)
    assert list(features.index)==[pd.Timestamp('2025-10-01')]
    assert features.iloc[0].z_lag1==3.
    with pytest.raises(ValueError,match='Duplicate'):
        m.prepare_features(pd.concat([panel,panel.iloc[:1]]))


def test_ar_uses_previous_target_quarter_and_shared_transform_resolution():
    m=model([{'name':'_ar1','lag':1},{'name':'z','lag':0}])
    panel=pd.DataFrame({'x_growth':[1.,2.,999.],'z_mom':[5.,6.,7.]},
                       index=pd.date_range('2025-01-01',periods=3,freq='QS'))
    values=m.forecast_one(panel,pd.Timestamp('2025-07-01'))
    assert values=={'x_ar1':2.,'z_lag0':7.}
    assert m.forecast_one(panel,pd.Timestamp('2025-07-01'),prev_values=[8.])['x_ar1']==8.
