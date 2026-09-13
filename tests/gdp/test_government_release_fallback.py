import numpy as np
import pandas as pd
from gdp.models.bridge_model import BridgeModel,ComponentConfig
from gdp.backtest.source_contract_report import compare_panel,first_government_growth
from types import SimpleNamespace


def fixture():
    rng=np.random.default_rng(51);index=pd.date_range('2010-01-01',periods=41,freq='QS')
    panel=pd.DataFrame({'gov_employment_mom':rng.normal(size=41),'federal_expenditures_qoq':rng.normal(size=41),'government_growth':rng.normal(size=41)},index=index)
    cfg=ComponentConfig('government','Government',22,.17,'government','multivariate',
        predictors=[{'name':'gov_employment','transform':'mom','lag':0},{'name':'federal_expenditures','freq':'quarterly','transform':'qoq','lag':0},{'name':'_ar1','lag':1}],
        release_fallback_predictors=[{'name':'gov_employment','transform':'mom','lag':0},{'name':'_ar1','lag':1}])
    return panel,cfg


def test_quarterly_fiscal_missing_beyond_carry_uses_released_backup():
    panel,cfg=fixture();quarter=panel.index[-1]
    panel.loc[panel.index[-2:],'federal_expenditures_qoq']=np.nan
    panel.loc[quarter,'government_growth']=np.nan
    rows=compare_panel(panel,quarter,panel.index[-2],cfg)
    assert np.isnan(rows[0]['forecast'])
    assert np.isfinite(rows[1]['forecast']) and rows[1]['release_fallback_used']
    assert rows[1]['backup_training_rows']>=12


def test_one_quarter_carry_still_precedes_backup():
    panel,cfg=fixture();quarter=panel.index[-1];panel.loc[quarter,'federal_expenditures_qoq']=np.nan
    model=BridgeModel(cfg);assert model.fit(panel,str(panel.index[-2]))
    assert np.isfinite(model.forecast_one(panel,quarter))
    assert not model.last_release_fallback
    fiscal=next(a for a in model.last_feature_audit if a['feature']=='federal_expenditures_lag0')
    assert fiscal['status']=='carried'


def test_backup_does_not_fill_missing_employment_or_read_current_target():
    panel,cfg=fixture();quarter=panel.index[-1]
    panel.loc[panel.index[-2:],['federal_expenditures_qoq','gov_employment_mom']]=np.nan
    panel.loc[quarter,'government_growth']=999999
    rows=compare_panel(panel,quarter,panel.index[-2],cfg)
    assert np.isnan(rows[1]['forecast'])


def test_first_government_growth_uses_same_initial_vintage():
    frame=pd.DataFrame({'date':pd.to_datetime(['2025-07-01','2025-10-01','2025-07-01']),
                        'realtime_start':pd.to_datetime(['2025-10-30','2026-02-20','2026-03-20']),
                        'value':[100.,102.,101.]})
    frame=frame.sort_values(['date','realtime_start'])
    value,date=first_government_growth(SimpleNamespace(frames={'GCEC1':frame}),pd.Timestamp('2025-10-01'))
    assert value==((102/100)**4-1)*100
    assert date=='2026-02-20'
