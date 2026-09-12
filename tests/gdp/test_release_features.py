import numpy as np
import pandas as pd
from gdp.data.transforms import build_bridge_quarterly, bridge_release_audit
from gdp.models.bridge_model import BridgeModel, ComponentConfig


def panel():
    index=pd.date_range('2024-01-01',periods=12,freq='MS')
    return pd.DataFrame({'trade_balance':np.repeat([-1000.,-2000.,-500.,0.],3),
        'wholesale_inventories':np.arange(12)*1000.+10000.,
        'retail_inventories':np.arange(12)**2*100.+10000.,
        'real_pce_monthly':np.repeat([100.,101.,102.,103.],3)},index=index)


def test_trade_uses_dollar_change_and_inventory_acceleration():
    source=panel();q=build_bridge_quarterly(source)
    assert q.trade_balance_change.iloc[1:].tolist()==[-1.,1.5,.5]
    ending=(source.wholesale_inventories+source.retail_inventories).resample('QS').last()
    pd.testing.assert_series_equal(q.distribution_inventory_acceleration,ending.diff().diff()/1000.,check_names=False)
    assert np.isclose(q.real_pce_qoq_saar.iloc[1],((101/100)**4-1)*100)
    pd.testing.assert_frame_equal(q[source.columns],source.resample('QS').mean())


def test_partial_stocks_use_last_common_observation_and_are_labeled():
    source=panel().loc[:'2024-08-01'].copy();source.loc['2024-08-01','wholesale_inventories']=np.nan
    q=build_bridge_quarterly(source);audit=bridge_release_audit(source,'2024-07-01')
    assert audit['distribution_inventory_acceleration']=={'observed_months':1,'last_reference_month':'2024-07','status':'partial_quarter_proxy'}
    past=(panel().loc[:'2024-06-01',['wholesale_inventories','retail_inventories']].sum(axis=1)).resample('QS').last()
    july=source.loc['2024-07-01',['wholesale_inventories','retail_inventories']].sum()
    assert np.isclose(q.distribution_inventory_acceleration.iloc[-1],(july-2*past.iloc[-1]+past.iloc[-2])/1000)


def test_missing_quarter_is_not_filled_and_no_infinite_growth():
    source=panel().drop(pd.date_range('2024-04-01',periods=3,freq='MS'))
    q=build_bridge_quarterly(source)
    assert q.loc['2024-07-01',['trade_balance_change','distribution_inventory_acceleration','real_pce_qoq_saar']].isna().all()
    source=panel();source.loc[:'2024-03-01','real_pce_monthly']=0
    assert np.isnan(build_bridge_quarterly(source).real_pce_qoq_saar.iloc[1])


def test_new_release_predictor_requires_exact_forecast_quarter():
    cfg=ComponentConfig('test','test',0,1.,'group','multivariate',predictors=[{'name':'release_proxy','lag':0,'source':'quarterly_release'}])
    model=BridgeModel(cfg);model.model=object();model.predict_value=lambda f:f['release_proxy_lag0']
    frame=pd.DataFrame({'release_proxy':[2.,np.nan,999.]},index=pd.date_range('2024-01-01',periods=3,freq='QS'))
    assert model.forecast_one(frame,pd.Timestamp('2024-01-25'))==2.
    assert np.isnan(model.forecast_one(frame,pd.Timestamp('2024-05-01')))


def test_candidate_preserves_raw_pull_contract_and_distinguishes_target_columns():
    import yaml
    from shared.paths import ROOT
    from gdp.backtest.component_candidates import candidate_config
    from gdp.data.fred_fetcher import _collect_fred_series
    original=yaml.safe_load((ROOT/'src/gdp/config/gdp_components.yaml').read_text())
    changed=candidate_config(original,['net_exports','inventories','pce_goods'])
    assert _collect_fred_series(changed)==_collect_fred_series(original)
    new_columns=set(build_bridge_quarterly(panel()).columns)-set(panel().columns)
    assert not any(c.endswith('_growth') for c in new_columns)
