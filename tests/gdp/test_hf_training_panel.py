from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import pytest

from gdp.backtest.hf_training_panel import first_component_outcomes, build_panel
from gdp.data.vintage_inputs import normalize_releases


def release(rows):
    return normalize_releases(pd.DataFrame(rows,columns=['date','realtime_start','value']))


def labels_provider():
    return SimpleNamespace(config={'components':{'pce_goods':{},'inventories':{}}},
        mapping={'quarterly':{'pce_goods_growth':'DGDSRX1Q020SBEA','inventories_growth':'A014RY2Q224SBEA'}},
        frames={'DGDSRX1Q020SBEA':release([
            ('2018-10-01','2019-01-30',100),('2018-10-01','2019-04-26',101),
            ('2019-01-01','2019-04-26',102),('2019-01-01','2019-05-30',120)]),
            'A014RY2Q224SBEA':release([('2019-01-01','2019-04-26',-1.),('2019-01-01','2019-05-30',5.)])})


def test_first_labels_share_initial_vintage_for_both_levels_and_direct_units():
    outcomes=first_component_outcomes(labels_provider(),['2019-Q1']).set_index('component')
    assert outcomes.loc['pce_goods','actual_first']==pytest.approx(((102/101)**4-1)*100)
    assert outcomes.loc['inventories','actual_first']==-1.
    assert outcomes.label_release_date.eq(pd.Timestamp('2019-04-26')).all()


def test_missing_prior_level_at_initial_release_is_not_replaced_by_later_vintage():
    p=labels_provider()
    p.frames['DGDSRX1Q020SBEA']=release([
        ('2019-01-01','2019-04-26',102),('2018-10-01','2019-05-30',100)])
    out=first_component_outcomes(p,['2019-Q1']).set_index('component')
    assert np.isnan(out.loc['pce_goods','actual_first'])
    assert out.loc['pce_goods','label_status']=='missing_prior_level_at_initial_release'


def test_builder_uses_prior_released_targets_and_cutoff_hf_without_adjustment(monkeypatch):
    import gdp.backtest.hf_training_panel as module
    p=labels_provider()
    p.config={'meta':{'train_start':'2005-Q1'},'components':{
        c:{'model':{'type':'multivariate','predictors':[{'name':'x','lag':0}]}} for c in ['pce_goods','inventories']}}
    p.daily_config={'daily_fred':{'vix':{'transform':'level'}},
                    'predictor_component_map':{'vix':{'daily_series':'vix','components':['pce_goods']}}}
    calls=[]
    def snapshot(cutoff):
        calls.append(cutoff)
        m=pd.DataFrame({'x':1.},index=pd.date_range('2005-01-01','2019-04-01',freq='MS'))
        q=pd.DataFrame({'gdp_growth':2.,'pce_goods_growth':3.,'inventories_growth':1.},index=pd.date_range('2005-01-01','2019-01-01',freq='QS'))
        q.loc['2019-01-01']=99999.
        d=pd.DataFrame({'vix':[2.,4.,99999.]},index=pd.to_datetime(['2019-01-02','2019-02-01','2019-04-01']))
        return m.loc[m.index<cutoff],q,d.loc[d.index<cutoff],{'provenance':'alfred_vintage_inputs'}
    p.snapshot=snapshot
    class Model:
        def __init__(self,cfg,**kw):
            self.component=cfg.key;self.feature_cols=['x'];self.residuals=[];self._using_fallback=False;self.last_release_fallback=False
        def fit(self,frame,train_end):
            assert frame.index.max()==pd.Timestamp('2019-01-01')
            assert frame.loc[frame.index>=pd.Timestamp('2019-01-01'),['gdp_growth','pce_goods_growth','inventories_growth']].isna().all().all()
            assert pd.Timestamp(train_end)==pd.Timestamp('2018-10-01')
            return True
        def forecast_one(self,frame,quarter):
            assert quarter==pd.Timestamp('2019-01-01')
            self.last_release_fallback=self.component=='inventories'
            return 1.
    monkeypatch.setattr(module,'BridgeModel',Model)
    grid=pd.DataFrame({'quarter':['2019-Q1']*3,'ref_date':['2019-02-01','2019-04-20','2019-04-26']})
    panel=build_panel(grid,p)
    assert len(panel)==6 and len(calls)==3
    assert panel.horizon.tolist()==[2,2,4,4,4,4]
    assert panel['hf__vix'].tolist()==[2.,2.,3.,3.,3.,3.]
    assert panel.baseline_kind.tolist()==['primary','release_fallback']*3
    assert panel.pre_release.tolist()==[True,True,True,True,False,False]
    assert panel.residual.eq(panel.actual_first-1.).all()
    assert all(json.loads(v)['fit_ok'] for v in panel.fit_diagnostics)


def test_duplicate_grid_fails_before_snapshot_reads():
    p=labels_provider();p.daily_config={}
    with pytest.raises(ValueError,match='Duplicate'):
        build_panel(pd.DataFrame({'quarter':['2019-Q1']*2,'ref_date':['2019-02-01']*2}),p)


def test_early_grid_extension_preserves_original_dates_and_is_idempotent():
    from gdp.backtest.hf_training_panel import extend_early_grid
    original=pd.DataFrame({'quarter':['2020-Q1','2020-Q1','2020-Q4'],
        'ref_date':['2020-01-08','2020-04-28','2021-01-29']})
    expanded=extend_early_grid(original)
    assert len(expanded)==18  # eight weekly additions each; Jan8 already exists
    assert not expanded.duplicated(['quarter','ref_date']).any()
    keys=set(zip(expanded.quarter,expanded.ref_date))
    assert all((r.quarter,pd.Timestamp(r.ref_date)) in keys for r in original.itertuples())
    assert ('2020-Q1',pd.Timestamp('2020-02-26')) in keys
    assert ('2020-Q4',pd.Timestamp('2020-11-26')) in keys
    pd.testing.assert_frame_equal(expanded,extend_early_grid(expanded))
    added=expanded[~expanded.apply(lambda r:(r.quarter,r.ref_date) in set(zip(original.quarter,pd.to_datetime(original.ref_date))),axis=1)]
    assert added.ref_date.dt.month.isin([1,2,10,11]).all()
