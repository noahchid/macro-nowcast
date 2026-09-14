import json
import numpy as np
import pandas as pd
from gdp.nowcast.hf_adjust import HFAdjuster


def data():
    index = pd.date_range('2010-01-01', periods=12, freq='QS')
    return pd.DataFrame({'a': np.arange(12.), 'b': np.arange(12.)**2}, index=index)


def test_component_stats_use_exact_residual_feature_intersection():
    frame = data(); residuals = {'goods': frame.a.iloc[:6], 'services': frame.a.iloc[6:]}
    fitted = HFAdjuster(min_obs=4).fit(frame, residuals, {'goods':['a'], 'services':['a']})
    assert fitted.component_means['goods']['a'] == 2.5
    assert fitted.component_means['services']['a'] == 8.5
    poisoned = frame.copy(); poisoned.loc[frame.index[6]:, 'a'] = 1e9
    check = HFAdjuster(min_obs=4).fit(poisoned, {'goods':residuals['goods']}, {'goods':['a']})
    assert check.coefs['goods'] == fitted.coefs['goods']
    assert check.component_stds['goods'] == fitted.component_stds['goods']


def test_complete_case_policy_disables_instead_of_order_dependent_subset():
    frame = data(); frame.loc[frame.index[3]:, 'b'] = np.nan
    for features in [['a','b'], ['b','a']]:
        fitted = HFAdjuster(min_obs=4).fit(frame, {'goods':frame.a}, {'goods':features})
        assert fitted.coefs == {}
        assert fitted.fit_diagnostics['goods']['reason'] == 'insufficient_complete_cases'
        assert fitted.fit_diagnostics['goods']['n_obs'] == 3
    fitted.fit(frame, {'goods':frame.a}, {'goods':['a','absent']})
    assert fitted.fit_diagnostics['goods']['missing_features'] == ['absent']


def test_new_state_roundtrip_and_missing_live_feature_suppresses_entire_component():
    frame = data()
    fitted = HFAdjuster(min_obs=4).fit(frame, {'goods':frame.a}, {'goods':['b','a']})
    restored = HFAdjuster.from_dict(json.loads(json.dumps(fitted.to_dict(), allow_nan=False)))
    assert fitted.adjust({'goods':2.}, frame.iloc[-1]) == restored.adjust({'goods':2.}, frame.iloc[-1])
    adjusted, applied, nudges = restored.adjust({'goods':2.}, {'a':100.})
    assert adjusted == {'goods':2.} and applied == {'goods':False} and not nudges
    assert restored.last_diagnostics['goods']['status'] == 'missing_trained_features'
    assert restored.last_diagnostics['goods']['applied'] == 0.


def test_legacy_decoding_keeps_explicit_partial_feature_behavior():
    model = HFAdjuster.from_dict({'coefs':{'goods':{'a':1.,'b':1.}}, 'means':{'a':0.,'b':0.}, 'stds':{'a':1.,'b':1.}})
    assert model.adjust({'goods':2.}, {'a':1.})[0]['goods'] == 3.
    assert model.to_dict()['feature_policy'] == 'legacy_partial_features'


def test_training_cutoff_exclusions_and_constant_feature_are_explicit():
    frame = data(); model = HFAdjuster(min_obs=4)
    model.fit(frame, {'goods':frame.a}, {'goods':['a']}, train_end=frame.index[6], exclude_quarters=[frame.index[0]])
    assert model.fit_diagnostics['goods']['n_obs'] == 6
    assert model.component_means['goods']['a'] == 3.5
    frame['b'] = 1.
    model.fit(frame, {'goods':frame.a}, {'goods':['a','b']})
    assert not model.coefs and not model.component_means
    assert model.fit_diagnostics['goods']['reason'] == 'constant_or_invalid_features'
