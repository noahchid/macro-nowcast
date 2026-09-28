"""Explicit live/evaluation fitting windows and auditable model identities."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from inflation.data.calendar import CALENDAR_POLICY, month_start
from inflation.models.aggregator import CORE_DEFINITION

TRAINING_VERSION = 'inflation_training_v1'


def policy_spec(config, purpose='live'):
    if purpose not in {'live','evaluation'}:
        raise ValueError('Unknown training purpose')
    meta=config.get('meta',{})
    return dict(meta.get(purpose+'_training', {'policy':'frozen','cutoff':meta.get('train_end','2022-12-01')}))


def training_window(spec, origin):
    """Bound fitting by observations known at origin, even for a frozen cutoff."""
    origin=month_start(origin)
    mode=spec.get('policy')
    if mode=='frozen':
        end=min(origin,month_start(spec['cutoff'])); start=None
    elif mode=='expanding':
        end=origin; start=None
    elif mode=='rolling':
        n=spec.get('months')
        if not isinstance(n,int) or isinstance(n,bool) or n<24:
            raise ValueError('Rolling training needs at least 24 calendar months')
        end=origin; start=end-pd.DateOffset(months=n-1)
    else:
        raise ValueError('Unknown inflation training policy')
    return start,end


def policy_identity(config,spec):
    """Bind errors to policy, model specification, basket and calendar semantics."""
    payload={'version':TRAINING_VERSION,'policy':spec,'calendar_policy':CALENDAR_POLICY,
             'core_definition':CORE_DEFINITION,'basket_version':config.get('meta',{}).get('basket_version','legacy_17'),
             'items':config['items'],'groups':config['groups'],
             'versions':{k:v for k,v in config.get('meta',{}).items() if k.endswith('_model_version')}}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def fit_with_policy(config,macro,origin,spec):
    from inflation.models.model_registry import build_models,fit_all
    start,end=training_window(spec,origin)
    models=fit_all(build_models(config),macro.loc[:month_start(origin)],str(end.date()),
                   train_start=str(start.date()) if start is not None else None)
    identity=policy_identity(config,spec)
    from shared.paths import ROOT
    implementation=hashlib.sha256(b''.join(p.read_bytes() for p in [
        Path(__file__), Path(__file__).with_name('item_model.py'),
        Path(__file__).with_name('model_registry.py'), ROOT/'src/shared/ridge_fit.py'])).hexdigest()
    for model in models.values():
        model.training_policy_id=identity
        model.model_version=hashlib.sha256(json.dumps({'policy_id':identity,'implementation':implementation,
            'item':model.key,'bounds':getattr(model,'training_bounds',{})},sort_keys=True).encode()).hexdigest()
    receipt={'version':TRAINING_VERSION,'policy':spec.copy(),'policy_id':identity,
             'forecast_origin':str(month_start(origin).date()),
             'requested_start':str(start.date()) if start is not None else None,'requested_end':str(end.date()),
             'calendar_policy':CALENDAR_POLICY,'core_definition':CORE_DEFINITION,
             'implementation_sha256':implementation,
             'model_version':hashlib.sha256(json.dumps({k:m.model_version for k,m in models.items()},sort_keys=True).encode()).hexdigest(),
             'items':{key:getattr(m,'training_bounds',{}) for key,m in models.items()}}
    return models,receipt
