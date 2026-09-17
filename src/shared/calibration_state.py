"""Atomic JSON state and one GDP disagreement update per observed date."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd


def atomic_json(path, payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.state-',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as handle:
            json.dump(payload,handle,sort_keys=True,allow_nan=False)
            handle.flush();os.fsync(handle.fileno())
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def update_disagreement(path, raw, run_date, *, model_version, target, today=None, alpha=2/7):
    """Same-day revisions recompute from the previous day's frozen base.

    Legacy undated state, future state, target rollover and model changes reset.
    Backdated computations do not read or mutate current state.
    """
    if not np.isfinite(raw) or raw < 0 or not 0 < alpha <= 1: raise ValueError('Invalid disagreement')
    day=str(pd.Timestamp(run_date).date())
    actual=str(pd.Timestamp(today).date()) if today is not None else str(pd.Timestamp.now(tz='America/New_York').date())
    path=Path(path); prior={}; reason='cold_start';base=None
    if day==actual and path.exists():
        try: prior=json.loads(path.read_text())
        except (ValueError,OSError): reason='invalid_state'
        if not isinstance(prior,dict): prior={};reason='invalid_state'
        if (prior.get('schema')=='gdp-disagreement/2' and prior.get('model_version')==model_version
                and prior.get('target')==target and isinstance(prior.get('date'),str)
                and prior['date']<=day):
            base=prior.get('day_base') if prior['date']==day else prior.get('disagreement_ewma')
            reason='same_day_recomputed' if prior['date']==day else 'new_date'
        else: reason='incompatible_or_undated_state'
    if base is not None and (not isinstance(base,(int,float)) or not np.isfinite(base) or base<0):
        base=None;reason='invalid_state'
    value=float(raw if base is None else alpha*raw+(1-alpha)*base)
    state={'schema':'gdp-disagreement/2','date':day,'target':target,'model_version':model_version,
           'day_base':base,'disagreement_ewma':value,'raw':float(raw),'alpha':alpha}
    if day==actual: atomic_json(path,state)
    return value, {**state,'status':reason if day==actual else 'restated_no_state_mutation'}
