"""Point-only frozen GDP weights from causally available emitted component rows.

Matches production's inverse-MSE power, all-row history, COVID exclusions and
minimum count, but uses already emitted replay forecasts. Production instead
reruns retrospective model trajectories at each refit. These are a method
sensitivity, not reconstructed historical production weights or intervals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gdp.models.ensemble import EnsembleCombiner

MODELS = ('bridge', 'factor', 'kalman')
COVID = ('2020-Q1', '2020-Q2', '2020-Q3')


def _quarter(value):
    return str(pd.Period(str(value).replace('-Q','Q'),freq='Q'))


def _history(frame):
    out=frame.copy()
    required={'quarter','ref_date','actual_advance',*MODELS}
    missing=required-set(out)
    if missing:
        raise ValueError(f'Missing frozen-weight history fields: {sorted(missing)}')
    out['ref_date']=pd.to_datetime(out.ref_date,errors='raise').dt.normalize()
    out['_quarter']=out.quarter.map(_quarter)
    if out.duplicated(['_quarter','ref_date']).any():
        raise ValueError('Duplicate forecast target/reference-date history rows')
    if 'release_date' in out:
        out['_release']=pd.to_datetime(out.release_date,errors='raise').dt.normalize()
        if 'days_to_release' in out:
            derived=out.ref_date+pd.to_timedelta(pd.to_numeric(out.days_to_release),unit='D')
            if (derived!=out._release).any():
                raise ValueError('Conflicting outcome release-date metadata')
    elif 'days_to_release' in out:
        out['_release']=out.ref_date+pd.to_timedelta(pd.to_numeric(out.days_to_release),unit='D')
    else:
        raise ValueError('Outcome release dates are required for frozen weights')
    if out[['ref_date','_release']].isna().any().any():
        raise ValueError('Missing forecast or outcome release dates')
    if (out.groupby('_quarter')._release.nunique()>1).any():
        raise ValueError('Conflicting release dates for the same target quarter')
    out['actual_advance']=pd.to_numeric(out.actual_advance,errors='coerce')
    if (out.groupby('_quarter').actual_advance.nunique()>1).any():
        raise ValueError('Conflicting first-release outcomes for the same target quarter')
    for name in MODELS:
        out[name]=pd.to_numeric(out[name],errors='coerce').replace([np.inf,-np.inf],np.nan)
    return out


def frozen_weight_points(trajectory, history=None, min_obs=8, power=1, exclude_quarters=COVID):
    """Recombine existing component points; never infer missing component draws.

    Each row must include the cadence replay's ``fit_receipt`` dict/JSON with a
    fit_date and fit_key. ``history`` defaults to the same trajectory and may
    optionally include an earlier emitted replay warm-up history.
    """
    if min_obs<1 or int(min_obs)!=min_obs:
        raise ValueError('min_obs must be a positive integer')
    current=_history(trajectory)
    historical=_history(trajectory if history is None else history)
    excluded={_quarter(q) for q in exclude_quarters}
    historical=historical[(historical.ref_date<historical._release)&~historical._quarter.isin(excluded)]
    output=current.drop(columns=['_quarter','_release']).copy()
    output['source_nowcast']=output['nowcast'] if 'nowcast' in output else np.nan
    # Old bands belong to different point weights and cannot be reused.
    for column in list(output):
        if column.startswith('ci_') or column.endswith(('_ci_lower','_ci_upper')):
            output[column]=np.nan
    output['ci_lower']=np.nan
    output['ci_upper']=np.nan
    output['weight_policy']='frozen_fit_all_released_emitted_rows_inverse_mse'
    output['uncertainty_policy']='not_computed_point_only_sensitivity'
    cache={}
    results=[]
    for _,row in current.iterrows():
        raw=row.get('fit_receipt')
        receipt=json.loads(raw) if isinstance(raw,str) else raw
        if not isinstance(receipt,dict) or not receipt.get('fit_key') or not receipt.get('fit_date'):
            raise ValueError('Dated cadence fit receipt is required')
        date=pd.Timestamp(receipt['fit_date']).normalize()
        if pd.isna(date) or date>row.ref_date:
            raise ValueError('Invalid/future coefficient fit date')
        key=receipt['fit_key']
        if key in cache:
            stored_date, ensemble, audit=cache[key]
            if stored_date!=date:
                raise ValueError('Conflicting dates for the same fit key')
        else:
            eligible=historical[(historical._release<date)&(historical.ref_date<date)]
            counts,mses={},{}
            for name in MODELS:
                errors=(eligible[name]-eligible.actual_advance).to_numpy(dtype=float)
                errors=errors[np.isfinite(errors)]
                counts[name]=len(errors)
                if len(errors)>=min_obs:
                    with np.errstate(over='ignore'):
                        mse=float(np.mean(errors**2))
                    if np.isfinite(mse):mses[name]=mse
            ensemble=EnsembleCombiner()
            ensemble.set_weights_skill(mses,power=power)
            audit={'fit_date':str(date.date()),'fit_key':key,'history_counts':counts,'mses':mses,
                   'min_obs':int(min_obs),'power':power,'excluded_quarters':sorted(excluded),
                   'latest_outcome_release':str(eligible._release.max().date()) if len(eligible) else None,
                   'history_policy':'all eligible emitted rows; repeated days count separately',
                   'limitation':'Production reconstructs retrospective trajectories; this uses causal emitted rows.'}
            cache[key]=(date,ensemble,audit)
        values=[float(row[name]) for name in MODELS]
        point=ensemble.combine_three(*values)
        results.append({'nowcast':point,'error':point-float(row.actual_advance),
                        'bridge_weight':ensemble.bridge_weight,'factor_weight':ensemble.factor_weight,
                        'kalman_weight':ensemble.kalman_weight,
                        'weight_fit_date':str(date.date()),'weight_audit':json.dumps(audit,allow_nan=False)})
    for column in ('nowcast','error','bridge_weight','factor_weight','kalman_weight','weight_fit_date','weight_audit'):
        output[column]=[r[column] for r in results]
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=frozen_weight_points(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False)


if __name__=='__main__':main()
