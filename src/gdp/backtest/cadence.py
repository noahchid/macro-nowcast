"""GDP coefficient-cadence replay using the current workflow's source gate.

Scheduled opportunities are weekdays plus each month's 15th. Date-only ALFRED
snapshots exclude that day's releases, unlike a successful after-release live
fetch. Runtime/config versions are held fixed. This reconstructs coefficient
training dates, not historical deployment incidents, cached HF fetch failures,
retrospective ensemble refits, or email intervals.
"""
from __future__ import annotations

import hashlib
import json
import pandas as pd

from gdp.training import production_training_inputs, training_signature
from gdp.quarterly_update import gdp_vintage


def next_opportunity(date):
    date = pd.Timestamp(date).normalize()
    while date.dayofweek >= 5 and date.day != 15:
        date += pd.Timedelta(days=1)
    return date


def schedule_dates(start, end):
    dates = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq='D')
    return dates[(dates.dayofweek < 5) | (dates.day == 15)]


def content_hash(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()+str(tuple(frame.columns)).encode()).hexdigest()


class ScheduledGDPFits:
    """Retain the last target-gated fit snapshot while inference inputs refresh.

    ``provider`` is GDPVintageInputs (or a callable returning its four-tuple).
    ``event_dates`` optionally supplies all quarterly target release dates; when
    omitted a GDPVintageInputs object's frames supply them. Without either,
    every scheduled date is checked. No model fitting or production writes occur.
    """
    def __init__(self, provider, config, start='2015-01-01', event_dates=None):
        self.provider = provider.snapshot if hasattr(provider,'snapshot') else provider
        self.config = config
        self.start = next_opportunity(start)
        self.receipts = []
        self._checked = self.start-pd.Timedelta(days=1)
        self._latest = None
        self._snapshots = []
        self._gate = None
        if event_dates is None and hasattr(provider,'frames') and hasattr(provider,'mapping'):
            dates = []
            for sid in set(provider.mapping['quarterly'].values()):
                if sid in provider.frames:
                    dates.extend(provider.frames[sid].realtime_start.tolist())
            event_dates = dates
        self.events = None if event_dates is None else sorted(set(
            next_opportunity(pd.Timestamp(d).normalize()+pd.Timedelta(days=1)) for d in event_dates
            if pd.Timestamp(d).normalize()+pd.Timedelta(days=1) >= self.start))

    def snapshot_for(self, reference_date, target_quarter=None):
        reference_date = pd.Timestamp(reference_date).normalize()
        if reference_date < self.start:
            raise ValueError('Reference date precedes cadence cold-start date')
        # Fixed target-quarter grids can overlap in calendar time after delayed
        # releases. Advance the simulated gate only forwards, then select an
        # archived fit as of the requested date (never the latest future fit).
        dates = schedule_dates(self._checked+pd.Timedelta(days=1),reference_date)
        for date in dates:
            # Before successful initialization, predictor availability alone can
            # make fitting possible: retry every scheduled opportunity. Once
            # initialized, only quarterly-target events can change this gate.
            if self._latest is not None and self.events is not None and date not in self.events:
                continue
            monthly, quarterly, daily, source_audit = self.provider(date)
            try:
                monthly_train, targets, metadata = production_training_inputs(monthly,quarterly,self.config,as_of=date)
            except ValueError as exc:
                self.receipts.append({'fit_date':str(date.date()),'status':'unavailable_training_inputs','reason':str(exc)})
                continue
            signature = training_signature(metadata,self.config)
            vintage = gdp_vintage(quarterly)
            gate = {'training_signature':signature,'last_gdp_vintage':vintage}
            if gate == self._gate:
                continue
            end = pd.Timestamp(metadata['monthly_through'])
            daily_train = daily.loc[:end].copy()
            receipt = {'fit_date':str(date.date()),'status':'gate_opened',
                       'reason':'cold_start' if self._gate is None else 'target_vintage_or_training_signature_changed',
                       'policy':'weekday_plus_monthly15th_target_gate',
                       'training_signature':signature,'last_gdp_vintage':vintage,
                       'training_metadata':metadata,
                       'monthly_sha256':content_hash(monthly_train),
                       'quarterly_sha256':content_hash(targets),
                       'daily_sha256':content_hash(daily_train),
                       'snapshot_cutoff':str(date.date()),
                       'source_provenance':source_audit.get('provenance'),
                       'release_policy':'strict_before_cutoff_date',
                       'hf_cache_assumption':'Successful source refresh with prior-date releases; historical cache incidents unavailable.'}
            receipt['fit_key'] = hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()
            self._latest = (monthly_train.copy(),targets.copy(),daily_train,receipt)
            self._snapshots.append(self._latest)
            self._gate = gate
            self.receipts.append(receipt)
        self._checked = max(self._checked, reference_date)
        selected = next((snapshot for snapshot in reversed(self._snapshots)
                         if pd.Timestamp(snapshot[3]['fit_date']) <= reference_date), None)
        if selected is None:
            raise ValueError('No eligible scheduled GDP fit before reference date')
        if target_quarter is not None:
            target = pd.Timestamp(target_quarter).to_period('Q').start_time
            if pd.Timestamp(selected[3]['training_metadata']['train_end']) >= target:
                raise ValueError('Scheduled GDP fit contains the forecast target; refuse retrospective leakage')
        return selected

    def __call__(self, reference_date, target_quarter=None):
        return self.snapshot_for(reference_date,target_quarter)
