"""Official CPI/PCE calendar refresh, validated last-good cache and receipts."""
from copy import deepcopy
from datetime import datetime
from html.parser import HTMLParser
import os
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
import requests

from shared.paths import DATA_PROC

SEED = Path(__file__).resolve().parent.parent/'config/release_calendar_seed.json'
CACHE = DATA_PROC/'inflation_release_calendar.json'
RECEIPTS = DATA_PROC/'inflation_calendar_receipts'
URLS = {'cpi':'https://www.bls.gov/schedule/news_release/cpi.htm',
        'pce':'https://www.bea.gov/news/schedule'}
# BEA publishes next year's schedule on a separate page (4 cells per row, 'Year YYYY' header).
PCE_NEXT_YEAR='https://www.bea.gov/news/schedule/next-year'


class TableRows(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows=[]; self.row=None; self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag == 'tr': self.row=[]
        if tag in {'td','th'} and self.row is not None: self.cell=[]
    def handle_data(self,data):
        if self.cell is not None: self.cell.append(data)
    def handle_endtag(self,tag):
        if tag in {'td','th'} and self.cell is not None:
            self.row.append(' '.join(' '.join(self.cell).split())); self.cell=None
        if tag == 'tr' and self.row is not None:
            self.rows.append(self.row); self.row=None; self.cell=None


def eastern(value):
    value=pd.Timestamp(value)
    return value.tz_localize('America/New_York') if value.tzinfo is None else value.tz_convert('America/New_York')


def validate_events(events):
    if not events: raise ValueError('No dated target releases parsed')
    previous=None
    for month,stamp in sorted(events.items()):
        if not re.fullmatch(r'\d{4}-\d{2}',month): raise ValueError('Invalid reference month')
        reference=pd.Timestamp(month+'-01'); release=pd.Timestamp(stamp)
        if release.tzinfo is None: raise ValueError('Publication timezone missing')
        local=eastern(release)
        # Wide enough for delayed publications, rejects title-year/date mixups.
        if not reference+pd.offsets.MonthBegin(1) <= local.tz_localize(None) < reference+pd.DateOffset(months=7):
            raise ValueError('Publication outside plausible reference-month bounds')
        if previous is not None and local <= previous: raise ValueError('Non-increasing release dates')
        previous=local
    return events


def parse_schedule(html,kind):
    parser=TableRows(); parser.feed(html)
    events={}; year=None
    for cells in parser.rows:
        if cells and re.fullmatch(r'Year \d{4}',cells[0]): year=int(cells[0][-4:]); continue
        if kind == 'cpi':
            if len(cells)<3 or not re.fullmatch(r'[A-Za-z]+ \d{4}',cells[0]): continue
            month=pd.Timestamp(datetime.strptime(cells[0],'%B %Y')).strftime('%Y-%m')
            text=' '.join(cells[1:3]).replace('.','')
            try: stamp=pd.Timestamp(datetime.strptime(text,'%b %d, %Y %I:%M %p'))
            except ValueError: stamp=pd.Timestamp(datetime.strptime(text,'%B %d, %Y %I:%M %p'))
        else:
            if len(cells)<3: continue
            match=re.fullmatch(r'Personal Income and Outlays, ([A-Za-z]+ \d{4})',cells[2])
            if not match: continue
            if year is None: raise ValueError('BEA schedule year missing')
            month=pd.Timestamp(datetime.strptime(match[1],'%B %Y')).strftime('%Y-%m')
            # Year comes from the table header, never from the reference title.
            stamp=pd.Timestamp(datetime.strptime(f'{year} {cells[0]}','%Y %B %d %I:%M %p'))
        value=eastern(stamp).isoformat()
        if month in events and events[month]!=value: raise ValueError('Conflicting duplicate publication')
        events[month]=value
    return validate_events(events)


def load_state(path=CACHE):
    seed=json.loads(SEED.read_text())
    if not Path(path).exists(): return seed
    try:
        state=json.loads(Path(path).read_text())
        if state.get('schema_version')!=1: raise ValueError('Unsupported schema')
        for kind in URLS:
            source=state['sources'][kind]
            validate_events(source['events'])
            eastern(source['verified_at'])
            if source['source_url']!=URLS[kind]: raise ValueError('Unexpected source')
        return state
    except (ValueError,KeyError,TypeError):
        seed['cache_warning']='Release-calendar cache is invalid; using verified seed schedules.'
        return seed


def calendar_warnings(state,asof):
    """The cache warning, then at most one line per source: '<CPI|PCE> calendar: <issue>; <issue>.'"""
    now=eastern(asof); warnings=[]
    if state.get('cache_warning'): warnings.append(state['cache_warning'])
    for kind,source in state['sources'].items():
        issues=[]
        if source.get('last_error'): issues.append(f"refresh failed ({source['last_error']}); retaining last verified schedule")
        age=(now-eastern(source['verified_at'])).total_seconds()/86400
        if age>7: issues.append(f'has not been verified for {int(age)} days')
        future=sorted((pd.Timestamp(v),k) for k,v in source['events'].items() if pd.Timestamp(v)>now)
        if not future:
            issues.append('has no upcoming verified release dates')
        else:
            current=now.tz_localize(None).to_period('M')
            first=pd.Period(future[0][1],freq='M')
            if first>current: issues.append('is missing the next reference month')
            refs=sorted(pd.Period(k,freq='M') for _,k in future)
            if any(b.ordinal-a.ordinal>1 for a,b in zip(refs,refs[1:])):
                issues.append('contains a gap in upcoming reference months')
            if future[-1][0]<now+pd.Timedelta(days=14):
                issues.append(f'coverage ends within 14 days; last scheduled release {future[-1][0].date()}')
        if issues: warnings.append(f"{kind.upper()} calendar: {'; '.join(issues)}.")
    return warnings


def _write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n'); temporary.replace(path)


def user_agent(kind):
    """BLS rejects automated requests without a contact address; only BLS receives it."""
    contact=os.environ.get('BLS_CONTACT_EMAIL','').strip()
    base='macro-nowcast-calendar/1.0'
    return f'{base} (contact: {contact})' if kind=='cpi' and contact else base


def refresh(asof=None,*,fetch=True,path=CACHE,receipts=RECEIPTS,get=None,force=False):
    now=eastern(asof if asof is not None else pd.Timestamp.now(tz='America/New_York'))
    state=deepcopy(load_state(path)); get=get or requests.get
    if fetch:
        for kind,url in URLS.items():
            source=state['sources'][kind]
            last=source.get('last_attempt_at')
            if not force and last and 0 <= (now-eastern(last)).total_seconds() < 86400: continue
            receipt={'kind':kind,'attempted_at':now.isoformat(),'source_url':url}
            source['last_attempt_at']=now.isoformat()
            try:
                response=get(url,timeout=20,headers={'User-Agent':user_agent(kind)})
                response.raise_for_status()
                parsed=parse_schedule(response.text,kind)
                if kind=='pce':
                    # Next year's PIO dates (e.g. January) live on a separate page; its failure
                    # alone must not fail the refresh.
                    try:
                        extra=get(PCE_NEXT_YEAR,timeout=20,headers={'User-Agent':user_agent(kind)})
                        extra.raise_for_status()
                        parsed=validate_events({**parsed,**parse_schedule(extra.text,kind)})
                    except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
                        receipt['next_year_error']=f'HTTP {exc.response.status_code}' if isinstance(exc,requests.HTTPError) and exc.response is not None else type(exc).__name__
                # Preserve verified history and apply every listed date. A future
                # release the page does not list is retained, not cancelled: BLS's
                # CPI page can omit the very next release (September 2026 CPI on
                # 2026-10-14 was missing on 2026-10-09 while the BLS monthly
                # schedule listed it). The verified seed restores any such
                # release an earlier refresh already dropped.
                old=source['events']
                seed_events=json.loads(SEED.read_text())['sources'][kind]['events']
                merged={k:v for k,v in old.items() if pd.Timestamp(v)<=now}
                merged.update(parsed)
                retained=[]
                for known in (old,seed_events):
                    for month,stamp in known.items():
                        if month not in merged and pd.Timestamp(stamp)>now:
                            merged[month]=stamp;retained.append(month)
                retained=sorted(set(retained))
                validate_events(merged)
                changes={k:{'before':old.get(k),'after':merged.get(k)} for k in sorted(set(old)|set(merged)) if old.get(k)!=merged.get(k)}
                digest=hashlib.sha256(response.content).hexdigest()
                source.update(events=merged,verified_at=now.isoformat(),source_sha256=digest,source_url=url)
                source.pop('last_error',None)
                source.pop('verification',None)
                receipt.update(status='ok',source_sha256=digest,parsed_events=parsed,changes=changes,
                               retained_unlisted=retained)
            except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
                # Do not expose arbitrary response bodies or request headers.
                reason=f'HTTP {exc.response.status_code}' if isinstance(exc,requests.HTTPError) and exc.response is not None else type(exc).__name__
                if kind=='cpi' and reason=='HTTP 403' and not os.environ.get('BLS_CONTACT_EMAIL'):
                    reason+='; set BLS_CONTACT_EMAIL (BLS requires a contact address in the User-Agent)'
                source['last_error']=reason; receipt.update(status='failed',error=reason)
            name=now.strftime('%Y%m%dT%H%M%S%f')+'_'+kind+'.json'
            _write(Path(receipts)/name,receipt)
        _write(path,{k:v for k,v in state.items() if k != 'cache_warning'})
    return state,calendar_warnings(state,now)


def refresh_active(asof=None,fetch=True):
    state,warnings=refresh(asof,fetch=fetch)
    from inflation.data.calendar import install_calendar_state
    install_calendar_state(state)
    return warnings
