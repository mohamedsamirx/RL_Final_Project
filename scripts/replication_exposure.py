"""Outcome-blind repository inventory: names, acquisition metadata and timestamps only."""
from pathlib import Path
import hashlib
import json
import re
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def covered_days(first,last):
    # Interval-ending timestamps: midnight belongs to the preceding activity day.
    a=(pd.Timestamp(first)-pd.Timedelta(minutes=5)).tz_localize(None).normalize()
    b=(pd.Timestamp(last)-pd.Timedelta(minutes=5)).tz_localize(None).normalize()
    return pd.date_range(a,b)


def raw_days(name):
    daily=re.search(r'_(\d{8})\.zip$',name)
    monthly=re.search(r'_(\d{6})\.zip$',name)
    if daily:
        return [pd.Timestamp(daily[1])]
    if monthly:
        value=monthly[1]; month=pd.Period(value[:4]+'-'+value[4:],freq='M')
        return pd.date_range(month.start_time,periods=month.days_in_month)
    return []


def inventory():
    records=[]; days={}
    def add(kind,path,dates,**extra):
        dates=list(dates)
        if not dates:return
        rec=dict(kind=kind,path=str(path.relative_to(ROOT)),first_day=str(dates[0].date()),last_day=str(dates[-1].date()),**extra)
        records.append(rec)
        for d in dates:days.setdefault(d,set()).add(kind)
    for p in sorted((ROOT/'data/raw').glob('*.zip')):
        add('raw_acquired',p,raw_days(p.name),bytes=p.stat().st_size)
    for p in sorted((ROOT/'data').rglob('*quality*.json')):
        d=json.loads(p.read_text())
        if isinstance(d,dict) and 'first' in d and 'last' in d:
            add('quality_range',p,covered_days(d['first'],d['last']),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    # Timestamp columns only; no market/solar/control/value column is loaded.
    for p in sorted((ROOT/'data').rglob('*.csv')):
        header=pd.read_csv(p,nrows=0).columns
        if 'timestamp' in header:
            stamps=pd.read_csv(p,usecols=['timestamp']).timestamp
            if len(stamps):add('processed_timestamp_range',p,covered_days(stamps.iloc[0],stamps.iloc[-1]))
    candidates=[]
    for start in pd.date_range('2025-07-01','2026-10-22'):
        block=pd.date_range(start,periods=7)
        reserved=any(d.year==2025 and d.month==8 for d in block)
        overlap=sum(d in days for d in block)
        candidates.append(dict(start=str(start.date()),end=str(block[-1].date()),reserved=reserved,exposed_days=overlap,eligible=not reserved and overlap==0))
    return dict(as_of='2026-10-29',latest_closed_activity_day='2026-10-28',
        scope='Conservative acquired-archive exclusion plus all data CSV timestamp ranges. Does not establish non-exposure outside recorded repository evidence.',
        no_outcome_columns_read=True,records=records,candidates=candidates,
        eligible_starts=[x['start'] for x in candidates if x['eligible']])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    target=Path(args.output)
    if target.exists():raise RuntimeError('Refusing to overwrite pre-acquisition exposure inventory')
    target.parent.mkdir(parents=True,exist_ok=True)
    result=inventory();target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'records':len(result['records']),'eligible_starts':result['eligible_starts']}))
