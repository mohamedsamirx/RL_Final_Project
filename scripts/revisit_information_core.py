"""Correct day/week alignment and pre-start report-generation cutoffs."""
import csv
import io
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ZONE='Etc/GMT-10'


def reports(path):
    rows=[]
    with zipfile.ZipFile(path) as outer:
        for member in outer.namelist():
            match=re.fullmatch(r'PUBLIC_P5MIN_(\d{12})_(\d{14})\.zip',Path(member).name)
            if not match:raise ValueError(f'Unrecognized report filename: {member}')
            generated=pd.Timestamp(pd.to_datetime(match[2],format='%Y%m%d%H%M%S'),tz=ZONE)
            with zipfile.ZipFile(io.BytesIO(outer.read(member))) as inner:
                files=[n for n in inner.namelist() if n.lower().endswith('.csv')]
                if len(files)!=1:raise ValueError('Expected one CSV per report')
                header=None
                for parts in csv.reader(io.StringIO(inner.read(files[0]).decode('utf-8-sig'))):
                    if parts[:3]==['I','P5MIN','REGIONSOLUTION']:header=parts[4:]
                    if parts[:3]!=['D','P5MIN','REGIONSOLUTION']:continue
                    if header is None or len(parts[4:])!=len(header):raise ValueError('Malformed P5 row')
                    r=dict(zip(header,parts[4:]))
                    if r['REGIONID']!='NSW1' or int(r['INTERVENTION'])!=0:continue
                    run=pd.Timestamp(r['RUN_DATETIME'],tz=ZONE)
                    if run!=pd.Timestamp(pd.to_datetime(match[1],format='%Y%m%d%H%M'),tz=ZONE):raise ValueError('Filename/run mismatch')
                    rows.append(dict(run=run,interval=pd.Timestamp(r['INTERVAL_DATETIME'],tz=ZONE),generated=generated,price=float(r['RRP']),report=member))
    result=pd.DataFrame(rows)
    if result.duplicated(['interval','generated']).any():raise ValueError('Ambiguous report versions')
    return result


def aligned_panel(market,points,p5,day,lag_seconds=0):
    stamps=pd.to_datetime(market.timestamp)
    start=pd.Timestamp(day,tz=ZONE);end=start+pd.Timedelta(days=1)
    indices=np.flatnonzero((stamps>start)&(stamps<=end))
    if len(indices)!=288:raise ValueError('Incomplete activity day')
    rows=[]
    for idx in indices:
        offset=idx-6048
        if offset<0 or offset>=len(points):raise ValueError('Forecast origin outside evaluation week')
        t=stamps.iloc[idx];decision=t-pd.Timedelta(minutes=5)
        candidates=p5[(p5.interval==t)&(p5.generated<=decision-pd.Timedelta(seconds=lag_seconds))]
        row=dict(timestamp=str(t),global_index=int(idx),week_offset=int(offset),decision=str(decision),lag_seconds=lag_seconds,
                 actual=float(market.RRP.iloc[idx]),ridge=float(points[offset,0,0]),persistence=float(market.RRP.iloc[idx-1]),
                 previous_day=float(market.RRP.iloc[idx-288]),aemo=np.nan,generated=None,run=None,report=None)
        if len(candidates):
            r=candidates.sort_values('generated').iloc[-1]
            row.update(aemo=float(r.price),generated=str(r.generated),run=str(r.run),report=r.report)
        rows.append(row)
    return pd.DataFrame(rows)


def matched_accounting(market,tr,day,mark):
    stamps=pd.to_datetime(market.timestamp);ts=pd.to_datetime(tr.timestamp)
    start=pd.Timestamp(day,tz=ZONE);end=start+pd.Timedelta(days=1)
    m=market.loc[(stamps>start)&(stamps<=end)]
    a=tr.loc[(ts>start)&(ts<=end)]
    if len(a)!=288 or not np.array_equal(pd.to_datetime(m.timestamp),pd.to_datetime(a.timestamp)):raise ValueError('Accounting interval mismatch')
    cash=float(a.reward_aud.sum());inventory=float(mark*(a.energy_mwh.iloc[-1]-a.energy_before_mwh.iloc[0]))
    return dict(intervals=288,passive_cash_aud=float((m.RRP*np.minimum(m.solar_mw,15)/12).sum()),joint_cash_aud=cash,inventory_mark_aud=inventory,joint_marked_aud=cash+inventory,
                fixed_trace_no_activation_cash_aud=float(a.no_activation_ledger_aud.sum()),
                boundary='No-activation ledger removes interval activation cash/wear only; it is not a re-simulated SOC path or policy.')
