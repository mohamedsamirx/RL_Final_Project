"""Independent raw CSV join/accounting audit; no producer helper imports."""
from pathlib import Path
import csv,io,zipfile,hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/review_2026_10_30/information_corrected'
REF=ROOT/'reports/mechanism_replication/calendar_01'


def main():
    spec=json.loads((OUT/'spec.json').read_text());lock=json.loads((OUT/'execution_lock.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(OUT/'spec.json')==lock['spec_sha256']
    amendment=json.loads((OUT/'verifier_amendment.json').read_text())
    for source,expected in spec['sources'].items():
        if source=='scripts/verify_information_revisit.py':
            assert sha(OUT/'verifier_frozen.py')==expected
            assert sha(ROOT/source)==amendment['revised_sha256']
        else:assert sha(ROOT/source)==expected
    candidates={};raw_count=0
    with zipfile.ZipFile(ROOT/'data/raw/v8_aemo_p5min_20261026.zip') as outer:
        for filename in outer.namelist():
            generated=pd.to_datetime(filename.rsplit('_',1)[-1].removesuffix('.zip'),format='%Y%m%d%H%M%S').tz_localize('Etc/GMT-10')
            with zipfile.ZipFile(io.BytesIO(outer.read(filename))) as inner:
                schema=None
                for row in csv.reader(io.TextIOWrapper(inner.open(inner.namelist()[0]),encoding='utf-8-sig')):
                    if row[0]=='C' and len(row)>=7 and row[1]=='NEMP.WORLD':
                        assert pd.Timestamp(row[5]+' '+row[6],tz='Etc/GMT-10')==generated
                    if row[:3]==['I','P5MIN','REGIONSOLUTION']:schema=row[4:]
                    if row[:3]!=['D','P5MIN','REGIONSOLUTION']:continue
                    assert schema and len(row[4:])==len(schema)
                    fields=dict(zip(schema,row[4:]))
                    if fields['REGIONID']!='NSW1' or fields['INTERVENTION']!='0':continue
                    interval=pd.Timestamp(fields['INTERVAL_DATETIME'],tz='Etc/GMT-10')
                    candidates.setdefault(interval,[]).append((generated,float(fields['RRP']),filename,pd.Timestamp(fields['RUN_DATETIME'],tz='Etc/GMT-10')));raw_count+=1
    read=lambda p:pd.read_csv(p,float_precision='round_trip')
    panel=read(OUT/'panel.csv');market=read(REF/'market.csv');ts=pd.to_datetime(market.timestamp);points=np.load(REF/'forecast.npz')['points']
    start=pd.Timestamp(spec['day'],tz='Etc/GMT-10');day_indices=np.flatnonzero((ts>start)&(ts<=start+pd.Timedelta(days=1)))
    assert len(day_indices)==288 and len(panel)==864
    for lag in spec['lags_seconds']:
        part=panel[panel.lag_seconds==lag];assert len(part)==288
        for row,idx in zip(part.itertuples(),day_indices):
            assert pd.Timestamp(row.timestamp)==ts.iloc[idx]
            assert row.global_index==idx and row.week_offset==idx-6048
            assert row.ridge==points[idx-6048,0,0] and row.actual==market.RRP.iloc[idx]
            assert row.persistence==market.RRP.iloc[idx-1] and row.previous_day==market.RRP.iloc[idx-288]
            deadline=ts.iloc[idx]-pd.Timedelta(minutes=5,seconds=lag)
            eligible=[r for r in candidates.get(ts.iloc[idx],[]) if r[0]<=deadline]
            if not eligible:assert np.isnan(row.aemo)
            else:
                expected=max(eligible,key=lambda r:r[0])
                assert row.aemo==expected[1] and row.report==expected[2]
                assert pd.Timestamp(row.generated)==expected[0] and pd.Timestamp(row.run)==expected[3]
    metrics=read(OUT/'metrics.csv')
    for r in metrics.itertuples():
        part=panel[(panel.lag_seconds==r.lag_seconds)&panel.aemo.notna()];x=part[r.forecast]-part.actual
        assert r.n==len(part)
        for a,b in [(r.mae,abs(x).mean()),(r.rmse,np.sqrt(np.mean(x*x))),(r.bias,x.mean())]:assert abs(a-b)<1e-10
        assert r.negative_forecasts==int((part[r.forecast]<0).sum()) and r.negative_actuals==int((part.actual<0).sum())
    ledger=json.loads((OUT/'accounting.json').read_text());tr=read(REF/'joint_1701_trajectory.csv');trts=pd.to_datetime(tr.timestamp)
    a=tr.loc[(trts>start)&(trts<=start+pd.Timedelta(days=1))];m=market.iloc[day_indices];mark=json.loads((REF/'fit_metadata.json').read_text())['terminal_aud_mwh']
    assert np.array_equal(pd.to_datetime(a.timestamp),pd.to_datetime(m.timestamp))
    cash=float(a.reward_aud.sum());inventory=float(mark*(a.energy_mwh.iloc[-1]-a.energy_before_mwh.iloc[0]))
    checks={'joint_cash_aud':cash,'inventory_mark_aud':inventory,'joint_marked_aud':cash+inventory,'passive_cash_aud':float(np.sum(m.RRP*np.minimum(m.solar_mw,15)/12)),
            'fixed_trace_no_activation_cash_aud':float(np.sum(a.reward_aud-a.price*a.activation_energy_mwh+a.activation_energy_mwh))}
    for key,value in checks.items():assert abs(ledger[key]-value)<1e-8,key
    result=dict(passed=True,raw_nonintervention_rows=raw_count,activity_day_intervals=288,panel_rows=864,source_hashes=len(spec['sources']),
                independent_raw_archive_join=True,global_origin_mapping_checked=True,report_generation_deadlines_checked=True,matched_accounting_checked=True,
                limitation='Generation timestamps plus delays are proxies; actual receipt-time availability remains unverified.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
