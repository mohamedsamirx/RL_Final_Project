"""Preserve V8 and produce a separately locked corrected information audit."""
from pathlib import Path
import hashlib,json,time
import pandas as pd
import numpy as np
from revisit_information_core import reports,aligned_panel,matched_accounting
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/review_2026_10_30/information_corrected'
REF=ROOT/'reports/mechanism_replication/calendar_01'


def main():
    if OUT.exists():raise RuntimeError('Do not overwrite correction')
    OUT.mkdir(parents=True)
    sources=[Path(__file__),ROOT/'scripts/revisit_information_core.py',ROOT/'scripts/verify_information_revisit.py',REF/'market.csv',REF/'forecast.npz',REF/'joint_1701_trajectory.csv',REF/'fit_metadata.json',ROOT/'data/raw/v8_aemo_p5min_20261026.zip',ROOT/'reports/v8_information_timing/spec.json']
    spec=dict(date='2026-10-30',day='2026-10-26',lags_seconds=[0,60,300],scope='Post-outcome correction; creation timestamps are availability proxies, not verified receipt times',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    (OUT/'execution_lock.json').write_text(json.dumps(dict(spec_sha256=hashlib.sha256((OUT/'spec.json').read_bytes()).hexdigest(),frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2)+'\n')
    market=pd.read_csv(REF/'market.csv',float_precision='round_trip');points=np.load(REF/'forecast.npz')['points'];p5=reports(ROOT/'data/raw/v8_aemo_p5min_20261026.zip')
    p5.to_csv(OUT/'parsed_reports.csv',index=False)
    frames=[];metrics=[]
    for lag in spec['lags_seconds']:
        panel=aligned_panel(market,points,p5,spec['day'],lag);frames.append(panel)
        eligible=panel.aemo.notna()
        for name in ['ridge','persistence','previous_day','aemo']:
            a=panel.loc[eligible,'actual'];f=panel.loc[eligible,name];error=f-a
            metrics.append(dict(lag_seconds=lag,forecast=name,n=len(a),mae=float(abs(error).mean()),rmse=float(np.sqrt(np.mean(error**2))),bias=float(error.mean()),negative_forecasts=int((f<0).sum()),negative_actuals=int((a<0).sum())))
    pd.concat(frames).to_csv(OUT/'panel.csv',index=False);pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    tr=pd.read_csv(REF/'joint_1701_trajectory.csv',float_precision='round_trip');mark=json.loads((REF/'fit_metadata.json').read_text())['terminal_aud_mwh']
    ledger=matched_accounting(market,tr,spec['day'],mark)
    (OUT/'accounting.json').write_text(json.dumps(ledger,indent=2)+'\n')
    print(pd.DataFrame(metrics).to_string(index=False));print(json.dumps(ledger,indent=2))


if __name__=='__main__':main()
