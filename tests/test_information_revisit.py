from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from revisit_information_core import aligned_panel,matched_accounting


def test_global_offset_and_pre_start_cutoff():
    ts=pd.date_range('2026-10-01 00:05',periods=8064,freq='5min',tz='Etc/GMT-10')
    market=pd.DataFrame(dict(timestamp=ts,RRP=np.arange(8064),solar_mw=0.))
    points=np.zeros((2016,72,3));points[:,0,0]=np.arange(2016)+100000
    target=pd.Timestamp('2026-10-26 00:05',tz='Etc/GMT-10')
    p5=pd.DataFrame([dict(interval=target,generated=target-pd.Timedelta(minutes=5,seconds=1),run=target-pd.Timedelta(minutes=5),price=77.,report='early'),
                     dict(interval=target,generated=target-pd.Timedelta(minutes=4,seconds=30),run=target,price=999.,report='late')])
    panel=aligned_panel(market,points,p5,'2026-10-26')
    assert panel.week_offset.iloc[0]==1152 and panel.ridge.iloc[0]==101152
    assert panel.aemo.iloc[0]==77. and panel.report.iloc[0]=='early'
    assert panel.timestamp.iloc[-1]=='2026-10-27 00:00:00+10:00'
    assert aligned_panel(market,points,p5,'2026-10-26',60).aemo.isna().all()


def test_accounting_uses_same_day_and_inventory_change():
    ts=pd.date_range('2026-10-25 00:05',periods=576,freq='5min',tz='Etc/GMT-10')
    market=pd.DataFrame(dict(timestamp=ts,RRP=12.,solar_mw=2.))
    tr=pd.DataFrame(dict(timestamp=ts,reward_aud=np.r_[np.full(288,1000.),np.full(288,3.)],no_activation_ledger_aud=2.,energy_mwh=11.,energy_before_mwh=10.))
    result=matched_accounting(market,tr,'2026-10-26',5.)
    assert result['joint_cash_aud']==864. and result['joint_marked_aud']==869.
    assert result['passive_cash_aud']==576.
