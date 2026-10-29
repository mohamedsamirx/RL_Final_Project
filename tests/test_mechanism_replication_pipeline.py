"""End-to-end synthetic smoke, never market evidence or optimizer validation."""
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_full_pipeline_with_synthetic_idle_controller(tmp_path,monkeypatch):
    run=importlib.import_module('run_mechanism_replication')
    audit=importlib.import_module('verify_mechanism_replication')
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/mechanism_replication.json').read_text())
    (tmp_path/'configs').mkdir();cf=tmp_path/'configs/mechanism_replication.json';cf.write_text(json.dumps(config))
    out=tmp_path/'reports/mechanism_replication';out.mkdir(parents=True)
    (out/'lock.json').write_text(json.dumps({'sources':{}}))
    monkeypatch.setattr(run,'ROOT',tmp_path);monkeypatch.setattr(run,'OUT',out);monkeypatch.setattr(run,'CONFIG',cf)
    monkeypatch.setattr(audit,'ROOT',tmp_path);monkeypatch.setattr(audit,'OUT',out)
    monkeypatch.setattr(run,'verify_lock',lambda:None)
    def acquire(job):
        day,kind,_,_=job
        stamps=pd.date_range(day+pd.Timedelta(minutes=5),periods=288,freq='5min')
        if kind=='prices':
            rows=[dict(SETTLEMENTDATE=str(t),INTERVENTION=0,RRP=10.,RAISE6SECRRP=1.) for t in stamps]
        else:rows=[dict(SETTLEMENTDATE=str(t),SCADAVALUE=0.) for t in stamps]
        return kind,rows,{'url':'synthetic://fixture','selected_rows':288}
    monkeypatch.setattr(run,'acquire',acquire)
    class Forecast:
        def __init__(self,frame,c):self.initial_weights=np.array([0.])
        def point_cube(self,frame,start,end):
            result=np.zeros((end-start,72,3));result[:,:,0]=10.;result[:,:,1]=1.;return result
    monkeypatch.setattr(run,'JointForecaster',Forecast);monkeypatch.setattr(audit,'JointForecaster',Forecast)
    class Idle:
        def predict(self,X):return np.tile([0.,1.,0.,0.],(len(X),1))
    monkeypatch.setattr(run.joblib,'load',lambda p:Idle())
    class Planner:
        def __init__(self,b,points,pq,start,terminal):
            self.b=b;self.points=points;self.start=start;self.rows=[];self.cache={}
        def query(self,t,e,limit,variant):
            key=(t,float(e).hex(),limit,variant)
            action=np.array([0.,0.,0.,e,0.,0.])
            if key in self.cache:return action,self.cache[key],True
            sid=len(self.rows);self.cache[key]=sid
            self.rows.append(dict(solve_id=sid,decision_index=t,energy_mwh=e,energy_hex=float(e).hex(),
                reserve_limit=limit,variant=variant,horizon=72,forecast_p=10.,forecast_q=1.,forecast_solar=0.,
                success=True,status=0,relative_gap=0.,**{f'control_{i}':float(v) for i,v in enumerate(action)}))
            return action,sid,False
    monkeypatch.setattr(run,'Planner',Planner)
    run.run(0,'2026-10-28');audit.main(0)
    verified=json.loads((out/'calendar_01/verification.json').read_text())
    assert verified['passed'] and verified['trajectories']==30
    summary=pd.read_csv(out/'calendar_01/summary.csv')
    assert len(summary)==27 and np.all(summary.delta_aud==0.)
    assert np.all(summary.h24_material_n==0)
