"""Fixed calendar-panel acquisition, frozen-policy replay and signed accounting."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import time
import joblib
import numpy as np
import pandas as pd
from download_expanded import acquire
from solar_bidding.data import clean_prices
from solar_bidding.model import Battery
from solar_bidding.fcas import execute_joint
from solar_bidding.fcas_learning import JointForecaster
from expert_selector_core import causal_context
from run_expert_selector import rollout
from reserve_validation_core import Planner
from signed_advantage_core import SuffixGraph,stage,advantage

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mechanism_replication'
CONFIG=ROOT/'configs/mechanism_replication.json'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def verify_lock():
    spec=json.loads((OUT/'lock.json').read_text())
    assert all(sha(ROOT/p)==v for p,v in spec['sources'].items()),'Frozen source changed'
    return spec


def lock():
    assert not (OUT/'lock.json').exists(),'Do not overwrite the lock'
    c=json.loads(CONFIG.read_text())
    exposure=json.loads((OUT/'exposure_before_acquisition.json').read_text())
    assert exposure['eligible_starts']==['2026-10-22']
    files=list((ROOT/'scripts').glob('*.py'))+list((ROOT/'src/solar_bidding').glob('*.py'))
    files += [CONFIG,ROOT/'docs/mechanism_replication_protocol.md',OUT/'exposure_before_acquisition.json']
    files += [ROOT/f'{prefix}_{s}.joblib' for prefix in c['families'].values() for s in c['seeds']]
    write(OUT/'lock.json',dict(frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))},
        scope='Private repository execution lock, not external preregistration; frozen before new acquisition'))


def run(index,closed_through):
    verify_lock(); c=json.loads(CONFIG.read_text()); plant=c['plant_config']; w=c['blocks'][index]
    last=pd.Timestamp(w['test_end_exclusive'])-pd.Timedelta(days=1)
    if last>pd.Timestamp(closed_through):raise RuntimeError('Future block not closed: no acquisition')
    folder=OUT/w['name']; folder.mkdir()
    write(folder/'execution.json',dict(block=w,closed_through=closed_through,lock_sha256=sha(OUT/'lock.json')))
    entries=[]; records={'prices':[],'solar':[]}
    try:
        for day in pd.date_range(w['warmup_start'],periods=28):
            for kind in ('prices','solar'):
                kind,rows,entry=acquire((day,kind,plant['region'],plant['duid']))
                entries.append(entry); records[kind].extend(rows)
            print('acquired',str(day.date()),flush=True)
        frame=clean_prices(pd.DataFrame(records['prices'])).drop(columns='solar_mw')
        solar=pd.DataFrame(records['solar'])
        solar['timestamp']=pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize('Etc/GMT-10')
        assert not solar.timestamp.duplicated().any(),'Duplicate SCADA'
        frame=frame.merge(solar[['timestamp','SCADAVALUE']],on='timestamp',how='left',validate='one_to_one')
        expected=pd.date_range(pd.Timestamp(w['warmup_start'],tz='Etc/GMT-10')+pd.Timedelta(minutes=5),periods=8064,freq='5min')
        assert len(frame)==8064 and np.array_equal(frame.timestamp,expected),'Missing/extra grid rows'
        assert np.isfinite(frame[['RRP','RAISE6SECRRP','SCADAVALUE']]).all().all(),'Missing/nonfinite signals'
        frame['solar_mw']=frame.SCADAVALUE.clip(lower=0)*plant['solar_capacity_mw']/102
        frame.to_csv(folder/'market.csv',index=False)
        write(folder/'quality.json',dict(rows=len(frame),first=str(frame.timestamp.iloc[0]),last=str(frame.timestamp.iloc[-1]),
            missing_intervals=0,duplicate_intervals=0,negative_scada_clipped=int((frame.SCADAVALUE<0).sum()),interpolation=False))
    except Exception as exc:
        write(folder/'data_failure.json',dict(error=repr(exc),status='unavailable',dates=w,replacement=None))
        raise
    finally:
        write(folder/'raw_manifest.json',entries)
    model=JointForecaster(frame,plant); points=model.point_cube(frame,6048,len(frame))
    mark=float(frame.RRP.iloc[:4032].median()); pq=frame.RAISE6SECRRP.iloc[6047:-1].to_numpy()
    np.savez_compressed(folder/'forecast.npz',points=points,weights=model.initial_weights)
    write(folder/'fit_metadata.json',dict(train_end_exclusive=4032,last_training_target=4031,test_start=6048,
          training_last_timestamp=str(frame.timestamp.iloc[4031]),terminal_aud_mwh=mark,selector_refit=False,forecast_refit_on_context_or_test=False))
    context,names=causal_context(frame,points,6048,mark)
    np.savez_compressed(folder/'context.npz',context=context,names=np.array(names))
    paths={}
    for p in c['paths']:
        rng=np.random.default_rng(np.random.SeedSequence([c['activation_salt'],index,p]))
        paths[p]=(rng.uniform(size=2016)<plant['activation_probability']).astype(float)
    pd.DataFrame(dict(timestamp=frame.timestamp.iloc[6048:].astype(str).to_numpy(),**{f'iid_{p}':a for p,a in paths.items()})).to_csv(folder/'activation_paths.csv',index=False)
    planner=Planner(Battery(**plant['battery']),points,pq,6048,mark)
    original_query=planner.query
    def bounded_query(*args):
        if len(planner.rows)>=c['max_solver_rows']:raise RuntimeError('Frozen solver resource cap')
        return original_query(*args)
    planner.query=bounded_query
    trajectories={}; metrics=[]
    try:
        for path in c['paths']:
            tr,daily,queries,choices,metric=rollout(frame,plant,planner,context,mark,paths[path],fixed_expert='joint_nominal')
            prefix=f'joint_{path}'
            for name,data in [('trajectory',tr),('queries',queries),('daily',daily)]:data.to_csv(folder/f'{prefix}_{name}.csv',index=False)
            trajectories[('joint',0,path)]=tr;metrics.append(dict(family='joint',seed=0,path=path,**metric))
            print(prefix,'solves',len(planner.rows),flush=True)
        for family,prefix in c['families'].items():
            for seed in c['seeds']:
                learned=joblib.load(ROOT/f'{prefix}_{seed}.joblib')
                for path in c['paths']:
                    tr,daily,queries,choices,metric=rollout(frame,plant,planner,context,mark,paths[path],model=learned)
                    key=f'{family}_{seed}_{path}'
                    for name,data in [('trajectory',tr),('queries',queries),('choices',choices),('daily',daily)]:data.to_csv(folder/f'{key}_{name}.csv',index=False)
                    trajectories[(family,seed,path)]=tr;metrics.append(dict(family=family,seed=seed,path=path,**metric))
                    print(key,'solves',len(planner.rows),flush=True)
        raw=frame.iloc[6048:].reset_index(drop=True);b=planner.b
        def step(t,e,p):
            action,sid,_=planner.query(6048+t,e,4.,'original');r=raw.iloc[t]
            delivery=execute_joint(b,e,action,float(r.RRP),float(r.RAISE6SECRRP),float(r.solar_mw),paths[p][t])
            return stage(delivery['reward_aud'],float(r.RRP),float(r.solar_mw),e,delivery['energy_mwh'],mark,b.connection_mw),delivery['energy_mwh'],sid
        graph=SuffixGraph(2016,step);base={p:graph.value(graph.get(0,b.initial_mwh,p)) for p in c['paths']}
        summaries=[]
        for (family,seed,path),tr in trajectories.items():
            if family=='joint':continue
            rows=[]
            for t,r in enumerate(tr.itertuples()):
                before=graph.get(t,r.energy_before_mwh,path);after=graph.get(t+1,r.energy_mwh,path)
                u=stage(r.reward_aud,r.price,r.solar_mw,r.energy_before_mwh,r.energy_mwh,mark,b.connection_mw)
                rows.append(dict(t=t,before_node=before,after_node=after,stage_aud=u,full_aud=advantage(graph,before,after,u),
                                 **{f'h{h}_aud':advantage(graph,before,after,u,h) for h in (1,12,24)}))
            result=pd.DataFrame(rows);result.to_csv(folder/f'{family}_{seed}_{path}_advantages.csv',index=False)
            delta=float(result.stage_aud.sum()-base[path]);error=float(result.full_aud.sum()-delta)
            assert abs(error)<1e-6
            summary=dict(family=family,seed=seed,path=path,delta_aud=delta,identity_error_aud=error,
                positive_aud=float(result.full_aud.clip(lower=0).sum()),negative_aud=float(result.full_aud.clip(upper=0).sum()))
            for h in (1,12,24):
                proxy=result[f'h{h}_aud'];material=(result.t<=1992)&(result.full_aud.abs()>1)&(proxy.abs()>1e-6)
                summary.update({f'h{h}_sum_aud':float(proxy.sum()),f'h{h}_material_n':int(material.sum()),f'h{h}_opposite_n':int(((result.full_aud*proxy<0)&material).sum())})
            summaries.append(summary);print('accounted',family,seed,path,'nodes',len(graph.nodes),'solves',len(planner.rows),flush=True)
        pd.DataFrame([asdict(n) for n in graph.nodes]).to_csv(folder/'graph.csv',index=False)
        pd.DataFrame(summaries).to_csv(folder/'summary.csv',index=False)
    finally:
        pd.DataFrame(planner.rows).to_csv(folder/'planning_solver.csv',index=False)
        pd.DataFrame(metrics).to_csv(folder/'metrics.csv',index=False)
    verify_lock()
    write(folder/'COMPLETE.json',dict(trajectories=30,learned_policy_intervals=54432,source_hashes_unchanged=True,
          complete_panel=False,panel_blocks=8,completed_block=index+1))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--lock',action='store_true');parser.add_argument('--block',type=int);parser.add_argument('--closed-through',default='2026-10-28');args=parser.parse_args()
    if args.lock:lock()
    elif args.block is not None:run(args.block,args.closed_through)
    else:parser.error('Choose --lock or --block')
