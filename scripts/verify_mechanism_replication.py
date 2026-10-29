"""Raw-formula and frozen-prediction audit of one locked calendar block."""
from pathlib import Path
import argparse
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from verify_signed_advantage import read,near,physics
from solar_bidding.fcas_learning import JointForecaster
from expert_selector_core import causal_context
from inventory_value_core import choose_reserve
from solar_bidding.model import Battery

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mechanism_replication'
EXPERTS=np.array(['energy_only','joint_nominal','q_persistence','fixed_mark'])


def main(index):
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    lock=json.loads((OUT/'lock.json').read_text())
    assert all(digest(ROOT/p)==v for p,v in lock['sources'].items())
    c=json.loads((ROOT/'configs/mechanism_replication.json').read_text()); plant=c['plant_config'];b=plant['battery'];w=c['blocks'][index];f=OUT/w['name']
    frame=read(f/'market.csv');frame.timestamp=pd.to_datetime(frame.timestamp)
    expected=pd.date_range(pd.Timestamp(w['warmup_start'],tz='Etc/GMT-10')+pd.Timedelta(minutes=5),periods=8064,freq='5min')
    assert np.array_equal(frame.timestamp,expected)
    near(frame.solar_mw,frame.SCADAVALUE.clip(lower=0)*20/102,'solar scaling')
    raw=frame.iloc[6048:].reset_index(drop=True);mark=float(frame.RRP.iloc[:4032].median());paths=read(f/'activation_paths.csv')
    for p in c['paths']:
        rng=np.random.default_rng(np.random.SeedSequence([c['activation_salt'],index,p]))
        assert np.array_equal(paths[f'iid_{p}'],(rng.uniform(size=2016)<plant['activation_probability']).astype(float))
    near(pd.to_datetime(paths.timestamp).astype('int64'),raw.timestamp.astype('int64'),'path timestamps',0.)
    points=np.load(f/'forecast.npz')['points'];refit=JointForecaster(frame,plant)
    near(refit.point_cube(frame,6048,8064),points,'causal forecast refit',1e-8)
    ctx,names=causal_context(frame,points,6048,mark);saved=np.load(f/'context.npz')
    near(ctx,saved['context'],'context')
    assert np.array_equal(names,saved['names'])
    bank=read(f/'planning_solver.csv');assert np.array_equal(bank.solve_id,np.arange(len(bank)))
    assert bank.success.all() and np.all(bank.status==0)
    assert bank.relative_gap.between(0,1e-6+1e-12).all()
    offsets=bank.decision_index.to_numpy(int)-6048
    near(bank.forecast_p,points[offsets,0,0],'price issue',0.)
    near(bank.forecast_solar,points[offsets,0,2],'solar issue',0.)
    q=np.where(bank.variant.to_numpy()=='persistence',frame.RAISE6SECRRP.to_numpy()[bank.decision_index.to_numpy(int)-1],points[offsets,0,1])
    near(bank.forecast_q,q,'reserve issue',0.)
    assert np.all(bank.horizon==72)
    def physical_trace(tr,path):
        assert len(tr)==2016
        near(tr.energy_before_mwh.iloc[0],b['initial_mwh'],'initial',0.)
        near(tr.energy_before_mwh.iloc[1:],tr.energy_mwh.iloc[:-1],'SOC chain',0.)
        for saved_col,raw_col in [('price','RRP'),('reserve_price','RAISE6SECRRP'),('solar_mw','solar_mw')]:near(tr[saved_col],raw[raw_col],saved_col,1e-12)
        near(tr.activation_fraction,paths[f'iid_{path}'],'activation',0.)
        e,cash=physics(tr.energy_before_mwh.to_numpy(),*[tr[k].to_numpy() for k in ('charge_mw','discharge_mw','curtail_fraction','enabled_reserve_mw')],raw.RRP.to_numpy(),raw.RAISE6SECRRP.to_numpy(),raw.solar_mw.to_numpy(),paths[f'iid_{path}'].to_numpy(),b)
        near(e,tr.energy_mwh,'SOC');near(cash,tr.reward_aud,'cash')
        return cash-raw.RRP.to_numpy()*np.minimum(raw.solar_mw.to_numpy(),b['connection_mw'])/12+mark*(e-tr.energy_before_mwh.to_numpy())
    baseline={p:physical_trace(read(f/f'joint_{p}_trajectory.csv'),p).sum() for p in c['paths']}
    graph=read(f/'graph.csv'); n=len(graph);child=graph.child.to_numpy(int);mask=child>=0
    assert np.all(child[mask]<np.arange(n)[mask])
    assert np.array_equal(graph.t.to_numpy()[child[mask]],graph.t.to_numpy()[mask]+1)
    assert np.array_equal(graph.path.to_numpy()[child[mask]],graph.path.to_numpy()[mask])
    near(graph.energy.to_numpy()[child[mask]],graph.after.to_numpy()[mask],'graph edge SOC',0.)
    assert np.all(graph.t.to_numpy()[~mask]==2015)
    assert not graph.duplicated(['t','energy','path']).any()
    controls=bank.iloc[graph.solve_id.to_numpy(int)];gr=raw.iloc[graph.t.to_numpy(int)]
    assert np.all(controls.variant=='original') and np.all(controls.reserve_limit==4.)
    assert np.array_equal(controls.decision_index,graph.t+6048)
    near(controls.energy_mwh,graph.energy,'graph query SOC',0.)
    act=np.array([paths[f'iid_{p}'].iloc[t] for p,t in zip(graph.path,graph.t)])
    e,cash=physics(graph.energy.to_numpy(),*[controls[f'control_{i}'].to_numpy() for i in (0,1,2,5)],gr.RRP.to_numpy(),gr.RAISE6SECRRP.to_numpy(),gr.solar_mw.to_numpy(),act,b)
    near(e,graph.after,'graph SOC')
    reward=cash-gr.RRP.to_numpy()*np.minimum(gr.solar_mw.to_numpy(),b['connection_mw'])/12+mark*(e-graph.energy.to_numpy())
    near(reward,graph.reward,'graph reward')
    values=np.r_[graph.value.to_numpy(),0.];near(graph.value,graph.reward.to_numpy()+values[child],'Bellman')
    prefix=np.zeros((25,n+1))
    for h in range(1,25):prefix[h,:-1]=graph.reward.to_numpy()+prefix[h-1,child]
    summary=read(f/'summary.csv');assert len(summary)==27
    max_error=0.
    for family,model_prefix in c['families'].items():
        for seed in c['seeds']:
            learned=joblib.load(ROOT/f'{model_prefix}_{seed}.joblib')
            for path in c['paths']:
                key=f'{family}_{seed}_{path}';tr=read(f/f'{key}_trajectory.csv');choice=read(f/f'{key}_choices.csv');queries=read(f/f'{key}_queries.csv');a=read(f/f'{key}_advantages.csv')
                u=physical_trace(tr,path)
                X=np.column_stack([tr.energy_before_mwh.to_numpy()/20,ctx]);scores=learned.predict(X)
                near(scores,choice[[f'q_{i}' for i in range(4)]],'frozen prediction',1e-9)
                chosen=np.argmax(scores>=scores.max(axis=1,keepdims=True)-1e-9,axis=1)
                assert np.array_equal(EXPERTS[chosen],choice.expert)
                assert np.array_equal(queries.expert,choice.expert)
                actual=bank.iloc[queries.solve_id.to_numpy(int)]
                near(actual.energy_mwh,tr.energy_before_mwh,'policy query SOC',0.)
                assert np.array_equal(actual.decision_index,np.arange(6048,8064))
                assert np.array_equal(actual.variant,np.where(chosen==2,'persistence','original'))
                near(actual.reserve_limit,np.where(np.isin(chosen,[0,3]),0.,4.),'reserve limit',0.)
                for field,i in [('charge_mw',0),('discharge_mw',1),('curtail_fraction',2)]:near(tr[field],actual[f'control_{i}'],field,1e-7)
                reserves=actual.control_5.to_numpy().copy()
                for t in np.flatnonzero(chosen==3):
                    action=actual.iloc[t][[f'control_{i}' for i in range(6)]].to_numpy(float)
                    pp,qq,ss=points[t,0];grid=np.arange(21,dtype=float)
                    reserves[t]=choose_reserve(Battery(**b),tr.energy_before_mwh.iloc[t],action,pp,qq,ss,plant['activation_probability'],grid,mark*(grid-10))[0]
                near(reserves,tr.enabled_reserve_mw,'selected reserve',1e-7)
                bn=a.before_node.to_numpy(int);an=a.after_node.to_numpy(int)
                assert np.array_equal(graph.t.to_numpy()[bn],np.arange(2016)) and an[-1]==-1
                assert np.all(graph.path.to_numpy()[bn]==path)
                near(graph.energy.to_numpy()[bn],tr.energy_before_mwh,'before lookup',0.)
                assert np.array_equal(graph.t.to_numpy()[an[:-1]],np.arange(1,2016))
                assert np.all(graph.path.to_numpy()[an[:-1]]==path)
                near(graph.energy.to_numpy()[an[:-1]],tr.energy_mwh.iloc[:-1],'after lookup',0.)
                full=u+values[an]-values[bn];near(full,a.full_aud,'advantage')
                delta=u.sum()-baseline[path];max_error=max(max_error,near(full.sum(),delta,'weekly identity'))
                sr=summary[(summary.family==family)&(summary.seed==seed)&(summary.path==path)].iloc[0]
                near(sr.delta_aud,delta,'summary delta')
                near(sr.positive_aud,full.clip(min=0).sum(),'positive');near(sr.negative_aud,full.clip(max=0).sum(),'negative')
                for h in (1,12,24):
                    proxy=u+prefix[h-1,an]-prefix[h,bn];near(proxy,a[f'h{h}_aud'],'prefix advantage')
                    near(proxy.sum(),sr[f'h{h}_sum_aud'],'prefix sum')
                    material=(np.arange(2016)<=1992)&(abs(full)>1)&(abs(proxy)>1e-6)
                    assert material.sum()==sr[f'h{h}_material_n']
                    assert ((full*proxy<0)&material).sum()==sr[f'h{h}_opposite_n']
    result=dict(passed=True,trajectories=30,learned_intervals=54432,graph_nodes=n,solver_rows=len(bank),
        max_weekly_identity_error_aud=max_error,frozen_model_predictions_recomputed=True,causal_forecasts_refit_and_compared=True,
        source_hashes_checked=len(lock['sources']),panel_complete=False)
    (f/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--block',type=int,required=True);args=parser.parse_args();main(args.block)
