"""Separate raw-formula audit. Does not import the diagnostic or its math helpers."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/signed_advantage'


def read(p):
    return pd.read_csv(p, float_precision='round_trip')


def near(a,b,label,tol=1e-6):
    error = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    if error > tol or not np.isfinite(error):
        raise AssertionError((label,error))
    return error


def physics(e,c,d,f,r,p,q,s,a,b):
    c,d,r = [np.where(np.abs(x)<1e-7,0.,x) for x in (c,d,r)]
    f = np.clip(f,0,1)
    nominal = e + b['eta_charge']*c/12 - d/(12*b['eta_discharge'])
    curtailed = np.maximum.reduce([s*f,s+d-c+r-b['connection_mw'],np.zeros_like(s)])
    export = s-curtailed+d-c
    assert np.min(np.stack([c,d,r]))>=0
    assert np.all(~((c>1e-6)&(d+r>1e-6)))
    assert np.max(np.maximum(c,d+r))<=b['power_mw']+1e-6
    assert nominal.min()>=-1e-6 and nominal.max()<=b['capacity_mwh']+1e-6
    assert np.min(nominal-r/(12*b['eta_discharge']))>=-1e-6
    assert np.max(curtailed-s)<=1e-6
    assert export.min()>=-b['connection_mw']-1e-6
    after = np.clip(nominal-r*a/(12*b['eta_discharge']),0,b['capacity_mwh'])
    cash = p*(export+r*a)/12 + q*r/12 - b['degradation_aud_mwh']*(c+d+r*a)/12
    return after,cash


def main():
    spec = json.loads((OUT/'spec.json').read_text())
    lock = json.loads((OUT/'execution_lock.json').read_text())
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(OUT/'spec.json')==lock['spec_sha256']
    amendment_path=OUT/'audit_amendment.json'
    amendment=json.loads(amendment_path.read_text()) if amendment_path.exists() else None
    for source, expected in spec['sources'].items():
        if source == 'scripts/verify_signed_advantage.py' and amendment is not None:
            assert digest(OUT/'verify_signed_advantage_frozen.py') == expected == amendment['original_sha256']
            assert digest(ROOT/source) == amendment['revised_sha256']
        else:
            assert digest(ROOT/source) == expected
    c=json.loads((ROOT/'configs/expert_selector.json').read_text()); b=c['battery']
    block=c['validation']; base=ROOT/block['baseline_dir']
    market=read(ROOT/block['market']); mark=float(market.RRP.iloc[:4032].median())
    market=market.iloc[6048:].reset_index(drop=True); paths=read(ROOT/block['activation_path'])
    g=read(OUT/'graph.csv'); bank=read(OUT/'planning_solver.csv'); original=read(base/'planning_solver.csv')
    assert np.array_equal(bank.solve_id,np.arange(len(bank)))
    for col in original.columns:
        if original[col].dtype.kind in 'fiu':
            near(bank[col].iloc[:len(original)],original[col],f'bank prefix {col}',0.)
        else:
            assert np.array_equal(bank[col].iloc[:len(original)],original[col])
    assert not g.duplicated(['t','energy','path']).any()
    ids=g.solve_id.to_numpy(int); controls=bank.iloc[ids]
    assert np.array_equal(controls.decision_index,g.t+6048)
    assert np.array_equal(controls.energy_hex,np.array([float(e).hex() for e in g.energy]))
    assert np.all(controls.reserve_limit==4.) and np.all(controls.variant=='original')
    rows=market.iloc[g.t.to_numpy(int)]
    activation=np.array([paths[f'iid_{p}'].iloc[t] for p,t in zip(g.path,g.t)])
    after,cash=physics(g.energy.to_numpy(),*[controls[f'control_{i}'].to_numpy() for i in (0,1,2,5)],
                       rows.RRP.to_numpy(),rows.RAISE6SECRRP.to_numpy(),rows.solar_mw.to_numpy(),activation,b)
    errors={'graph_soc':near(after,g.after,'graph SOC')}
    reward=cash-rows.RRP.to_numpy()*np.minimum(rows.solar_mw.to_numpy(),b['connection_mw'])/12+mark*(after-g.energy.to_numpy())
    errors['graph_reward']=near(reward,g.reward,'graph reward')
    child=g.child.to_numpy(int); nonterminal=child>=0
    assert np.array_equal(g.t.to_numpy()[child[nonterminal]],g.t.to_numpy()[nonterminal]+1)
    assert np.array_equal(g.path.to_numpy()[child[nonterminal]],g.path.to_numpy()[nonterminal])
    near(g.energy.to_numpy()[child[nonterminal]],g.after.to_numpy()[nonterminal],'child SOC',0.)
    assert np.all(g.t.to_numpy()[~nonterminal]==2015)
    values=np.r_[g.value.to_numpy(),0.]; rewards=np.r_[g.reward.to_numpy(),0.]
    errors['bellman']=near(g.value,g.reward.to_numpy()+values[child],'Bellman')
    # Prefixes via a different recursion: dynamic tables in increasing node order.
    # Every child was appended before its parent in the iterative graph builder.
    assert np.all(child[nonterminal]<np.arange(len(g))[nonterminal])
    prefix=np.zeros((25,len(g)+1))
    for h in range(1,25):
        prefix[h,:-1]=g.reward.to_numpy()+prefix[h-1,child]
    summary=read(OUT/'summary.csv'); assert len(summary)==27
    for row in summary.itertuples():
        prefix_name=spec['families'][row.family]
        tr=read(ROOT/f'reports/{prefix_name}_{row.seed}_iid_{row.path}_trajectory.csv')
        result=read(OUT/f'{row.family}_{row.seed}_{row.path}.csv')
        assert len(tr)==len(result)==2016
        near(tr.energy_before_mwh.iloc[1:],tr.energy_mwh.iloc[:-1],'trajectory chain',0.)
        near(tr.energy_before_mwh.iloc[0],b['initial_mwh'],'initial SOC',0.)
        for saved,raw in [('price','RRP'),('reserve_price','RAISE6SECRRP'),('solar_mw','solar_mw')]:
            near(tr[saved],market[raw],saved,1e-12)
        near(tr.activation_fraction,paths[f'iid_{row.path}'],'activation',0.)
        e,cash=physics(tr.energy_before_mwh.to_numpy(),*[tr[k].to_numpy() for k in ('charge_mw','discharge_mw','curtail_fraction','enabled_reserve_mw')],
            market.RRP.to_numpy(),market.RAISE6SECRRP.to_numpy(),market.solar_mw.to_numpy(),paths[f'iid_{row.path}'].to_numpy(),b)
        near(e,tr.energy_mwh,'policy SOC'); near(cash,tr.reward_aud,'policy cash')
        u=cash-market.RRP.to_numpy()*np.minimum(market.solar_mw.to_numpy(),b['connection_mw'])/12+mark*(e-tr.energy_before_mwh.to_numpy())
        near(u,result.stage_aud,'stage')
        bn=result.before_node.to_numpy(int); an=result.after_node.to_numpy(int)
        assert np.array_equal(g.t.to_numpy()[bn],np.arange(2016))
        assert np.all(g.path.to_numpy()[bn]==row.path)
        near(g.energy.to_numpy()[bn],tr.energy_before_mwh,'before lookup',0.)
        assert an[-1]==-1
        assert np.array_equal(g.t.to_numpy()[an[:-1]],np.arange(1,2016))
        assert np.all(g.path.to_numpy()[an[:-1]]==row.path)
        near(g.energy.to_numpy()[an[:-1]],tr.energy_mwh.iloc[:-1],'after lookup',0.)
        full=u+values[an]-values[bn]; near(full,result.full_aud,'full advantage')
        ref=read(base/f'joint_nominal_iid_{row.path}_trajectory.csv')
        delta=float(tr.reward_aud.sum()-ref.reward_aud.sum()+mark*(tr.energy_mwh.iloc[-1]-ref.energy_mwh.iloc[-1]))
        near(full.sum(),delta,'weekly identity')
        near(row.delta_aud,delta,'summary delta')
        near(row.positive_aud,full.clip(min=0).sum(),'positive'); near(row.negative_aud,full.clip(max=0).sum(),'negative')
        for h in (1,12,24):
            short=u+prefix[h-1,an]-prefix[h,bn]
            near(short,result[f'h{h}_aud'],'short proxy')
            near(short.sum(),getattr(row,f'h{h}_sum_aud'),'short sum')
            near((full-short).sum(),getattr(row,f'h{h}_correction_aud'),'correction')
            material=(np.arange(2016)<=1992)&(np.abs(full)>1)&(np.abs(short)>1e-6)
            assert material.sum()==getattr(row,f'h{h}_material_comparable')
            assert ((full*short<0)&material).sum()==getattr(row,f'h{h}_material_sign_disagreements')
    assert len(summary)*2016==54432
    write={'passed':True,'trajectories':27,'policy_intervals':54432,'graph_nodes':len(g),
           'source_hashes_checked':len(spec['sources']),'errors_aud_or_mwh':errors,
           'boundary':'Separate arithmetic implementation; not independent data or scientific replication'}
    (OUT/'verification.json').write_text(json.dumps(write,indent=2)+'\n')
    print(json.dumps(write,indent=2))


if __name__=='__main__':
    main()
