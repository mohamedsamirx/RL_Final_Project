"""Locked development of finite-horizon fitted-Q selection over feasible experts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import time
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from solar_bidding.model import Battery
from solar_bidding.fcas import execute_joint
from solar_bidding.scenario import empirical_cvar
from reserve_validation_core import Planner
from expert_selector_core import (EXPERTS, causal_context, observations, expert_action,
    shaped_reward, fqi_fit, greedy_choice)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/expert_selector'
START=6048


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def load_block(block):
    frame=pd.read_csv(ROOT/block['market'])
    frame.timestamp=pd.to_datetime(frame.timestamp)
    with np.load(ROOT/block['forecast']) as z:
        points=z['points'].copy()
    terminal=float(frame.RRP.iloc[:4032].median())
    previous_q=frame.RAISE6SECRRP.iloc[START-1:len(frame)-1].to_numpy()
    paths=pd.read_csv(ROOT/block['activation_path'])
    context,names=causal_context(frame,points,START,terminal)
    assert len(frame)==8064 and len(points)==len(context)==2016
    assert np.array_equal(paths.timestamp.astype(str),frame.timestamp.iloc[START:].astype(str))
    return frame,points,previous_q,terminal,paths,context,names


def summarize(tr,terminal,b):
    daily=[]
    for i in range(0,len(tr),288):
        part=tr.iloc[i:i+288]
        cash=float(part.reward_aud.sum())
        mark=terminal*(part.energy_mwh.iloc[-1]-part.energy_before_mwh.iloc[0])
        passive=float((part.price*np.minimum(part.solar_mw,b.connection_mw)/12).sum())
        daily.append(dict(start=str(part.timestamp.iloc[0]),cash_aud=cash,inventory_mark_aud=mark,
            passive_solar_aud=passive,net_value_aud=cash+mark,incremental_value_aud=cash+mark-passive))
    daily=pd.DataFrame(daily)
    result=dict(net_value_aud=float(daily.net_value_aud.sum()),cash_aud=float(tr.reward_aud.sum()),
        inventory_mark_aud=terminal*(tr.energy_mwh.iloc[-1]-b.initial_mwh),
        final_energy_mwh=float(tr.energy_mwh.iloc[-1]),capacity_cash_aud=float(tr.capacity_cash_aud.sum()),
        activation_cash_aud=float(tr.activation_energy_cash_aud.sum()),activation_mwh=float(tr.activation_energy_mwh.sum()),
        degradation_aud=float(tr.degradation_aud.sum()),enabled_capacity_mw_h=float(tr.enabled_reserve_mw.sum()/12),
        worst_daily_incremental_aud=float(daily.incremental_value_aud.min()),
        daily_cvar_loss_75_aud=empirical_cvar(-daily.incremental_value_aud,.75),intervals=len(tr))
    return daily,result


def rollout(frame,c,planner,context,terminal,activation,model=None,no_soc=False,fixed_expert=None):
    b=planner.b
    energy=b.initial_mwh
    rows,queries,choices=[],[],[]
    for i,t in enumerate(range(START,len(frame))):
        before=energy
        if fixed_expert is None:
            x=observations(context[i],energy)
            score=model.predict(x[:,1:] if no_soc else x)[0]
            expert=EXPERTS[greedy_choice(score)]
            ranked=np.sort(score)
            choices.append(dict(decision_index=t,energy_mwh=energy,expert=expert,
                score_gap=float(ranked[-1]-ranked[-2]),**{f'q_{j}':float(q) for j,q in enumerate(score)}))
        else:
            expert=fixed_expert
        action,identity,hit,info=expert_action(planner,t,energy,expert,terminal,c['activation_probability'])
        row=execute_joint(b,energy,action,float(frame.RRP.iloc[t]),float(frame.RAISE6SECRRP.iloc[t]),
                          float(frame.solar_mw.iloc[t]),float(activation[i]))
        row['timestamp']=str(frame.timestamp.iloc[t])
        rows.append(row)
        energy=row['energy_mwh']
        queries.append(dict(decision_index=t,energy_mwh=before,energy_hex=float(before).hex(),expert=expert,
            solve_id=identity,cache_hit=hit,**info))
    tr=pd.DataFrame(rows)
    daily,result=summarize(tr,terminal,b)
    result.update(requested_full_intervals=int(np.sum(activation)),switches=sum(a['expert']!=b_['expert'] for a,b_ in zip(choices[1:],choices[:-1])),
                  new_solves=sum(not r['cache_hit'] for r in queries),policy_intervals=len(rows))
    return tr,daily,pd.DataFrame(queries),pd.DataFrame(choices),result


def build_training_window(window_id,c):
    block=c['train_windows'][window_id]
    folder=OUT/'training'/block['name']
    folder.mkdir(parents=True)
    frame,points,previous_q,terminal,paths,context,names=load_block(block)
    b=Battery(**c['battery'])
    planner=Planner(b,points,previous_q,START,terminal)
    actual=frame.iloc[START:START+2015]
    rare=(np.abs(actual.RRP.to_numpy())>=c['rare_absolute_energy_price']) | (actual.RAISE6SECRRP.to_numpy()>=c['rare_reserve_price'])
    prop=np.where(rare,1.,c['origin_probability'])
    draws=np.random.default_rng(np.random.SeedSequence([c['sampling_seed'],window_id])).uniform(size=2015)
    included=draws<prop
    sample=pd.DataFrame(dict(offset=np.arange(2015),decision_index=START+np.arange(2015),rare=rare,
                             inclusion_probability=prop,uniform_draw=draws,included=included))
    sample.to_csv(folder/'sampling.csv',index=False)
    data={name:[] for name in ['X','next_context','next_soc','reward','controls','weight','origin','energy','window_id']}
    queries=[]
    for i in np.flatnonzero(included):
        t=START+int(i)
        for energy in c['energy_grid_mwh']:
            controls,returns,next_energy=[],[],[]
            state_id=len(data['X'])
            for expert in EXPERTS:
                action,identity,hit,info=expert_action(planner,t,float(energy),expert,terminal,c['activation_probability'])
                outcomes=[execute_joint(b,float(energy),action,float(frame.RRP.iloc[t]),float(frame.RAISE6SECRRP.iloc[t]),
                                       float(frame.solar_mw.iloc[t]),activation) for activation in [0.,1.]]
                controls.append(action)
                next_energy.append([o['energy_mwh'] for o in outcomes])
                returns.append([shaped_reward(o['reward_aud'],float(frame.RRP.iloc[t]),float(frame.solar_mw.iloc[t]),
                    float(energy),o['energy_mwh'],terminal,scale=c['reward_scale_aud']) for o in outcomes])
                queries.append(dict(state_id=state_id,decision_index=t,energy_mwh=energy,energy_hex=float(energy).hex(),
                                    expert=expert,solve_id=identity,cache_hit=hit,**info))
            data['X'].append(observations(context[i],energy)[0])
            data['next_context'].append(context[i+1])
            data['next_soc'].append(next_energy)
            data['reward'].append(returns)
            data['controls'].append(controls)
            data['weight'].append(1./prop[i])
            data['origin'].append(t)
            data['energy'].append(energy)
            data['window_id'].append(window_id)
        if int(i)%100==0:
            print('DATASET',block['name'],int(i),len(data['X']),flush=True)
    arrays={name:np.asarray(values) for name,values in data.items()}
    np.savez_compressed(folder/'dataset.npz',**arrays)
    pd.DataFrame(queries).to_csv(folder/'teacher_queries.csv',index=False)
    write_json(folder/'features.json',dict(names=['soc_fraction',*names],terminal_aud_mwh=terminal,
        maximum_reward_timestamp=str(frame.timestamp.iloc[int(arrays['origin'].max())]),
        maximum_next_context_timestamp=str(frame.timestamp.iloc[int(arrays['origin'].max())+1])))
    scores=[]
    for expert in EXPERTS:
        for case in paths.columns[1:]:
            stem=f'{expert}_{case}'
            if expert=='q_persistence' and block['missing_persistence_iid']:
                if case=='none':
                    source=ROOT/block['persistence_none_dir']/'trajectory.csv'
                    tr=pd.read_csv(source)
                    _,result=summarize(tr,terminal,b)
                    origin=str(source.relative_to(ROOT))
                    execution='existing'
                else:
                    tr,daily,q,_,result=rollout(frame,c,planner,context,terminal,paths[case].to_numpy(),fixed_expert=expert)
                    tr.to_csv(folder/f'{stem}_trajectory.csv',index=False)
                    daily.to_csv(folder/f'{stem}_daily.csv',index=False)
                    q.to_csv(folder/f'{stem}_queries.csv',index=False)
                    origin=str((folder/f'{stem}_trajectory.csv').relative_to(ROOT))
                    execution='new_training_baseline'
            else:
                source_case='none' if expert=='energy_only' else case
                source=ROOT/block['baseline_dir']/f'{expert}_{source_case}_trajectory.csv'
                tr=pd.read_csv(source)
                _,result=summarize(tr,terminal,b)
                origin=str(source.relative_to(ROOT))
                execution='physical_alias' if expert=='energy_only' and case!='none' else 'existing'
            scores.append(dict(window=block['name'],expert=expert,case=case,source=origin,execution=execution,**result))
    pd.DataFrame(scores).to_csv(folder/'baseline_scores.csv',index=False)
    pd.DataFrame(planner.rows).to_csv(folder/'planning_solver.csv',index=False)
    write_json(folder/'COMPLETE.json',dict(states=len(arrays['X']),sampled_origins=int(included.sum()),
        teacher_queries=len(queries),teacher_transitions=8*len(arrays['X']),unique_solves=len(planner.rows),
        new_training_baseline_runs=3 if block['missing_persistence_iid'] else 0))
    print('TRAIN_WINDOW_DONE',block['name'],'STATES',len(arrays['X']),'SOLVES',len(planner.rows),flush=True)
    return block['name']


def fit_seed(seed,c):
    with np.load(OUT/'training_data.npz') as z:
        data={key:z[key] for key in z.files}
    folder=OUT/'models'
    full,myopic,trace=fqi_fit(data,c,seed,False)
    joblib.dump(full,folder/f'fqi_{seed}.joblib',compress=3)
    joblib.dump(myopic,folder/f'myopic_{seed}.joblib',compress=3)
    pd.DataFrame(trace).to_csv(folder/f'fqi_{seed}_trace.csv',index=False)
    no_soc,_,trace=fqi_fit(data,c,seed,True)
    joblib.dump(no_soc,folder/f'no_soc_{seed}.joblib',compress=3)
    pd.DataFrame(trace).to_csv(folder/f'no_soc_{seed}_trace.csv',index=False)
    probe=np.linspace(0,len(data['X'])-1,64,dtype=int)
    np.savez_compressed(folder/f'probes_{seed}.npz',indices=probe,
        fqi=full.predict(data['X'][probe]),myopic=myopic.predict(data['X'][probe]),
        no_soc=no_soc.predict(data['X'][probe,1:]))
    print('FIT_DONE',seed,flush=True)


def validate(c,best_constant):
    block=c['validation']
    frame,points,previous_q,terminal,paths,context,_=load_block(block)
    b=Battery(**c['battery'])
    planner=Planner(b,points,previous_q,START,terminal)
    folder=OUT/'validation'
    folder.mkdir()
    metrics=[]
    for variant in c['learner_variants']:
        for seed in c['learner_seeds']:
            model=joblib.load(OUT/'models'/f'{variant}_{seed}.joblib')
            for case in paths.columns[1:]:
                tr,daily,queries,choices,result=rollout(frame,c,planner,context,terminal,paths[case].to_numpy(),model,variant=='no_soc')
                stem=f'{variant}_{seed}_{case}'
                tr.to_csv(folder/f'{stem}_trajectory.csv',index=False)
                daily.to_csv(folder/f'{stem}_daily.csv',index=False)
                queries.to_csv(folder/f'{stem}_queries.csv',index=False)
                choices.to_csv(folder/f'{stem}_choices.csv',index=False)
                metrics.append(dict(variant=variant,seed=seed,case=case,**result))
                pd.DataFrame(metrics).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(planner.rows).to_csv(folder/'planning_solver.csv',index=False)
                print('VALIDATION',len(metrics),36,stem,'SOLVES',len(planner.rows),flush=True)
    baseline=[]
    for expert in EXPERTS:
        for case in paths.columns[1:]:
            source_case='none' if expert=='energy_only' else case
            source=ROOT/block['baseline_dir']/f'{expert}_{source_case}_trajectory.csv'
            _,result=summarize(pd.read_csv(source),terminal,b)
            baseline.append(dict(expert=expert,case=case,source=str(source.relative_to(ROOT)),**result))
    baseline=pd.DataFrame(baseline)
    baseline.to_csv(OUT/'validation_baselines.csv',index=False)
    table=pd.DataFrame(metrics)
    iid=table[table.case!='none'].groupby(['variant','seed']).mean(numeric_only=True)
    base=baseline[baseline.case!='none'].groupby('expert').mean(numeric_only=True)
    fv=iid.loc['fqi'].net_value_aud
    paired_myopic=fv-iid.loc['myopic'].net_value_aud
    paired_no_soc=fv-iid.loc['no_soc'].net_value_aud
    criteria=dict(median_fqi_exceeds_every_fixed=bool(float(fv.median())>float(base.net_value_aud.max())),
        median_paired_minus_myopic_positive=bool(float(paired_myopic.median())>0),
        median_paired_minus_no_soc_positive=bool(float(paired_no_soc.median())>0),
        at_least_two_seeds_exceed_train_constant=bool((fv>base.loc[best_constant,'net_value_aud']).sum()>=2),
        median_daily_cvar_no_worse_than_train_constant=bool(float(iid.loc['fqi'].daily_cvar_loss_75_aud.median())<=float(base.loc[best_constant,'daily_cvar_loss_75_aud'])))
    decision=dict(validation_role='Previously observed July reused for development; not a fresh test',
        best_training_constant=best_constant,criteria=criteria,promote=all(criteria.values()),
        median_fqi_iid_value_aud=float(fv.median()),fixed_expert_iid_values_aud=base.net_value_aud.to_dict(),
        paired_fqi_minus_myopic_aud=paired_myopic.to_dict(),paired_fqi_minus_no_soc_aud=paired_no_soc.to_dict(),
        fresh_test_acquired=False,fresh_window=c['fresh_test'])
    write_json(OUT/'decision.json',decision)
    write_json(OUT/'COMPLETE.json',dict(status='validation_passed_fresh_pending' if decision['promote'] else 'development_failed_gate_fresh_unacquired',
        new_validation_runs=36,new_validation_intervals=36*2016,existing_fixed_logical_cells=16,
        new_training_baseline_runs=6,new_training_baseline_intervals=6*2016,
        conditional_test_acquired=False,validation_unique_solves=len(planner.rows)))


def main():
    c=json.loads((ROOT/'configs/expert_selector.json').read_text())
    lock=json.loads((OUT/'design_lock.json').read_text())
    assert c['discount']==1. and c['experts']==EXPERTS
    assert digest(ROOT/'configs/expert_selector.json')==lock['config_sha256']
    assert digest(ROOT/'docs/expert_selector_protocol.md')==lock['protocol_sha256']
    if (OUT/'run_spec.json').exists():
        raise RuntimeError('Existing experiment preserved; no overwrite or silent resume')
    sources=[Path(__file__),ROOT/'scripts/expert_selector_core.py',ROOT/'scripts/reserve_validation_core.py',
        ROOT/'scripts/inventory_value_core.py',ROOT/'scripts/run_confirmatory.py',
        ROOT/'configs/expert_selector.json',ROOT/'docs/expert_selector_protocol.md',OUT/'design_lock.json',
        *sorted((ROOT/'src/solar_bidding').glob('*.py'))]
    for block in [*c['train_windows'],c['validation']]:
        sources += [ROOT/block[k] for k in ['market','forecast','activation_path']]
        sources += [p for p in (ROOT/block['baseline_dir']).iterdir() if p.suffix in ['.csv','.json','.npz']]
        if block.get('persistence_none_dir'):
            sources += list((ROOT/block['persistence_none_dir']).glob('*.csv'))
    for old in lock['processed_exposure']:
        assert digest(ROOT/old['path'])==old['sha256']
    spec=dict(config=c,source_hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted(set(sources))},
        environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
        role='Observed-date development experiment; conditional fresh test only after predeclared gate')
    write_json(OUT/'run_spec.json',spec)
    write_json(OUT/'execution_lock.json',dict(frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),spec_sha256=digest(OUT/'run_spec.json')))
    (OUT/'training').mkdir()
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(build_training_window,i,c) for i in range(len(c['train_windows']))]
        for job in as_completed(jobs):
            job.result()
    arrays,score_tables=[],[]
    for block in c['train_windows']:
        with np.load(OUT/'training'/block['name']/'dataset.npz') as z:
            arrays.append({key:z[key] for key in z.files})
        score_tables.append(pd.read_csv(OUT/'training'/block['name']/'baseline_scores.csv'))
    np.savez_compressed(OUT/'training_data.npz',**{key:np.concatenate([d[key] for d in arrays]) for key in arrays[0]})
    scores=pd.concat(score_tables,ignore_index=True)
    scores.to_csv(OUT/'training_baseline_scores.csv',index=False)
    values=scores[scores.case!='none'].groupby(['window','expert']).net_value_aud.mean().groupby('expert').mean().reindex(EXPERTS)
    best=EXPERTS[int(np.flatnonzero(values.to_numpy()>=values.max()-1e-9)[0])]
    write_json(OUT/'best_constant.json',dict(selected=best,training_iid_mean_values_aud=values.to_dict(),validation_used=False))
    (OUT/'models').mkdir()
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fit_seed,seed,c) for seed in c['learner_seeds']]
        for job in as_completed(jobs):
            job.result()
    write_json(OUT/'model_lock.json',dict(frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        dataset_sha256=digest(OUT/'training_data.npz'),best_constant_sha256=digest(OUT/'best_constant.json'),
        model_hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted((OUT/'models').iterdir())}))
    validate(c,best)


if __name__=='__main__':
    main()
