"""Execute one locked value/advantage refinement; preserve all earlier runs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import platform
import hashlib
import joblib
import numpy as np
import pandas as pd
import sklearn
from solar_bidding.model import Battery
from reserve_validation_core import Planner
from run_expert_selector import load_block, rollout
from advantage_selector_core import fit_iterations

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/advantage_selector'
REF=ROOT/'reports/expert_selector'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def fit_seed(seed,c):
    with np.load(REF/'training_data.npz') as z:
        data={key:z[key] for key in z.files}
    folder=OUT/'models'
    for variant,kind,no_soc in [('adv_fqi','advantage',False),('adv_no_soc','advantage',True),('absolute_split','absolute_split',False)]:
        model,first,trace=fit_iterations(data,c,seed,kind,no_soc)
        joblib.dump(model,folder/f'{variant}_{seed}.joblib',compress=3)
        pd.DataFrame(trace).to_csv(folder/f'{variant}_{seed}_trace.csv',index=False)
        if variant=='adv_fqi':
            joblib.dump(first,folder/f'adv_myopic_{seed}.joblib',compress=3)
        elif variant=='absolute_split':
            joblib.dump(first,folder/f'absolute_split_first_{seed}.joblib',compress=3)
        print('FIT',seed,variant,flush=True)


def validate(c):
    frame,points,previous_q,terminal,paths,context,_=load_block(c['validation'])
    planner=Planner(Battery(**c['battery']),points,previous_q,6048,terminal)
    folder=OUT/'validation'
    folder.mkdir()
    rows=[]
    for variant in c['learner_variants']:
        for seed in c['learner_seeds']:
            model=joblib.load(OUT/'models'/f'{variant}_{seed}.joblib')
            for case in paths.columns[1:]:
                tr,daily,queries,choices,metric=rollout(frame,c,planner,context,terminal,
                    paths[case].to_numpy(),model,variant=='adv_no_soc')
                stem=f'{variant}_{seed}_{case}'
                for name,value in [('trajectory',tr),('daily',daily),('queries',queries),('choices',choices)]:
                    value.to_csv(folder/f'{stem}_{name}.csv',index=False)
                rows.append(dict(variant=variant,seed=seed,case=case,**metric))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(planner.rows).to_csv(folder/'planning_solver.csv',index=False)
                print('VALIDATION',len(rows),48,stem,'SOLVES',len(planner.rows),flush=True)
    m=pd.DataFrame(rows)
    iid=m[m.case!='none'].groupby(['variant','seed']).mean(numeric_only=True)
    old=pd.read_csv(REF/'validation_metrics.csv')
    old=old[old.case!='none'].groupby(['variant','seed']).mean(numeric_only=True)
    fixed=pd.read_csv(REF/'validation_baselines.csv')
    fixed=fixed[fixed.case!='none'].groupby('expert').mean(numeric_only=True)
    constant=json.loads((REF/'best_constant.json').read_text())['selected']
    value=iid.loc['adv_fqi'].net_value_aud
    paired={name:(value-table.net_value_aud).to_dict() for name,table in [
        ('old_fqi',old.loc['fqi']),('absolute_split',iid.loc['absolute_split']),
        ('adv_myopic',iid.loc['adv_myopic']),('adv_no_soc',iid.loc['adv_no_soc'])]}
    criteria=dict(median_adv_exceeds_every_fixed=bool(value.median()>fixed.net_value_aud.max()),
        median_paired_minus_old_fqi_positive=bool(np.median(list(paired['old_fqi'].values()))>0),
        median_paired_minus_absolute_split_positive=bool(np.median(list(paired['absolute_split'].values()))>0),
        median_paired_minus_adv_myopic_positive=bool(np.median(list(paired['adv_myopic'].values()))>0),
        median_paired_minus_adv_no_soc_positive=bool(np.median(list(paired['adv_no_soc'].values()))>0),
        at_least_two_seeds_exceed_train_constant=bool((value>fixed.loc[constant,'net_value_aud']).sum()>=2),
        median_daily_cvar_no_worse_than_constant=bool(iid.loc['adv_fqi'].daily_cvar_loss_75_aud.median()<=fixed.loc[constant,'daily_cvar_loss_75_aud']))
    promote=all(criteria.values())
    write_json(OUT/'decision.json',dict(criteria=criteria,promote=promote,paired_iid_deltas_aud=paired,
        median_adv_iid_value_aud=float(value.median()),best_training_constant=constant,
        conditional_test_acquired=False,validation_role='Second development use of observed July; not a fresh test'))
    write_json(OUT/'COMPLETE.json',dict(status='development_passed_fresh_pending' if promote else 'development_failed_gate_fresh_unacquired',
        new_validation_runs=48,new_validation_intervals=48*2016,unique_validation_solves=len(planner.rows),
        conditional_test_acquired=False))


def main():
    c=json.loads((ROOT/'configs/advantage_selector.json').read_text())
    lock=json.loads((OUT/'design_lock.json').read_text())
    assert digest(ROOT/'configs/advantage_selector.json')==lock['config_sha256']
    assert digest(ROOT/'docs/advantage_selector_protocol.md')==lock['protocol_sha256']
    assert digest(REF/'training_data.npz')==lock['source_dataset_sha256']
    assert 2*c['stream_trees']==c['forest']['n_estimators']==64
    if (OUT/'run_spec.json').exists():
        raise RuntimeError('Existing study preserved; no overwrite or silent resume')
    sources=[Path(__file__),ROOT/'scripts/advantage_selector_core.py',ROOT/'scripts/run_expert_selector.py',
        ROOT/'scripts/expert_selector_core.py',ROOT/'scripts/reserve_validation_core.py',
        ROOT/'scripts/inventory_value_core.py',ROOT/'scripts/run_confirmatory.py',
        ROOT/'configs/advantage_selector.json',ROOT/'docs/advantage_selector_protocol.md',OUT/'design_lock.json',
        *sorted((ROOT/'src/solar_bidding').glob('*.py'))]
    sources += [p for p in REF.iterdir() if p.is_file() and p.suffix in ['.json','.csv','.npz']]
    sources += list((REF/'models').iterdir())
    v=c['validation']
    sources += [ROOT/v[k] for k in ['market','forecast','activation_path']]
    for entry in lock['processed_exposure']:
        assert digest(ROOT/entry['path'])==entry['sha256']
    assert not (ROOT/'data/expanded'/c['fresh_test']['name']/'market.csv').exists()
    write_json(OUT/'run_spec.json',dict(config=c,source_hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted(set(sources))},
        environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)))
    write_json(OUT/'execution_lock.json',dict(frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        spec_sha256=digest(OUT/'run_spec.json')))
    (OUT/'models').mkdir()
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fit_seed,seed,c) for seed in c['learner_seeds']]
        for job in as_completed(jobs):
            job.result()
    write_json(OUT/'model_lock.json',dict(frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        model_hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted((OUT/'models').iterdir())}))
    validate(c)


if __name__=='__main__':
    main()
