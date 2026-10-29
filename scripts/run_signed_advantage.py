"""Retrospective, own-occupancy signed advantage accounting; no fitting."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import time
import numpy as np
import pandas as pd
from run_expert_selector import load_block
from run_policy_tail import seed_planner_cache
from reserve_validation_core import Planner
from solar_bidding.model import Battery
from solar_bidding.fcas import execute_joint
from signed_advantage_core import SuffixGraph, stage, advantage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/signed_advantage'
START = 6048


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def main():
    if OUT.exists():
        raise RuntimeError('Refusing to overwrite diagnostic')
    c = json.loads((ROOT/'configs/expert_selector.json').read_text())
    block = c['validation']
    base = ROOT/block['baseline_dir']
    families = {'fqi': 'expert_selector/validation/fqi',
                'adv_fqi': 'advantage_selector/validation/adv_fqi',
                'q24_gap': 'rollout_ranker/validation/q24_gap'}
    files = {(f,s,p): ROOT/f'reports/{prefix}_{s}_iid_{p}_trajectory.csv'
             for f,prefix in families.items() for s in (42,43,44) for p in (1701,1702,1703)}
    sources = list(files.values()) + [ROOT/block[k] for k in ('market','forecast','activation_path')]
    sources += list(base.glob('joint_nominal_iid_*_trajectory.csv'))
    sources += [base/'planning_solver.csv', ROOT/'configs/expert_selector.json',
                ROOT/'docs/signed_advantage_protocol.md', Path(__file__),
                ROOT/'scripts/signed_advantage_core.py', ROOT/'scripts/verify_signed_advantage.py',
                ROOT/'scripts/run_policy_tail.py', ROOT/'scripts/run_expert_selector.py',
                ROOT/'scripts/expert_selector_core.py', ROOT/'scripts/reserve_validation_core.py',
                ROOT/'scripts/run_confirmatory.py']
    sources += list((ROOT/'src/solar_bidding').glob('*.py'))
    OUT.mkdir(parents=True)
    write(OUT/'spec.json', {'scope':'Reused July development; path-conditioned hindsight diagnostic',
          'sources':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources))},
          'horizons':[1,12,24], 'new_solve_cap':200000, 'families':families})
    write(OUT/'execution_lock.json', {'spec_sha256':sha(OUT/'spec.json'),
          'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    frame, points, pq, mark, paths, _, _ = load_block(block)
    b = Battery(**c['battery'])
    planner = Planner(b, points, pq, START, mark)
    seed_planner_cache(planner, base/'planning_solver.csv')
    frozen = len(planner.rows)
    raw = frame.iloc[START:].reset_index(drop=True)
    def step(t,e,p):
        if len(planner.rows)-frozen >= 200000:
            raise RuntimeError('Frozen resource cap reached')
        action, sid, _ = planner.query(START+t,e,4.,'original')
        r = raw.iloc[t]
        out = execute_joint(b,e,action,float(r.RRP),float(r.RAISE6SECRRP),float(r.solar_mw),float(paths[f'iid_{p}'].iloc[t]))
        u = stage(out['reward_aud'],float(r.RRP),float(r.solar_mw),e,out['energy_mwh'],mark,b.connection_mw)
        return u,out['energy_mwh'],sid
    graph = SuffixGraph(len(raw),step)
    baseline = {}
    for p in (1701,1702,1703):
        node = graph.get(0,b.initial_mwh,p)
        tr = pd.read_csv(base/f'joint_nominal_iid_{p}_trajectory.csv',float_precision='round_trip')
        expected = sum(stage(r.reward_aud,r.price,r.solar_mw,r.energy_before_mwh,r.energy_mwh,mark,b.connection_mw) for r in tr.itertuples())
        assert abs(graph.value(node)-expected)<1e-6, (p,graph.value(node),expected)
        baseline[p] = graph.value(node)
    summaries = []
    try:
        for (family, seed, path), source in files.items():
            tr = pd.read_csv(source,float_precision='round_trip')
            rows = []
            for t,r in enumerate(tr.itertuples()):
                before = graph.get(t,r.energy_before_mwh,path)
                after = graph.get(t+1,r.energy_mwh,path)
                u = stage(r.reward_aud,r.price,r.solar_mw,r.energy_before_mwh,r.energy_mwh,mark,b.connection_mw)
                full = advantage(graph,before,after,u)
                rows.append(dict(t=t,before_node=before,after_node=after,stage_aud=u,full_aud=full,
                    **{f'h{h}_aud':advantage(graph,before,after,u,h) for h in (1,12,24)}))
                if t % 504 == 0:
                    print(f'{family} seed={seed} path={path} t={t} nodes={len(graph.nodes)} new_solves={len(planner.rows)-frozen}',flush=True)
            out = pd.DataFrame(rows)
            out.to_csv(OUT/f'{family}_{seed}_{path}.csv',index=False)
            value = float(out.stage_aud.sum())
            summary = dict(family=family,seed=seed,path=path,value_aud=value,
                baseline_aud=baseline[path],delta_aud=value-baseline[path],
                sum_full_aud=float(out.full_aud.sum()),
                identity_error_aud=float(out.full_aud.sum()-(value-baseline[path])),
                positive_aud=float(out.full_aud.clip(lower=0).sum()),
                negative_aud=float(out.full_aud.clip(upper=0).sum()))
            for h in (1,12,24):
                x = out[f'h{h}_aud']; eligible = out.t <= len(raw)-24
                material = eligible & (out.full_aud.abs()>1) & (x.abs()>1e-6)
                summary.update({f'h{h}_sum_aud':float(x.sum()),
                    f'h{h}_correction_aud':float((out.full_aud-x).sum()),
                    f'h{h}_material_comparable':int(material.sum()),
                    f'h{h}_material_sign_disagreements':int(((out.full_aud*x<0)&material).sum())})
            assert abs(summary['identity_error_aud'])<1e-6
            summaries.append(summary)
            pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False)
    finally:
        pd.DataFrame([asdict(n) for n in graph.nodes]).to_csv(OUT/'graph.csv',index=False)
        pd.DataFrame(planner.rows).to_csv(OUT/'planning_solver.csv',index=False)
        write(OUT/'run_state.json',dict(trajectories_completed=len(summaries),expected=27,
              nodes=len(graph.nodes),new_solves=len(planner.rows)-frozen,mark=mark,
              complete=len(summaries)==27))
    write(OUT/'COMPLETE.json', {'trajectories':27,'policy_intervals':27*len(raw),
          'source_hashes_unchanged':all(sha(ROOT/p)==v for p,v in json.loads((OUT/'spec.json').read_text())['sources'].items())})


if __name__ == '__main__':
    main()
