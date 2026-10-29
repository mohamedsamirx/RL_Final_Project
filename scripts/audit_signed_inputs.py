"""Supplementary forecast/solver and saved-reference checks, without new solves."""
from pathlib import Path
import hashlib
import json
import numpy as np
from verify_signed_advantage import read, near, physics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/signed_advantage'


def main():
    c=json.loads((ROOT/'configs/expert_selector.json').read_text()); b=c['battery']; block=c['validation']
    base=ROOT/block['baseline_dir']; source=read(base/'planning_solver.csv'); bank=read(OUT/'planning_solver.csv')
    new=bank.iloc[len(source):]; assert len(new)==4813
    assert new.success.all() and np.all(new.status==0)
    assert new.relative_gap.between(0,1e-6+1e-12).all()
    assert np.isfinite(new[[f'control_{i}' for i in range(6)]]).all().all()
    assert np.all(new.variant=='original') and np.all(new.reserve_limit==4.)
    with np.load(ROOT/block['forecast']) as z:
        points=z['points']
    offsets=new.decision_index.to_numpy(int)-6048
    near(new[['forecast_p','forecast_q','forecast_solar']].to_numpy(),points[offsets,0,:],'issued forecast',0.)
    assert np.all(new.horizon==points.shape[1])
    market=read(ROOT/block['market']); mark=float(market.RRP.iloc[:4032].median()); market=market.iloc[6048:].reset_index(drop=True)
    paths=read(ROOT/block['activation_path']); graph=read(OUT/'graph.csv')
    errors=[]
    for path in (1701,1702,1703):
        tr=read(base/f'joint_nominal_iid_{path}_trajectory.csv')
        near(tr.energy_before_mwh.iloc[0],b['initial_mwh'],'reference initial',0.)
        near(tr.energy_before_mwh.iloc[1:],tr.energy_mwh.iloc[:-1],'reference chain',0.)
        e,cash=physics(tr.energy_before_mwh.to_numpy(),*[tr[k].to_numpy() for k in ('charge_mw','discharge_mw','curtail_fraction','enabled_reserve_mw')],
            market.RRP.to_numpy(),market.RAISE6SECRRP.to_numpy(),market.solar_mw.to_numpy(),paths[f'iid_{path}'].to_numpy(),b)
        near(e,tr.energy_mwh,'reference SOC');near(cash,tr.reward_aud,'reference cash')
        root=graph[(graph.t==0)&(graph.path==path)&(graph.energy==b['initial_mwh'])]
        assert len(root)==1
        passive=float((market.RRP*np.minimum(market.solar_mw,b['connection_mw'])/12).sum())
        value=float(cash.sum()-passive+mark*(e[-1]-b['initial_mwh']))
        errors.append(near(value,root.value.iloc[0],'reference value'))
    summary=read(OUT/'summary.csv')
    assert not summary.duplicated(['family','seed','path']).any()
    for r in summary.itertuples():
        result=read(OUT/f'{r.family}_{r.seed}_{r.path}.csv')
        near(result.stage_aud.sum(),r.value_aud,'summary shaped value')
        near(result.full_aud.sum(),r.sum_full_aud,'summary full')
        near(r.sum_full_aud-r.delta_aud,r.identity_error_aud,'summary error')
        root=graph[(graph.t==0)&(graph.path==r.path)&(graph.energy==b['initial_mwh'])]
        near(root.value.iloc[0],r.baseline_aud,'summary baseline')
    record=dict(passed=True,new_solver_rows=len(new),max_relative_solver_gap=float(new.relative_gap.max()),
        max_absolute_solver_gap_aud=float(new.absolute_gap_aud.max()),
        reference_value_errors_aud=errors,all_new_forecasts_match_frozen_issued_points=True,
        exact_policy_value_not_optimal_value=True,
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'supplementary_verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
