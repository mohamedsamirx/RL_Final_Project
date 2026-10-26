"""Execute the prelocked retrospective inventory-value experiment."""
from pathlib import Path
import hashlib
import json
import time
import platform
import numpy as np
import pandas as pd
import scipy
from sklearn.linear_model import Ridge
from solar_bidding.model import Battery
from solar_bidding.fcas import solve_joint, execute_joint
from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.scenario import empirical_cvar
from run_confirmatory import solver_telemetry
from inventory_value_core import absolute_inventory_value, curve_for, choose_reserve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/inventory_value"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+"\n")


def fit_value(frame, c, folder):
    model = JointForecaster(frame, c)
    end, h = c["train_days"]*288, c["horizon"]
    origins = np.arange(288, end-h, c["teacher_origin_stride"])
    grid = np.asarray(c["energy_grid_mwh"], dtype=float)
    terminal = float(frame.RRP.iloc[:end].median())
    values = np.zeros((len(origins),len(grid)))
    telemetry = []
    for i,t in enumerate(origins):
        paths = frame[["RRP","RAISE6SECRRP","solar_mw"]].iloc[t+1:t+1+h].to_numpy()[None]
        for j,e in enumerate(grid):
            with solver_telemetry() as record:
                plan = solve_joint(Battery(**c["battery"]), e, paths, terminal, 0.)
            values[i,j] = absolute_inventory_value(plan.returns[0], e, terminal)
            telemetry.append(dict(origin=int(t), last_target=int(t+h), energy_mwh=e, **record[0]))
        if (i+1)%10==0:
            print(folder.name,"TEACHERS",i+1,len(origins),flush=True)
    targets = values-values[:,[np.flatnonzero(grid==10)[0]]]
    x = model.design(frame,origins)[:,:-1]
    fitted = Ridge(alpha=c["value_ridge_alpha"]).fit(x,targets)
    start, stop = (c["train_days"]+c["context_days"])*288,len(frame)
    test_origins = np.arange(start,stop)
    predicted = fitted.predict(model.design(frame,test_origins)[:,:-1])
    predicted -= predicted[:,[np.flatnonzero(grid==10)[0]]]
    points = model.point_cube(frame,start,stop)
    np.savez_compressed(folder/"value_model.npz", origins=origins, grid=grid, raw_values=values, targets=targets,
        design=x, coef=fitted.coef_, intercept=fitted.intercept_, mean_curve=targets.mean(axis=0),
        predicted_curves=predicted, points=points, price_initial_weights=model.initial_weights)
    pd.DataFrame(telemetry).to_csv(folder/"teacher_solver.csv",index=False)
    write_json(folder/"fit_metadata.json",dict(train_end_exclusive=end,teacher_origins=len(origins),
        teacher_solves=len(telemetry),max_teacher_target=int((origins+h).max()),feature_max_index=int(origins.max()-1),
        value_alpha=c["value_ridge_alpha"],selector_fitted=False,terminal_mark_aud_mwh=terminal,
        targets_restore_initial_mark=True,public_preregistration=False))
    return grid,targets.mean(axis=0),predicted,points,terminal


class CachedPlanner:
    def __init__(self,b,points,start,end,terminal):
        self.b,self.points,self.start,self.end,self.terminal=b,points,start,end,terminal
        self.cache,self.rows={},[]

    def query(self,t,energy,limit):
        key=(int(t),float(energy).hex(),float(limit).hex())
        if key in self.cache:
            control,identity=self.cache[key]
            return control.copy(),identity,True
        h=self.points.shape[1]  # fixed horizon; forecasts exist beyond the scoring boundary
        with solver_telemetry() as record:
            plan=solve_joint(self.b,energy,self.points[t-self.start,None,:h],self.terminal,limit)
        identity=len(self.rows)
        control=plan.controls[0].copy()
        self.rows.append(dict(solve_id=identity,decision_index=t,energy_mwh=energy,energy_hex=key[1],reserve_limit=limit,
            horizon=h,solve_seconds=plan.seconds,**record[0],**{f"control_{i}":float(v) for i,v in enumerate(control)}))
        self.cache[key]=(control,identity)
        return control.copy(),identity,False


def simulate(frame,c,method,case,activation,grid,mean,predicted,points,terminal,planner):
    b=Battery(**c["battery"])
    start,end=planner.start,planner.end
    energy=b.initial_mwh
    rows,queries,filters=[],[],[]
    for t in range(start,end):
        before=energy
        action,identity,hit=planner.query(t,energy,4. if method=="joint_nominal" else 0.)
        if method not in ("energy_only","joint_nominal"):
            curve=curve_for(method,grid,predicted[t-start],mean,terminal)
            probability=0. if method=="capacity_only" else c["activation_probability"]
            p,q,z=points[t-start,0]
            reserve,gain,candidates,_=choose_reserve(b,energy,action,p,q,z,probability,grid,curve)
            action[5]=reserve
            filters.append(dict(decision_index=t,solve_id=identity,energy_mwh=energy,chosen_reserve_mw=reserve,
                predicted_gain_aud=gain,assumed_probability=probability,candidate_count=len(candidates)))
        row=execute_joint(b,energy,action,float(frame.RRP.iloc[t]),float(frame.RAISE6SECRRP.iloc[t]),
                          float(frame.solar_mw.iloc[t]),float(activation[t-start]))
        energy=row["energy_mwh"]
        row.update(timestamp=str(frame.timestamp.iloc[t]))
        rows.append(row)
        queries.append(dict(decision_index=t,energy_mwh=before,energy_hex=float(before).hex(),
                            solve_id=identity,cache_hit=hit,reserve_limit=4. if method=="joint_nominal" else 0.))
    tr=pd.DataFrame(rows)
    daily=[]
    for offset in range(0,len(tr),288):
        part=tr.iloc[offset:offset+288]
        value=part.reward_aud.sum()+terminal*(part.energy_mwh.iloc[-1]-part.energy_before_mwh.iloc[0])
        passive=(part.price*np.minimum(part.solar_mw,b.connection_mw)/12).sum()
        daily.append(dict(start=part.timestamp.iloc[0],net_value_aud=value,incremental_value_aud=value-passive,
                          cash_aud=part.reward_aud.sum(),passive_solar_aud=passive))
    daily=pd.DataFrame(daily)
    metrics=dict(method=method,case=case,days=len(daily),net_value_aud=float(daily.net_value_aud.sum()),
        cash_aud=float(tr.reward_aud.sum()),inventory_mark_aud=float(terminal*(energy-b.initial_mwh)),
        capacity_cash_aud=float(tr.capacity_cash_aud.sum()),activation_cash_aud=float(tr.activation_energy_cash_aud.sum()),
        activation_mwh=float(tr.activation_energy_mwh.sum()),enabled_capacity_mw_h=float(tr.enabled_reserve_mw.sum()/12),
        degradation_aud=float(tr.degradation_aud.sum()),final_energy_mwh=energy,
        worst_daily_incremental_aud=float(daily.incremental_value_aud.min()),
        daily_cvar_loss_75_aud=empirical_cvar(-daily.incremental_value_aud,.75),terminal_aud_mwh=terminal,
        controller_intervals=len(tr),planning_queries=len(queries),unique_new_solves=sum(not r["cache_hit"] for r in queries),
        activation_historical=False,capacity_assumed_enabled=True)
    return tr,daily,pd.DataFrame(queries),pd.DataFrame(filters),metrics


def main():
    c=json.loads((ROOT/"configs/inventory_value.json").read_text())
    lock=json.loads((OUT/"design_lock.json").read_text())
    assert digest(ROOT/"configs/inventory_value.json")==lock["config_sha256"]
    assert digest(ROOT/"docs/inventory_value_protocol.md")==lock["protocol_sha256"]
    sources=[Path(__file__),ROOT/"scripts/inventory_value_core.py",ROOT/"scripts/download_inventory_value.py",
        ROOT/"scripts/run_confirmatory.py",ROOT/"scripts/download_fcas.py",ROOT/"scripts/download_data.py",
        ROOT/"configs/inventory_value.json",ROOT/"docs/inventory_value_protocol.md",OUT/"design_lock.json",
        *sorted((ROOT/"src/solar_bidding").glob("*.py"))]
    sources += [ROOT/"data/expanded"/w["name"]/"market.csv" for w in c["windows"]]
    spec=dict(config=c,source_hashes={str(p.relative_to(ROOT)):digest(p) for p in sources},
              environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
              evaluation="Retrospective unseen dates, local chronology; no test selection")
    if (OUT/"run_spec.json").exists():
        assert json.loads((OUT/"run_spec.json").read_text())==spec
        raise RuntimeError("Existing study preserved; this runner does not overwrite or silently reconstruct a partial cache")
    write_json(OUT/"run_spec.json",spec)
    write_json(OUT/"execution_lock.json",dict(frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),spec_sha256=digest(OUT/"run_spec.json")))
    all_metrics,aliases=[] ,[]
    for window_id,w in enumerate(c["windows"]):
        folder=OUT/w["name"]
        folder.mkdir(exist_ok=True)
        frame=pd.read_csv(ROOT/"data/expanded"/w["name"]/"market.csv")
        frame["timestamp"]=pd.to_datetime(frame.timestamp)
        start=(c["train_days"]+c["context_days"])*288
        assert str(frame.timestamp.iloc[start])==w["test_start"] and str(frame.timestamp.iloc[-1])==w["test_end"]
        grid,mean,predicted,points,terminal=fit_value(frame,c,folder)
        cases={"none":np.zeros(len(frame)-start)}
        for seed in c["activation_seeds"]:
            rng=np.random.default_rng(np.random.SeedSequence([seed,window_id]))
            cases[f"iid_{seed}"]=(rng.uniform(size=len(frame)-start)<c["activation_probability"]).astype(float)
        pd.DataFrame(dict(timestamp=frame.timestamp.iloc[start:].astype(str).to_numpy(),**cases)).to_csv(folder/"activation_paths.csv",index=False)
        planner=CachedPlanner(Battery(**c["battery"]),points,start,len(frame),terminal)
        for method in c["methods"]:
            for case,activation in cases.items():
                if method=="energy_only" and case!="none":
                    aliases.append(dict(window=w["name"],method=method,case=case,source_case="energy_only_none",
                        equivalence="Physical/cash outcomes only; request columns differ and are reconstructed from activation_paths"))
                    continue
                tr,daily,queries,filters,metrics=simulate(frame,c,method,case,activation,grid,mean,predicted,points,terminal,planner)
                stem=f"{method}_{case}"
                tr.to_csv(folder/f"{stem}_trajectory.csv",index=False)
                daily.to_csv(folder/f"{stem}_daily.csv",index=False)
                queries.to_csv(folder/f"{stem}_queries.csv",index=False)
                if len(filters):
                    filters.to_csv(folder/f"{stem}_filter.csv",index=False)
                metrics["window"]=w["name"]
                write_json(folder/f"{stem}_metrics.json",metrics)
                all_metrics.append(metrics)
                pd.DataFrame(planner.rows).to_csv(folder/"planning_solver.csv",index=False)
                pd.DataFrame(all_metrics).to_csv(OUT/"metrics.csv",index=False)
                write_json(OUT/"progress.json",dict(completed=len(all_metrics),total=66,latest=f"{w['name']}/{stem}",
                    unique_planning_solves=len(planner.rows)))
                print("RUN",len(all_metrics),66,w["name"],stem,"SOLVES",len(planner.rows),flush=True)
        # Held-out hindsight labels are generated only after every controller in
        # this block is finished; they never refit the predictor or select a model.
        probe_offsets=np.linspace(0,len(frame)-start-c["horizon"]-1,c["heldout_value_probe_origins_per_block"],dtype=int)
        probe_values=[]
        probe_solver=[]
        for offset in probe_offsets:
            t=start+offset
            paths=frame[["RRP","RAISE6SECRRP","solar_mw"]].iloc[t+1:t+1+c["horizon"]].to_numpy()[None]
            values=[]
            for e in grid:
                with solver_telemetry() as record:
                    plan=solve_joint(Battery(**c["battery"]),e,paths,terminal,0.)
                values.append(absolute_inventory_value(plan.returns[0],e,terminal))
                probe_solver.append(dict(origin=t,energy_mwh=e,**record[0]))
            centered=np.asarray(values)-values[10]
            probe_values.append(dict(offset=int(offset),origin=t,context_curve_mse=float(np.square(predicted[offset]-centered).mean()),
                mean_curve_mse=float(np.square(mean-centered).mean())))
        pd.DataFrame(probe_values).to_csv(folder/"heldout_value_errors.csv",index=False)
        pd.DataFrame(probe_solver).to_csv(folder/"heldout_value_solver.csv",index=False)
    pd.DataFrame(aliases).to_csv(OUT/"aliases.csv",index=False)
    write_json(OUT/"COMPLETE.json",dict(status="complete",actual_controller_runs=len(all_metrics),actual_intervals=sum(m["controller_intervals"] for m in all_metrics),
        logical_cells=len(all_metrics)+len(aliases),value_error_used_for_selection=False))


if __name__=="__main__":
    main()
