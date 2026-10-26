"""Separate target, cache, reserve-optimum, physical and financial audit."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from solar_bidding.fcas_learning import JointForecaster

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/inventory_value"


def near(a,b):
    np.testing.assert_allclose(a,b,atol=2e-5,rtol=1e-9)


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def check_solver(table):
    assert table.success.all() and (table.status==0).all()
    assert np.isfinite(table[["primal_objective_aud","dual_bound_aud","relative_gap"]]).all().all()
    gap=abs(table.primal_objective_aud-table.dual_bound_aud)
    near(gap,table.absolute_gap_aud)
    assert ((gap<=1e-6+1e-10)|(table.relative_gap<=1e-6+1e-10)).all()
    return int((table.relative_gap>1e-6+1e-10).sum())


def filter_reference(method,energy,control,point,grid,curve,mean,terminal,pi):
    c,d,f=control[:3]
    c,d=[0. if abs(x)<1e-7 else x for x in (c,d)]
    if method=="capacity_only":
        pi=0.
    if method in ("capacity_only","delivery_cash"):
        values=np.zeros_like(grid)
    elif method=="fixed_mark":
        values=terminal*(grid-10)
    else:
        values=curve.copy() if method.startswith("context_") else mean.copy()
        if method.endswith("linear"):
            slope=(np.interp(11,grid,values)-np.interp(9,grid,values))/2
            values=slope*(grid-10)
    nominal=energy+.95*c/12-d/(12*.95)
    limit=0. if c>0 else max(0.,min(4.,10-d,nominal*.95*12))
    p,q,z=point
    if c>0:
        candidates=np.array([0.])
    else:
        candidates=np.unique(np.clip(np.r_[0.,limit,15-z*(1-f)-d+c,(nominal-grid)*.95*12],0,limit))
    def gain(r):
        base_curtail=max(z*np.clip(f,0,1),z+d-c-15,0.)
        reserve_curtail=max(z*np.clip(f,0,1),z+d-c+r-15,0.)
        e0=np.clip(nominal,0,20)
        e1=np.clip(nominal-r/(12*.95),0,20)
        return (q*r-p*(reserve_curtail-base_curtail))/12+pi*((p-1)*r/12+np.interp(e1,grid,values)-np.interp(e0,grid,values))
    gains=np.array([gain(r) for r in candidates])
    index=np.flatnonzero(gains>=gains.max()-1e-9)[0]
    return candidates[index],gains[index]


def main():
    spec=json.loads((OUT/"run_spec.json").read_text())
    complete=json.loads((OUT/"COMPLETE.json").read_text())
    assert complete==dict(status="complete",actual_controller_runs=66,actual_intervals=133056,logical_cells=72,value_error_used_for_selection=False)
    for path,value in spec["source_hashes"].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==value,path
    lock=json.loads((OUT/"design_lock.json").read_text())
    for old in lock["processed_exposure"]:
        assert hashlib.sha256((ROOT/old["path"]).read_bytes()).hexdigest()==old["sha256"]
    c=spec["config"]
    actual,logical,unique_count,queries_count,flags,filter_count=[],[],0,0,0,0
    archive_files=set()
    for window_id,w in enumerate(c["windows"]):
        folder=OUT/w["name"]
        # Match the frozen runner's input parser. Round-trip parsing is used
        # only for saved controller/query outputs whose exact SOC bits matter.
        market=pd.read_csv(ROOT/"data/expanded"/w["name"]/"market.csv")
        expected=pd.date_range(pd.Timestamp(w["start"])+pd.Timedelta(minutes=5),periods=28*288,freq="5min")
        assert np.array_equal(pd.to_datetime(market.timestamp).dt.tz_localize(None),expected)
        for old in lock["processed_exposure"]:
            assert not(pd.Timestamp(old["first"])<=pd.Timestamp(market.timestamp.iloc[-1]) and pd.Timestamp(old["last"])>=pd.Timestamp(market.timestamp.iloc[0]))
        for entry in json.loads((ROOT/"data/expanded"/w["name"]/"manifest.json").read_text()):
            path=ROOT/entry["file"]
            assert path.stat().st_size==entry["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"]
            archive_files.add(entry["file"])
        with np.load(folder/"value_model.npz") as file:
            value={k:file[k] for k in file.files}
        grid=value["grid"]
        start,end=21*288,len(market)
        train=market.iloc[:14*288].copy()
        train["timestamp"]=pd.to_datetime(train.timestamp)
        model=JointForecaster(train,c)
        np.testing.assert_array_equal(value["price_initial_weights"],model.initial_weights)
        np.testing.assert_array_equal(value["design"],model.design(train,value["origins"])[:,:-1])
        assert (value["origins"]+72).max()<len(train)
        terminal=float(train.RRP.median())
        teacher=read(folder/"teacher_solver.csv")
        assert len(teacher)==len(value["origins"])*21
        flags+=check_solver(teacher)
        for i,t in enumerate(value["origins"]):
            path=market.iloc[t+1:t+73]
            constant=(path.RRP*(path.solar_mw-np.minimum(path.solar_mw,15))).sum()/12
            rows=teacher.iloc[i*21:(i+1)*21]
            assert (rows.origin==t).all() and (rows.last_target==t+72).all()
            near(rows.energy_mwh,grid)
            # The independent objective identity checks the initial-mark restore.
            near(value["raw_values"][i],-rows.primal_objective_aud.to_numpy()+constant)
        near(value["targets"],value["raw_values"]-value["raw_values"][:,[10]])
        near(value["mean_curve"],value["targets"].mean(axis=0))
        fit=Ridge(alpha=c["value_ridge_alpha"]).fit(value["design"],value["targets"])
        near(value["coef"],fit.coef_)
        near(value["intercept"],fit.intercept_)
        full=market.copy()
        full["timestamp"]=pd.to_datetime(full.timestamp)
        forecast=JointForecaster(full,c)
        np.testing.assert_array_equal(forecast.point_cube(full,start,end),value["points"])
        prediction=fit.predict(forecast.design(full,np.arange(start,end))[:,:-1])
        prediction-=prediction[:,[10]]
        near(prediction,value["predicted_curves"])
        calls=read(folder/"activation_paths.csv")
        assert (calls["none"]==0).all()
        for seed in c["activation_seeds"]:
            generated=(np.random.default_rng(np.random.SeedSequence([seed,window_id])).uniform(size=2016)<c["activation_probability"]).astype(float)
            np.testing.assert_array_equal(calls[f"iid_{seed}"],generated)
        solves=read(folder/"planning_solver.csv").set_index("solve_id",drop=False)
        assert np.array_equal(solves.solve_id,np.arange(len(solves)))
        flags+=check_solver(solves)
        assert (solves.horizon==72).all(),"Forecast horizons stay fixed, including near the scoring boundary"
        seen={}
        window_metrics=[]
        for method in c["methods"]:
            for case in ["none"]+[f"iid_{s}" for s in c["activation_seeds"]]:
                if method=="energy_only" and case!="none":
                    continue
                stem=f"{method}_{case}"
                tr=read(folder/f"{stem}_trajectory.csv")
                query=read(folder/f"{stem}_queries.csv")
                m=json.loads((folder/f"{stem}_metrics.json").read_text())
                assert len(tr)==len(query)==2016
                assert np.array_equal(tr.timestamp,market.timestamp.iloc[start:])
                assert np.isfinite(tr.select_dtypes(include="number")).all().all()
                near(tr.price,market.RRP.iloc[start:])
                near(tr.reserve_price,market.RAISE6SECRRP.iloc[start:])
                near(tr.solar_mw,market.solar_mw.iloc[start:])
                near(tr.energy_before_mwh.iloc[0],10)
                near(tr.energy_before_mwh.iloc[1:],tr.energy_mwh.iloc[:-1])
                if method not in ("energy_only","joint_nominal"):
                    choices=read(folder/f"{stem}_filter.csv")
                    assert len(choices)==2016
                for offset,row in enumerate(query.itertuples()):
                    t=start+offset
                    assert row.decision_index==t
                    assert row.energy_hex==float(row.energy_mwh).hex()==float(tr.energy_before_mwh.iloc[offset]).hex()
                    original=solves.loc[row.solve_id]
                    assert original.decision_index==t and original.energy_hex==row.energy_hex and original.reserve_limit==row.reserve_limit
                    key=(t,row.energy_hex,float(row.reserve_limit).hex())
                    if row.cache_hit:
                        assert seen[key]==row.solve_id
                    else:
                        assert key not in seen
                        seen[key]=row.solve_id
                    control=original[[f"control_{i}" for i in range(6)]].to_numpy(dtype=float)
                    near(tr.charge_mw.iloc[offset],control[0])
                    near(tr.discharge_mw.iloc[offset],control[1])
                    near(tr.curtail_fraction.iloc[offset],np.clip(control[2],0,1))
                    if method=="energy_only":
                        near(tr.enabled_reserve_mw.iloc[offset],0)
                    elif method=="joint_nominal":
                        near(tr.enabled_reserve_mw.iloc[offset],control[5])
                    else:
                        r,gain=filter_reference(method,row.energy_mwh,control,value["points"][offset,0],grid,
                            prediction[offset],value["mean_curve"],terminal,c["activation_probability"])
                        near(tr.enabled_reserve_mw.iloc[offset],r)
                        near(choices.predicted_gain_aud.iloc[offset],gain)
                        filter_count+=1
                charge,discharge,reserve=tr.charge_mw,tr.discharge_mw,tr.enabled_reserve_mw
                assert min(charge.min(),discharge.min(),reserve.min())>=-1e-6
                assert charge.max()<=10+1e-6 and (discharge+reserve).max()<=10+1e-6
                assert reserve.max()<=4+1e-6 and np.minimum(charge,discharge+reserve).max()<1e-6
                nominal=tr.energy_before_mwh+.95*charge/12-discharge/(12*.95)
                assert nominal.max()<=20+1e-6 and (nominal-reserve/(12*.95)).min()>=-1e-6
                near(tr.activation_fraction,calls[case])
                activation=reserve*calls[case]/12
                near(tr.activation_energy_mwh,activation)
                near(tr.energy_mwh,np.clip(nominal-activation/.95,0,20))
                assert tr.energy_mwh.min()>=-1e-6
                assert tr.curtailed_mw.min()>=-1e-6 and (tr.curtailed_mw-tr.solar_mw).max()<=1e-6
                export=tr.solar_mw-tr.curtailed_mw+discharge-charge
                near(tr.base_export_mw,export)
                near(tr.mean_export_mw,export+reserve*calls[case])
                near(tr.peak_export_mw,export+reserve)
                assert export.min()>=-15-1e-6 and (export+reserve).max()<=15+1e-6
                base=tr.price*export/12
                event=tr.price*activation
                capacity=tr.reserve_price*reserve/12
                wear=(charge+discharge)/12+activation
                cash=base+event+capacity-wear
                for field,data in [("base_energy_cash_aud",base),("activation_energy_cash_aud",event),
                    ("capacity_cash_aud",capacity),("degradation_aud",wear),("reward_aud",cash)]:
                    near(tr[field],data)
                marked=terminal*(tr.energy_mwh.iloc[-1]-10)
                near(m["cash_aud"],cash.sum())
                near(m["inventory_mark_aud"],marked)
                near(m["net_value_aud"],cash.sum()+marked)
                near(m["capacity_cash_aud"],capacity.sum())
                near(m["activation_mwh"],activation.sum())
                near(m["activation_cash_aud"],event.sum())
                near(m["degradation_aud"],wear.sum())
                daily=read(folder/f"{stem}_daily.csv")
                assert len(daily)==7
                for day,offset in enumerate(range(0,2016,288)):
                    part=tr.iloc[offset:offset+288]
                    assert part.timestamp.iloc[0][11:16]=="00:05" and part.timestamp.iloc[-1][11:16]=="00:00"
                    net=part.reward_aud.sum()+terminal*(part.energy_mwh.iloc[-1]-part.energy_before_mwh.iloc[0])
                    passive=(part.price*np.minimum(part.solar_mw,15)/12).sum()
                    near(daily.net_value_aud.iloc[day],net)
                    near(daily.incremental_value_aud.iloc[day],net-passive)
                near(daily.net_value_aud.sum(),m["net_value_aud"])
                near(m["worst_daily_incremental_aud"],daily.incremental_value_aud.min())
                losses=-daily.incremental_value_aud.to_numpy()
                near(m["daily_cvar_loss_75_aud"],min(t+np.maximum(losses-t,0).mean()/.25 for t in losses))
                actual.append(m)
                logical.append(dict(m,case_kind="actual"))
                window_metrics.append(m)
                queries_count+=len(query)
        assert len(seen)==len(solves)
        unique_count+=len(solves)
        energy=next(m for m in window_metrics if m["method"]=="energy_only")
        for seed in c["activation_seeds"]:
            logical.append(dict(energy,case=f"iid_{seed}",case_kind="zero-reserve physical/cash alias"))
        probe=read(folder/"heldout_value_solver.csv")
        flags+=check_solver(probe)
        assert len(probe)==24*21
        errors=read(folder/"heldout_value_errors.csv")
        for i,row in enumerate(errors.itertuples()):
            future=market.iloc[row.origin+1:row.origin+73]
            assert len(future)==72 and row.origin+72<len(market)
            constant=(future.RRP*(future.solar_mw-np.minimum(future.solar_mw,15))).sum()/12
            absolute=-probe.primal_objective_aud.iloc[i*21:(i+1)*21].to_numpy()+constant
            centered=absolute-absolute[10]
            near(row.context_curve_mse,np.square(prediction[row.offset]-centered).mean())
            near(row.mean_curve_mse,np.square(value["mean_curve"]-centered).mean())
    assert len(actual)==66 and len(logical)==72 and queries_count==133056
    cells=pd.DataFrame(logical)
    cells.to_csv(OUT/"all_cells.csv",index=False)
    contrasts=[]
    for (window,case),group in cells.groupby(["window","case"]):
        v=group.set_index("method").net_value_aud
        contrasts.append(dict(window=window,case=case,context_given_curve_aud=v.context_curve-v.mean_curve,
            shape_given_context_aud=v.context_curve-v.context_linear,context_curve_minus_fixed_aud=v.context_curve-v.fixed_mark,
            context_shape_interaction_aud=v.context_curve-v.context_linear-v.mean_curve+v.mean_linear,
            context_curve_minus_joint_aud=v.context_curve-v.joint_nominal,
            context_curve_minus_energy_only_aud=v.context_curve-v.energy_only))
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv",index=False)
    result=dict(status="passed",actual_controller_runs=66,actual_intervals=queries_count,logical_cells=72,
        zero_reserve_aliases=6,unique_planning_solves=unique_count,cache_hits=queries_count-unique_count,
        exact_reserve_filter_checks=filter_count,teacher_solves=2142,heldout_value_probe_solves=1008,
        original_solver_records=unique_count+2142+1008,high_relative_gap_records_with_absolute_certificates=flags,
        hashed_raw_archives=len(archive_files),old_processed_inputs_unchanged=True,model_selection_performed=False,
        learned_value_added_to_realized_revenue=False,scope="Retrospective held-out local chronology; three synthetic paths per market week, not independent market replications")
    (OUT/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
