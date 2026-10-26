"""Post-outcome, fixed-origin value-depletion and reserve-margin diagnostics.

No refitting, selection or new controller trajectory is performed.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from solar_bidding.model import Battery
from inventory_value_core import curve_for,choose_reserve,reserve_gain

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/inventory_value"


def main():
    assert json.loads((OUT/"verification.json").read_text())["status"]=="passed"
    c=json.loads((OUT/"run_spec.json").read_text())["config"]
    rows=[]
    ledger=[]
    methods=["fixed_mark","mean_linear","mean_curve","context_linear","context_curve"]
    for w in c["windows"]:
        folder=OUT/w["name"]
        market=pd.read_csv(ROOT/"data/expanded"/w["name"]/"market.csv")
        with np.load(folder/"value_model.npz") as file:
            model={k:file[k] for k in file.files}
        errors=pd.read_csv(folder/"heldout_value_errors.csv")
        telemetry=pd.read_csv(folder/"heldout_value_solver.csv")
        reference=pd.read_csv(folder/"energy_only_none_trajectory.csv",float_precision="round_trip")
        terminal=float(market.RRP.iloc[:4032].median())
        grid=model["grid"]
        joint=pd.read_csv(folder/"joint_nominal_none_trajectory.csv")
        no_reserve=pd.read_csv(folder/"energy_only_none_trajectory.csv")
        p=joint.price
        battery=p*((joint.discharge_mw-joint.charge_mw)-(no_reserve.discharge_mw-no_reserve.charge_mw))/12
        curtail=-p*(joint.curtailed_mw-no_reserve.curtailed_mw)/12
        reserve=joint.capacity_cash_aud-no_reserve.capacity_cash_aud
        wear=-(joint.degradation_aud-no_reserve.degradation_aud)
        mark=terminal*(joint.energy_mwh.iloc[-1]-no_reserve.energy_mwh.iloc[-1])
        total=battery.sum()+curtail.sum()+reserve.sum()+wear.sum()+mark
        expected=joint.reward_aud.sum()-no_reserve.reward_aud.sum()+mark
        np.testing.assert_allclose(total,expected,atol=1e-6)
        ledger.append(dict(window=w["name"],case="none",comparison="joint_nominal-minus-energy_only",
            battery_schedule_cash_change_aud=float(battery.sum()),curtailment_cash_change_aud=float(curtail.sum()),
            reserve_capacity_cash_change_aud=float(reserve.sum()),negative_wear_change_aud=float(wear.sum()),
            terminal_inventory_change_aud=float(mark),total_value_change_aud=float(total),
            base_energy_change_on_spike_intervals_aud=float((battery+curtail)[p>=1000].sum()),
            base_energy_change_other_intervals_aud=float((battery+curtail)[p<1000].sum())))
        for i,row in enumerate(errors.itertuples()):
            future=market.iloc[row.origin+1:row.origin+73]
            constant=(future.RRP*(future.solar_mw-np.minimum(future.solar_mw,15))).sum()/12
            absolute=-telemetry.primal_objective_aud.iloc[i*21:(i+1)*21].to_numpy()+constant
            true=absolute-absolute[10]
            base=reference.iloc[row.offset]
            control=np.array([base.charge_mw,base.discharge_mw,base.curtail_fraction,base.energy_mwh,float(base.charge_mw>0),0.])
            energy=float(base.energy_before_mwh)
            p,q,z=model["points"][row.offset,0]
            oracle_r,oracle_value,candidates,_=choose_reserve(Battery(**c["battery"]),energy,control,p,q,z,
                c["activation_probability"],grid,true)
            depleted=np.maximum(grid-4/(12*.95),0.)
            actual_delta=np.interp(depleted,grid,true)-true
            for method in methods:
                curve=curve_for(method,grid,model["predicted_curves"][row.offset],model["mean_curve"],terminal)
                r,_,_,_=choose_reserve(Battery(**c["battery"]),energy,control,p,q,z,c["activation_probability"],grid,curve)
                achieved=reserve_gain(Battery(**c["battery"]),energy,control,r,p,q,z,c["activation_probability"],grid,true)
                delta=np.interp(depleted,grid,curve)-curve
                rows.append(dict(window=w["name"],offset=row.offset,origin=row.origin,method=method,
                    full_curve_mse=float(np.square(curve-true).mean()),depletion_increment_mse=float(np.square(delta-actual_delta).mean()),
                    reference_energy_mwh=energy,eligible_for_reserve=bool(candidates.max()>1e-7),
                    chosen_reserve_mw=r,hindsight_continuation_choice_mw=oracle_r,
                    one_step_hindsight_continuation_regret_aud=max(0.,oracle_value-achieved)))
    pd.DataFrame(rows).to_csv(OUT/"value_margin_diagnostics.csv",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"no_activation_joint_ledger.csv",index=False)
    (OUT/"value_margin_diagnostics_scope.json").write_text(json.dumps(dict(
        role="Post-outcome exploratory diagnostic; no learner refit or selector",origins_per_block=24,
        reference="Energy-only policy state/action at the predeclared teacher probe origins",
        oracle="Perfect-information six-hour energy-only continuation, with issued current price/solar forecasts held fixed",
        scope="One-step proxy regret, not hindsight realized episode regret or deployable control; inactive-reserve origins included and flagged"),indent=2)+"\n")
    print(pd.DataFrame(rows).groupby(["window","method"])[["full_curve_mse","depletion_increment_mse","one_step_hindsight_continuation_regret_aud"]].mean())


if __name__=="__main__":
    main()
