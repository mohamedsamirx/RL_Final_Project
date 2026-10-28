"""Independent accounting, action-equivalence, summary, and hindsight replay audit."""
from pathlib import Path
import hashlib
import json
import math
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/expert_opportunity"
REF = ROOT / "reports/expert_selector"
START = 6048
TOL = 1e-7
EXPERTS = ("energy_only", "joint_nominal", "q_persistence", "fixed_mark")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b, message, atol=5e-7, rtol=1e-9):
    if not np.allclose(np.asarray(a, float), np.asarray(b, float),
                       atol=atol, rtol=rtol, equal_nan=False):
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def independent_cash(battery, energy, control, market_row, activation):
    """Reproduce physical and cash equations without execute_joint or selector code."""
    c, d, f, _, _, r = map(float, control)
    if abs(c) < 1e-7:
        c = 0.0
    if abs(d) < 1e-7:
        d = 0.0
    if abs(r) < 1e-7:
        r = 0.0
    f = float(np.clip(f, 0.0, 1.0))
    p, q, solar = float(market_row.RRP), float(market_row.RAISE6SECRRP), float(market_row.solar_mw)
    nominal = energy + battery["eta_charge"]*c/12.0-d/(12.0*battery["eta_discharge"])
    curtailed = max(solar*f, solar+d-c+r-battery["connection_mw"], 0.0)
    base_export = solar-curtailed+d-c
    activation_mwh = r*activation/12.0
    next_energy = float(np.clip(nominal-activation_mwh/battery["eta_discharge"],
                                0.0, battery["capacity_mwh"]))
    base_cash = p*base_export/12.0
    activation_cash = p*activation_mwh
    capacity_cash = q*r/12.0
    degradation = battery["degradation_aud_mwh"]*((c+d)/12.0+activation_mwh)
    reward = base_cash+activation_cash+capacity_cash-degradation
    return dict(nominal=nominal, energy=next_energy, curtailed=curtailed,
                base_export=base_export, peak_export=base_export+r,
                activation_mwh=activation_mwh, base_cash=base_cash,
                activation_cash=activation_cash, capacity_cash=capacity_cash,
                degradation=degradation, reward=reward)


def first_rep_labels(signatures):
    reps, labels = [], []
    for row in np.asarray(signatures, float):
        match = next((i for i, rep in enumerate(reps)
                      if float(np.max(np.abs(row-rep))) <= TOL), None)
        if match is None:
            match = len(reps)
            reps.append(row.copy())
        labels.append(match)
    return np.asarray(labels, int)


def concentrations(gaps):
    x = np.maximum(np.asarray(gaps, float), 0.)
    order = np.sort(x)[::-1]
    total = float(x.sum())
    rows = []
    for frac in (.01, .05, .10):
        count = max(1, int(math.ceil(len(x)*frac)))
        top = float(order[:count].sum())
        rows.append((frac, count, total, top, top/total if total else 0.))
    return rows


def check_gap_and_action_tables(state, props, pairwise, sampling):
    require(len(state) == len(sampling) == 1512 and len(props) == 4*len(state),
            "State/proposal/sample totals mismatch")
    require(state.sample_id.is_unique and sampling.sample_id.is_unique,
            "Sample/state IDs must be unique")
    require(np.array_equal(state.sample_id.astype(str), sampling.sample_id.astype(str)),
            "State gaps do not align with frozen sample manifest")
    eq_expected = []
    recomputed = []
    for s in sampling.itertuples(index=False):
        group = props[props.sample_id == s.sample_id].sort_values("expert")
        group = group.set_index("expert").loc[list(EXPERTS)]
        controls = group[["charge_mw", "discharge_mw", "curtail_fraction", "reserve_mw"]].to_numpy(float)
        physical = group[["charge_mw", "discharge_mw", "branch_none_curtailed_mw", "reserve_mw",
                          "branch_none_base_export_mw", "branch_none_next_soc_mwh",
                          "branch_call_next_soc_mwh"]].to_numpy(float)
        p_labels, e_labels = first_rep_labels(controls), first_rep_labels(physical)
        g = state[state.sample_id == s.sample_id].iloc[0]
        require(int(g.proposal_control_class_count) == len(np.unique(p_labels)),
                f"Proposal-control class mismatch at {s.sample_id}")
        require(int(g.executed_physical_class_count) == len(np.unique(e_labels)),
                f"Executed-physical class mismatch at {s.sample_id}")
        for kind, sig in (("proposal_controls", controls), ("executed_physical", physical)):
            for i in range(4):
                for j in range(i+1, 4):
                    diff = float(np.max(np.abs(sig[i]-sig[j])))
                    eq_expected.append(dict(sample_id=s.sample_id, action_kind=kind,
                        expert_a=EXPERTS[i], expert_b=EXPERTS[j], max_abs_difference=diff,
                        equivalent=diff <= TOL, tolerance=TOL))
        def vec(col):
            return group[col].to_numpy(float)
        expected, realized = vec("expected_pi_marked_value_aud"), vec("realized_marked_value_aud")
        qscore, advscore = vec("fqi_expected_continued_score_aud"), vec("adv_expected_continued_score_aud")
        old_idx = EXPERTS.index(str(g.reference_expert))
        adv_now = np.asarray([g[f"adv_current_score_{e}_scaled"] for e in EXPERTS], float)
        adv_idx = int(np.flatnonzero(adv_now >= adv_now.max()-1e-9)[0])
        sample_prop = props[props.sample_id == s.sample_id]
        checks = dict(
            expected_best_expert=EXPERTS[int(expected.argmax())],
            realized_best_expert=EXPERTS[int(realized.argmax())],
            q_expected_best_expert=EXPERTS[int(qscore.argmax())],
            adv_expected_best_expert=EXPERTS[int(advscore.argmax())],
            advantage_selected_expert=EXPERTS[adv_idx],
            expected_gap_to_old_fqi_selected_aud=expected.max()-expected[old_idx],
            expected_gap_to_adv_selected_aud=expected.max()-expected[adv_idx],
            realized_gap_to_old_fqi_selected_aud=realized.max()-realized[old_idx],
            realized_gap_to_adv_selected_aud=realized.max()-realized[adv_idx],
            expected_best_minus_joint_aud=expected.max()-expected[1],
            realized_best_minus_joint_aud=realized.max()-realized[1],
            expected_library_span_aud=expected.max()-expected.min(),
            realized_library_span_aud=realized.max()-realized.min(),
            q_expected_gap_to_old_fqi_selected_aud=qscore.max()-qscore[old_idx],
            q_expected_gap_to_adv_selected_aud=qscore.max()-qscore[adv_idx],
            q_expected_best_minus_joint_aud=qscore.max()-qscore[1],
            q_expected_library_span_aud=qscore.max()-qscore.min(),
            adv_expected_gap_to_old_fqi_selected_aud=advscore.max()-advscore[old_idx],
            adv_expected_gap_to_adv_selected_aud=advscore.max()-advscore[adv_idx],
            adv_expected_best_minus_joint_aud=advscore.max()-advscore[1],
            adv_expected_library_span_aud=advscore.max()-advscore.min(),
            old_fqi_prediction_gap_aud=(max(g[f"fqi_current_score_{e}_scaled"] for e in EXPERTS)
                                        -g[f"fqi_current_score_{EXPERTS[old_idx]}_scaled"])*100,
            advantage_prediction_gap_aud=(adv_now.max()-adv_now[adv_idx])*100,
            proposal_control_class_count=len(np.unique(p_labels)),
            executed_physical_class_count=len(np.unique(e_labels)),
            low_soc=float(g.energy_mwh) <= 1,
            high_soc=float(g.energy_mwh) >= 19,
            energy_spike=abs(float(sample_prop.actual_p.iloc[0]))>=1000,
            reserve_price_high=float(sample_prop.actual_q.iloc[0])>=100,
            selected_reserve=float(group.loc[str(g.reference_expert), "reserve_mw"])>TOL)
        for key, expected_value in checks.items():
            actual = getattr(g, key)
            if isinstance(expected_value, str):
                require(str(actual) == expected_value, f"State ranking mismatch {s.sample_id}/{key}")
            elif key.endswith("class_count"):
                require(int(actual) == int(expected_value), f"State class-count mismatch {s.sample_id}/{key}")
            elif isinstance(expected_value, (bool, np.bool_)):
                require(bool(actual) == bool(expected_value), f"State flag mismatch {s.sample_id}/{key}")
            else:
                close(actual, expected_value, f"State gap mismatch {s.sample_id}/{key}")
        recomputed.append(checks)
    expected_pairwise = pd.DataFrame(eq_expected)
    require(len(pairwise) == len(expected_pairwise) == len(state)*12,
            "Pairwise action-equivalence total mismatch")
    require(pairwise.columns.tolist() == expected_pairwise.columns.tolist(), "Pairwise table schema mismatch")
    for col in expected_pairwise:
        if expected_pairwise[col].dtype == object:
            require(pairwise[col].astype(str).tolist() == expected_pairwise[col].astype(str).tolist(),
                    f"Pairwise identity mismatch {col}")
        elif expected_pairwise[col].dtype == bool:
            require(np.array_equal(pairwise[col].to_numpy(bool), expected_pairwise[col].to_numpy(bool)),
                    f"Pairwise equivalence flag mismatch {col}")
        else:
            close(pairwise[col], expected_pairwise[col], f"Pairwise distance mismatch {col}", atol=1e-12)
    return recomputed


def check_aggregate_tables(state, strata, conc, path_summary, offset_summary, summary):
    metrics = ["expected_gap_to_old_fqi_selected_aud", "expected_gap_to_adv_selected_aud",
        "realized_gap_to_old_fqi_selected_aud", "realized_gap_to_adv_selected_aud",
        "expected_best_minus_joint_aud", "realized_best_minus_joint_aud",
        "q_expected_gap_to_old_fqi_selected_aud", "q_expected_gap_to_adv_selected_aud",
        "adv_expected_gap_to_old_fqi_selected_aud", "adv_expected_gap_to_adv_selected_aud"]
    defs = {"all_sample_states": np.ones(len(state), bool)}
    for name in ("low_soc", "high_soc", "energy_spike", "reserve_price_high", "selected_reserve"):
        defs[name] = state[name].to_numpy(bool)
    expected_strata = []
    for name, mask in defs.items():
        for metric in metrics:
            v = state.loc[mask, metric].to_numpy(float)
            expected_strata.append(dict(stratum=name, metric=metric, state_count=len(v),
                mean=float(v.mean()) if len(v) else np.nan,
                median=float(np.median(v)) if len(v) else np.nan,
                p90=float(np.quantile(v,.9)) if len(v) else np.nan,
                scope="unweighted overlapping diagnostic sample"))
    expected_strata = pd.DataFrame(expected_strata)
    require(len(strata)==len(expected_strata), "Strata summary row count mismatch")
    for col in expected_strata:
        if expected_strata[col].dtype == object:
            require(strata[col].astype(str).tolist()==expected_strata[col].astype(str).tolist(),f"Strata identity mismatch {col}")
        elif col in ("mean", "median", "p90"):
            close(strata[col].fillna(0), expected_strata[col].fillna(0), f"Strata numeric mismatch {col}")
        else:
            close(strata[col], expected_strata[col], f"Strata count mismatch {col}", atol=0, rtol=0)
    expected_conc=[]
    for metric in ("expected_gap_to_old_fqi_selected_aud", "expected_gap_to_adv_selected_aud",
                   "expected_best_minus_joint_aud", "realized_gap_to_old_fqi_selected_aud",
                   "q_expected_gap_to_old_fqi_selected_aud"):
        v=np.maximum(state[metric].to_numpy(float),0); order=np.sort(v)[::-1]; total=float(v.sum())
        for frac in (.01,.05,.1):
            count=max(1,int(math.ceil(len(v)*frac))); top=float(order[:count].sum())
            expected_conc.append(dict(metric=metric,fraction=frac,top_state_count=count,
                sample_state_count=len(v),gap_sum_aud=total,top_gap_sum_aud=top,
                share_of_sample_gap_sum=top/total if total else 0.,
                interpretation="descriptive share in rare-enriched sample; not recoverable profit"))
    exp_conc=pd.DataFrame(expected_conc)
    require(len(conc)==len(exp_conc),"Gap-concentration row count mismatch")
    for col in exp_conc:
        if exp_conc[col].dtype == object:
            require(conc[col].astype(str).tolist()==exp_conc[col].astype(str).tolist(),f"Concentration identity mismatch {col}")
        else:
            close(conc[col],exp_conc[col],f"Concentration numeric mismatch {col}")
    expected_path=state.groupby(["trajectory_seed","activation_seed"],as_index=False).agg(
        state_count=("state_id","count"),
        proposal_disagreement_fraction=("proposal_control_class_count",lambda x:float((np.asarray(x)>1).mean())),
        executed_disagreement_fraction=("executed_physical_class_count",lambda x:float((np.asarray(x)>1).mean())),
        **{m:(m,"mean") for m in ("expected_gap_to_old_fqi_selected_aud","expected_gap_to_adv_selected_aud",
            "expected_best_minus_joint_aud","realized_gap_to_old_fqi_selected_aud",
            "q_expected_gap_to_old_fqi_selected_aud","adv_expected_gap_to_adv_selected_aud")})
    require(len(path_summary)==len(expected_path),"Path aggregate count mismatch")
    for col in expected_path:
        close(path_summary[col],expected_path[col],f"Path aggregate mismatch {col}")
    expected_offset=state.groupby("offset",as_index=False).agg(path_state_count=("state_id","count"),
        mean_energy_mwh=("energy_mwh","mean"),
        expected_gap_to_old_fqi_selected_aud=("expected_gap_to_old_fqi_selected_aud","mean"),
        expected_best_minus_joint_aud=("expected_best_minus_joint_aud","mean"),
        expected_gap_to_adv_selected_aud=("expected_gap_to_adv_selected_aud","mean"))
    require(len(offset_summary)==len(expected_offset),"Offset aggregate count mismatch")
    for col in expected_offset:
        close(offset_summary[col],expected_offset[col],f"Offset aggregate mismatch {col}")
    require(summary["status"]=="diagnostic_outputs_written_not_yet_independently_verified",
            "Unexpected producer summary status")
    close(summary["primary_expected_pi_gap_mean_aud"],state.expected_gap_to_old_fqi_selected_aud.mean(),"Summary expected gap mismatch")
    close(summary["realized_request_gap_mean_aud"],state.realized_gap_to_old_fqi_selected_aud.mean(),"Summary realized gap mismatch")
    close(summary["expected_pi_best_minus_joint_mean_aud"],state.expected_best_minus_joint_aud.mean(),"Summary best-minus-joint mismatch")


def audit_replays(c, battery, terminal, frame, choices_by_path, planning, replay_summary):
    paths=pd.read_csv(ROOT/c["validation"]["activation_path"])
    b=battery
    count=0
    for seed in c["activation_seeds"]:
        stem=f"hindsight_greedy_iid_{seed}"
        choices=choices_by_path[seed]
        traj=read(OUT/f"{stem}_trajectory.csv")
        alpha=paths[f"iid_{seed}"].to_numpy(float)
        require(len(choices)==len(traj)==2016,"Greedy replay length mismatch")
        energy=b["initial_mwh"]
        replay_rows=[]
        for i,row in enumerate(choices.itertuples(index=False)):
            t=START+i
            market=frame.iloc[t]
            row_energy=float(row.energy_before_mwh)
            require(int(row.activation_seed)==seed and int(row.offset)==i and int(row.decision_index)==t,
                    f"Replay choice index mismatch {stem}:{i}")
            close(row_energy,energy,f"Replay starts from wrong SOC {stem}:{i}",atol=2e-7)
            close(row.actual_activation_fraction,alpha[i],f"Replay activation differs {stem}:{i}",atol=0,rtol=0)
            score_values=[]
            for expert in EXPERTS:
                sid=int(getattr(row,f"solver_id_{expert}"))
                solver=planning.iloc[sid]
                require(int(solver.decision_index)==t and float(solver.energy_mwh).hex()==row_energy.hex(),
                        f"Greedy candidate solver ref/state mismatch {stem}:{i}/{expert}")
                expected_limit=0. if expert in ("energy_only","fixed_mark") else 4.
                expected_variant="persistence" if expert=="q_persistence" else "original"
                require(float(solver.reserve_limit)==expected_limit and solver.variant==expected_variant,
                        f"Greedy solver expert config mismatch {stem}:{i}/{expert}")
                ctrl=np.asarray([solver[f"control_{j}"] for j in range(6)],float)
                if expert=="fixed_mark":
                    ctrl[5]=float(getattr(row,"chosen_reserve_mw_fixed_mark"))
                for name,index in (("charge",0),("discharge",1),("curtail_fraction",2),
                                   ("post_energy",3),("mode",4),("reserve",5)):
                    close(getattr(row,f"control_{name}_{expert}"),ctrl[index],
                          f"Greedy action raw control mismatch {stem}:{i}/{expert}")
                alpha_i=float(alpha[i])
                vals=independent_cash(b,row_energy,ctrl,market,alpha_i)
                marked=vals["reward"]+terminal*(vals["energy"]-row_energy)
                close(getattr(row,f"score_{expert}_realized_marked_aud"),marked,
                      f"Greedy candidate score mismatch {stem}:{i}/{expert}")
                score_values.append(marked)
                count+=1
            recorded_scores=np.asarray([getattr(row,f"score_{e}_realized_marked_aud") for e in EXPERTS],float)
            chosen=int(np.argmax(recorded_scores))
            require(row.selected_expert==EXPERTS[chosen],f"Greedy action not selected by saved score {stem}:{i}")
            # Raw independently reconstructed cash can differ by floating roundoff
            # at exact/tiny ties; require the chosen action to remain within AUD
            # accounting tolerance of the independently recomputed maximum.
            require(score_values[chosen] >= max(score_values)-2e-6,
                    f"Greedy chosen action is below independent candidate maximum {stem}:{i}")
            ctrl=np.asarray([planning.iloc[int(row.selected_solver_id)][f"control_{j}"] for j in range(6)],float)
            if row.selected_expert=="fixed_mark":
                ctrl[5]=float(row.chosen_reserve_mw_fixed_mark)
            actual=independent_cash(b,row_energy,ctrl,market,float(alpha[i]))
            expected_row=traj.iloc[i]
            close(expected_row.energy_before_mwh,row_energy,f"Greedy trajectory SOC-before mismatch {stem}:{i}")
            close(expected_row.energy_mwh,actual["energy"],f"Greedy trajectory SOC-after mismatch {stem}:{i}")
            for col,value in (("charge_mw",ctrl[0]),("discharge_mw",ctrl[1]),
                            ("curtail_fraction",float(np.clip(ctrl[2],0,1))),
                            ("enabled_reserve_mw",ctrl[5]),
                            ("curtailed_mw",actual["curtailed"]),
                            ("base_export_mw",actual["base_export"]),
                            ("mean_export_mw",actual["base_export"]+ctrl[5]*alpha[i]),
                            ("peak_export_mw",actual["base_export"]+ctrl[5]),
                            ("reward_aud",actual["reward"]),
                            ("activation_energy_mwh","activation_mwh"),
                            ("base_energy_cash_aud",actual["base_cash"]),
                            ("activation_energy_cash_aud",actual["activation_cash"]),
                            ("capacity_cash_aud",actual["capacity_cash"]),
                            ("degradation_aud",actual["degradation"])):
                if isinstance(value, str):
                    value=actual[value]
                close(expected_row[col],value,f"Greedy trajectory cash/physics mismatch {stem}:{i}/{col}")
            energy=actual["energy"]
            replay_rows.append(actual)
        values=traj.reward_aud.to_numpy(float)
        cash=float(values.sum()); mark=float(terminal*(energy-b["initial_mwh"]))
        passive=float((traj.price*np.minimum(traj.solar_mw,b["connection_mw"])/12).sum())
        row=replay_summary[(replay_summary.activation_seed==seed)&(replay_summary.policy=="hindsight_greedy")].iloc[0]
        close([row.cash_aud,row.inventory_mark_aud,row.marked_value_aud,row.passive_solar_aud,
               row.incremental_marked_value_aud,row.final_soc_mwh],
              [cash,mark,cash+mark,passive,cash+mark-passive,energy],
              f"Replay summary mismatch for {seed}")
    # Validate every fixed baseline summary against its exact source trajectory.
    for row in replay_summary[replay_summary.policy!="hindsight_greedy"].itertuples(index=False):
        source=ROOT/row.source_file
        fixed=read(source)
        final=float(fixed.energy_mwh.iloc[-1])
        cash=float(fixed.reward_aud.sum())
        mark=terminal*(final-b["initial_mwh"])
        passive=float((fixed.price*np.minimum(fixed.solar_mw,b["connection_mw"])/12).sum())
        close([row.intervals,row.cash_aud,row.inventory_mark_aud,row.marked_value_aud,
               row.passive_solar_aud,row.incremental_marked_value_aud,row.final_soc_mwh],
              [len(fixed),cash,mark,cash+mark,passive,cash+mark-passive,final],
              f"Fixed comparison summary mismatch {row.activation_seed}/{row.policy}")
    return count


def main():
    spec=json.loads((OUT/"spec.json").read_text())
    c=json.loads((REF/"run_spec.json").read_text())["config"]
    battery=c["battery"]
    market=pd.read_csv(ROOT/c["validation"]["market"])
    terminal=float(market.RRP.iloc[:4032].median())
    state=read(OUT/"state_gaps.csv")
    proposals=read(OUT/"proposals.csv")
    sampling=read(OUT/"sampling.csv")
    pairwise=read(OUT/"action_equivalence.csv")
    strata=read(OUT/"strata_summary.csv")
    concentration=read(OUT/"gap_concentration.csv")
    path_summary=read(OUT/"path_summary.csv")
    offset_summary=read(OUT/"offset_summary.csv")
    summary=json.loads((OUT/"summary.json").read_text())
    recomputed=check_gap_and_action_tables(state,proposals,pairwise,sampling)
    check_aggregate_tables(state,strata,concentration,path_summary,offset_summary,summary)
    planning=read(OUT/"planning_solver.csv")
    replay_summary=read(OUT/"replay_summary.csv")
    choices={seed:read(OUT/f"hindsight_greedy_iid_{seed}_choices.csv") for seed in c["activation_seeds"]}
    cand_count=audit_replays(c,battery,terminal,market,choices,planning,replay_summary)
    # Record verifiable output digests to bind this accounting certificate.
    outputs=["sampling.csv","proposals.csv","state_gaps.csv","action_equivalence.csv",
             "gap_concentration.csv","strata_summary.csv","path_summary.csv","offset_summary.csv",
             "planning_solver.csv","replay_summary.csv","summary.json"]
    for seed in c["activation_seeds"]:
        outputs.extend([f"hindsight_greedy_iid_{seed}_choices.csv",
                        f"hindsight_greedy_iid_{seed}_trajectory.csv"])
    result=dict(status="passed", checks=["pairwise_control_and_physical_equivalence",
        "state_score_ranking_and_gap_identities","overlapping_strata_and_concentration_summaries",
        "path_and_offset_aggregate_identities","raw_cash_physics_for_all_greedy_candidates",
        "greedy_action_selection_and_trajectory_replay","fixed_baseline_replay_summary_identity"],
        states=len(state), proposals=len(proposals), pairwise_rows=len(pairwise),
        raw_greedy_candidate_actions_checked=cand_count, hindsight_trajectory_rows=3*2016,
        summary_rows=len(replay_summary), source_spec_sha256=sha(OUT/"spec.json"),
        verifier_sha256=sha(Path(__file__)), output_sha256={f:sha(OUT/f) for f in outputs},
        scope="Independent raw-formula and aggregate accounting audit; descriptive July diagnostics only")
    (OUT/"accounting_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    (OUT/"audit_accounting.log").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        attempt=1
        while (OUT/f"accounting_audit_failure_{attempt:02d}.log").exists():
            attempt+=1
        (OUT/f"accounting_audit_failure_{attempt:02d}.log").write_text(traceback.format_exc())
        raise
