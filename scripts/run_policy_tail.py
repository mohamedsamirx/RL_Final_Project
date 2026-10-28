"""Fixed joint-MPC continuation diagnostic on the frozen V5 July sample."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import time
import platform

import numpy as np
import pandas as pd
import sklearn

from run_expert_selector import load_block
from reserve_validation_core import Planner
from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery
from policy_tail_core import (
    EXPERTS, marked_total, winner_set,
    winner_set_shortfall, suffix_cache_key, concentration_top5,
    RANK_TOLERANCE_AUD, MATERIAL_SHORTFALL_AUD,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/policy_tail"
V5 = ROOT / "reports/expert_opportunity"
REF = ROOT / "reports/expert_selector"
START = 6048
H24 = 24
H12 = 12
TAIL24 = H24 - 1
TAIL12 = H12 - 1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def source_paths(config):
    validation = config["validation"]
    source = [Path(__file__), ROOT/"scripts/policy_tail_core.py",
        ROOT/"docs/policy_tail_protocol.md", ROOT/"scripts/run_expert_selector.py",
        ROOT/"scripts/expert_selector_core.py", ROOT/"scripts/reserve_validation_core.py",
        ROOT/"scripts/run_confirmatory.py", ROOT/"src/solar_bidding/fcas.py",
        ROOT/"src/solar_bidding/model.py", ROOT/"configs/expert_selector.json",
        ROOT/"configs/advantage_selector.json", ROOT/"reports/expert_selector/run_spec.json",
        ROOT/"reports/expert_selector/COMPLETE.json", ROOT/"reports/expert_selector/verification.json",
        ROOT/"reports/expert_selector/model_lock.json", ROOT/"reports/expert_selector/models/fqi_42.joblib",
        ROOT/"reports/expert_opportunity/spec.json", ROOT/"reports/expert_opportunity/execution_lock.json",
        ROOT/"reports/expert_opportunity/COMPLETE.json", ROOT/"reports/expert_opportunity/verification.json",
        ROOT/"reports/expert_opportunity/accounting_verification.json",
        ROOT/"reports/expert_opportunity/sampling.csv", ROOT/"reports/expert_opportunity/proposals.csv",
        ROOT/"reports/expert_opportunity/state_gaps.csv", ROOT/"reports/expert_opportunity/planning_solver.csv",
        ROOT/"data/expanded"/validation["name"]/"market.csv",
        ROOT/validation["market"], ROOT/validation["forecast"], ROOT/validation["activation_path"],
        ROOT/"reports/advantage_selector/run_spec.json", ROOT/"reports/advantage_selector/COMPLETE.json",
        ROOT/"reports/advantage_selector/verification.json", ROOT/"reports/advantage_selector/model_lock.json"]
    source.extend(sorted((ROOT/"src/solar_bidding").glob("*.py")))
    for seed in config["learner_seeds"]:
        source.extend([ROOT/f"reports/expert_selector/models/fqi_{seed}.joblib",
                       ROOT/f"reports/advantage_selector/models/adv_fqi_{seed}.joblib"])
    return sorted(set(source))


def freeze_spec(config):
    source = source_paths(config)
    missing = [str(p) for p in source if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen tail inputs: " + ", ".join(missing))
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in source}
    spec = dict(
        scope="Post-outcome fixed-policy tail diagnostic only; no fitting, tuning, promotion, or August data",
        frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        protocol="docs/policy_tail_protocol.md",
        source_hashes=hashes,
        seed_config=dict(trajectory_seeds=list(config["learner_seeds"]),
                         activation_seeds=list(config["activation_seeds"])),
        input_states="V5 sample records at offset<=1992; first proposals from all four experts",
        occurrence_count=1503, proposals_per_state=4, current_activation_branches=[0.0,1.0],
        probability_current_full_call=config["activation_probability"],
        horizon24=dict(total_intervals=24, first_action_interval=1, fixed_joint_tail_intervals=23,
                       endpoint_offset_delta=23),
        horizon12=dict(total_intervals=12, reuse_same_24_branch= True,
                       first_action_interval=1, fixed_joint_tail_intervals=11,
                       endpoint_offset_delta=11, extra_solver_queries=0),
        continuation_policy="joint_nominal; reserve_limit=4MW; original issued forecast variant at each tail decision",
        future_activation="Saved IID path realized requests at each of 23 subsequent intervals; not averaged over its distribution",
        marked_value="Total cash over horizon + July training terminal mark * (endpoint SOC - start SOC)",
        suffix_cache_key=["decision_index", "SOC float.hex()", "activation seed", "horizon endpoint",
                          "joint_nominal", "original"],
        planner_cache_key=["decision_index", "SOC float.hex()", "reserve limit float.hex()", "forecast variant"],
        ranking=dict(tie_tolerance_aud=RANK_TOLERANCE_AUD,
                     material_rank_shortfall_threshold_aud=MATERIAL_SHORTFALL_AUD,
                     top_gap_concentration_fraction=.05,
                     compare_mark_one_step=True, compare_frozen_fqi_and_advantage=True),
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         pandas=pd.__version__, scikit_learn=sklearn.__version__),
        interpretation="Path-conditioned fixed-policy continuation sensitivity, not true expected Q or weekly upper bound")
    write_json(OUT/"spec.json", spec)
    write_json(OUT/"execution_lock.json", dict(
        frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        spec_sha256=digest(OUT/"spec.json")))
    return spec


def seed_planner_cache(planner, bank_path):
    bank=pd.read_csv(bank_path,float_precision="round_trip")
    if not np.array_equal(bank.solve_id.to_numpy(),np.arange(len(bank))):
        raise ValueError("V5 planner solve IDs are not consecutive")
    planner.rows=bank.to_dict("records")
    for row in planner.rows:
        energy=float(row["energy_mwh"])
        if row["energy_hex"] != energy.hex():
            raise ValueError("V5 solver SOC hex mismatch")
        key=(int(row["decision_index"]),energy.hex(),float(row["reserve_limit"]).hex(),row["variant"])
        if key in planner.cache:
            raise ValueError("Duplicate exact key in V5 planner bank")
        action=np.asarray([row[f"control_{j}"] for j in range(6)],float)
        planner.cache[key]=(action,int(row["solve_id"]))
    planner.frozen_v5_bank_rows=len(bank)
    return bank


@dataclass(frozen=True)
class TailResult:
    tail_id: int
    cache_key: tuple | None
    cash_to_end: float
    endpoint_soc: float
    intervals: int
    prefix_cash: tuple
    prefix_soc: tuple


class TailSimulator:
    def __init__(self, frame, activation_paths, planner, battery, start, end_index, output_folder):
        self.frame=frame
        self.paths=activation_paths
        self.planner=planner
        self.battery=battery
        self.start=start
        self.end_index=end_index
        self.output_folder=output_folder
        self.memo={}
        self.steps=[]
        self.memo_hits=0

    def suffix(self, t, energy, activation_seed, end_index):
        key=suffix_cache_key(t,energy,activation_seed,end_index)
        if key in self.memo:
            self.memo_hits+=1
            return self.memo[key],True
        if t > end_index:
            empty=TailResult(-1,None,0.,float(energy),0,tuple([0.]*12),tuple([float(energy)]*12))
            return empty,False
        if not self.start <= t < len(self.frame) or end_index >= len(self.frame):
            raise ValueError("Tail interval falls outside July")
        variant="original"
        prekey=(int(t),float(energy).hex(),float(4.).hex(),variant)
        preexisting=prekey in self.planner.cache
        control,solve_id,solver_cache_hit=self.planner.query(t,float(energy),4.,variant)
        if not solver_cache_hit:
            self.planner.rows[-1]["source"]="new_policy_tail_solver"
        elif preexisting and solve_id < self.planner.frozen_v5_bank_rows:
            cache_source="frozen_v5_solver_bank"
        else:
            cache_source="new_tail_solver_cache"
        if not solver_cache_hit:
            cache_source="new_policy_tail_solver"
        row=self.frame.iloc[t]
        offset=t-self.start
        alpha=float(self.paths[f"iid_{activation_seed}"].iloc[offset])
        executed=execute_joint(self.battery,float(energy),control,float(row.RRP),
                               float(row.RAISE6SECRRP),float(row.solar_mw),alpha)
        child,child_cache_hit=self.suffix(t+1,executed["energy_mwh"],activation_seed,end_index)
        prefix_cash=[0.]*12
        prefix_soc=[float(energy)]*12
        for k in range(1,12):
            child_n=min(k-1,child.intervals)
            prefix_cash[k]=float(executed["reward_aud"]+child.prefix_cash[child_n])
            prefix_soc[k]=float(child.prefix_soc[child_n])
        tail_id=len(self.steps)
        result=TailResult(tail_id,key,float(executed["reward_aud"]+child.cash_to_end),
                          float(child.endpoint_soc),int(1+child.intervals),
                          tuple(prefix_cash),tuple(prefix_soc))
        step=dict(tail_id=tail_id,cache_key="|".join(map(str,key)),decision_index=int(t),
            offset=int(offset),timestamp=str(row.timestamp),activation_seed=int(activation_seed),
            horizon_endpoint_index=int(end_index),energy_before_mwh=float(energy),
            energy_hex=float(energy).hex(),activation_fraction=alpha,solver_id=int(solve_id),
            solver_cache_hit=bool(solver_cache_hit),solver_cache_source=cache_source,
            child_tail_id=int(child.tail_id),cash_aud=float(executed["reward_aud"]),
            base_energy_cash_aud=float(executed["base_energy_cash_aud"]),
            activation_energy_cash_aud=float(executed["activation_energy_cash_aud"]),
            capacity_cash_aud=float(executed["capacity_cash_aud"]),
            degradation_aud=float(executed["degradation_aud"]),
            curtailed_mw=float(executed["curtailed_mw"]),base_export_mw=float(executed["base_export_mw"]),
            charge_mw=float(executed["charge_mw"]),discharge_mw=float(executed["discharge_mw"]),
            enabled_reserve_mw=float(executed["enabled_reserve_mw"]),
            endpoint_soc_mwh=float(result.endpoint_soc),tail_cash_to_end_aud=float(result.cash_to_end),
            tail_intervals=int(result.intervals),cash_first11_aud=float(result.prefix_cash[11]),
            soc_after_first11_mwh=float(result.prefix_soc[11]),
            child_suffix_cache_hit=bool(child_cache_hit),price=float(row.RRP),
            reserve_price=float(row.RAISE6SECRRP),solar_mw=float(row.solar_mw))
        self.steps.append(step)
        self.memo[key]=result
        return result,False


def summarize(outcomes,candidates,states,tail,config,out):
    # One row per local score comparison, with no independent-week inference.
    conc=[]
    for col in ("tail24_gap_to_old_fqi_selected_aud","tail24_gap_to_joint_aud",
                "mark_best_set_tail_shortfall24_aud","expected_tail_correction_span_aud"):
        conc.append(dict(metric=col,**concentration_top5(states[col].to_numpy(float))))
    pd.DataFrame(conc).to_csv(out/"gap_concentration.csv",index=False)
    metrics=("tail24_gap_to_old_fqi_selected_aud","tail24_gap_to_advantage_selected_aud",
             "tail24_gap_to_joint_aud","mark_best_set_tail_shortfall24_aud",
             "fqi_best_set_tail_shortfall24_aud","adv_best_set_tail_shortfall24_aud",
             "expected_tail_correction_span_aud","tail12_gap_to_old_fqi_selected_aud")
    strata_rows=[]
    defs={"all_states":np.ones(len(states),dtype=bool)}
    for name in ("low_soc","high_soc","energy_spike","reserve_price_high","selected_reserve"):
        defs[name]=states[name].to_numpy(bool)
    for name,mask in defs.items():
        sub=states.loc[mask]
        for metric in metrics:
            values=sub[metric].to_numpy(float)
            strata_rows.append(dict(stratum=name,metric=metric,state_count=len(values),
                mean=float(values.mean()) if len(values) else None,
                median=float(np.median(values)) if len(values) else None,
                p90=float(np.quantile(values,.9)) if len(values) else None,
                scope="unweighted overlapping July diagnostic sample"))
    pd.DataFrame(strata_rows).to_csv(out/"strata_summary.csv",index=False)
    path_rows=[]
    for (seed,path),sub in states.groupby(["trajectory_seed","activation_seed"],sort=True):
        record=dict(trajectory_seed=int(seed),activation_seed=int(path),states=len(sub))
        for metric in metrics:
            record[f"mean_{metric}"]=float(sub[metric].mean()) if len(sub) else None
            record[f"median_{metric}"]=float(sub[metric].median()) if len(sub) else None
        path_rows.append(record)
    pd.DataFrame(path_rows).to_csv(out/"path_summary.csv",index=False)
    summary=dict(status="tail_outputs_written_not_yet_independently_verified",
        states=len(states),sample_occurrences=len(states),first_proposals=len(candidates),
        current_branches=len(outcomes),unique_tail_steps=len(tail.steps),suffix_cache_entries=len(tail.memo),
        suffix_memo_hits=int(tail.memo_hits),planner_bank_rows=len(tail.planner.rows),
        newly_solved_tail_plans=int(sum(row.get("source")=="new_policy_tail_solver" for row in tail.planner.rows)),
        expected24_gap_mean_aud=float(states.tail24_gap_to_old_fqi_selected_aud.mean()),
        expected24_gap_median_aud=float(states.tail24_gap_to_old_fqi_selected_aud.median()),
        mark_best_set_shortfall24_mean_aud=float(states.mark_best_set_tail_shortfall24_aud.mean()),
        material_rank_miss_count=int(states.materially_costly_mark_miss24.sum()),
        mark_vs_tail_winner_set_disjoint_fraction=float(states.mark_vs_tail24_disjoint.mean()),
        tail12_vs_tail24_winner_set_disjoint_fraction=float(states.tail12_vs_tail24_winner_sets_disjoint.mean()),
        expected_tail_correction_span_mean_aud=float(states.expected_tail_correction_span_aud.mean()),
        expected12_gap_mean_aud=float(states.tail12_gap_to_old_fqi_selected_aud.mean()),
        limitations=["reused July development week, overlapping hourly origins and paths",
            "future request path is realized/conditioned, not integrated over its distribution",
            "fixed joint_nominal continuation only; not the optimal sequential expert policy",
            "current branch weighted by pi only; tail score is not true expected Q",
            "no August evaluation, policy training, or statistical market inference"])
    write_json(out/"summary.json",summary)
    return summary


def self_state_comparisons(config,frame,paths,terminal,planner,out):
    sampling=read_csv(V5/"sampling.csv")
    proposals=read_csv(V5/"proposals.csv")
    gaps=read_csv(V5/"state_gaps.csv")
    keep=sampling[sampling.offset<=1992].copy().reset_index(drop=True)
    state_ids=set(keep.state_id.astype(int))
    proposals=proposals[proposals.state_id.astype(int).isin(state_ids)].copy()
    gaps=gaps[gaps.state_id.astype(int).isin(state_ids)].copy()
    if len(keep)!=1503 or len(proposals)!=len(keep)*4 or len(gaps)!=len(keep):
        raise ValueError("The frozen V5 sample or its four first-action proposals changed")
    keep["tail_horizon_eligible"]=True
    keep["tail_horizon24_endpoint_index"]=keep.decision_index.astype(int)+23
    keep["tail_horizon12_endpoint_index"]=keep.decision_index.astype(int)+11
    keep.to_csv(out/"sampling.csv",index=False)
    tail=TailSimulator(frame,paths,planner,Battery(**config["battery"]),START,len(frame)-1,out)
    branch_rows=[]
    candidate_rows=[]
    state_records=[]
    pi=float(config["activation_probability"])
    for sample in keep.itertuples(index=False):
        sample_proposals=proposals[proposals.sample_id.astype(str)==str(sample.sample_id)]
        sample_proposals=sample_proposals.set_index("expert").loc[list(EXPERTS)]
        t=int(sample.decision_index)
        off=int(sample.offset)
        end24=t+23
        end12=t+11
        if end24>=len(frame):
            raise ValueError("24-step tail end exceeds July observations")
        e0=float(sample_proposals.energy_mwh.iloc[0])
        market=frame.iloc[t]
        path_activation=float(paths[f"iid_{sample.activation_seed}"].iloc[off])
        if not np.allclose(sample_proposals.actual_activation_fraction.to_numpy(float),
                           path_activation,atol=0.,rtol=0.):
            raise ValueError("V5 proposals and saved activation path disagree")
        expected_vectors={"M1_expected":[],"Q24_expected":[],"Q12_expected":[],
                          "FQI_frozen_sensitivity":[],"adv_frozen_sensitivity":[]}
        for expert in EXPERTS:
            proposal=sample_proposals.loc[expert]
            action=np.asarray([proposal.charge_mw,proposal.discharge_mw,proposal.curtail_fraction,
                               proposal.nominal_post_energy_mwh,proposal.operating_mode,proposal.reserve_mw],float)
            branches={}
            for branch,alpha,weight in (("no_call",0.0,1-pi),("full_call",1.0,pi)):
                first=execute_joint(planner.b,e0,action,float(market.RRP),float(market.RAISE6SECRRP),
                                    float(market.solar_mw),alpha)
                suffix,cache_hit=tail.suffix(t+1,float(first["energy_mwh"]),int(sample.activation_seed),end24)
                q24=marked_total(float(first["reward_aud"])+suffix.cash_to_end,e0,suffix.endpoint_soc,terminal)
                q12=marked_total(float(first["reward_aud"])+suffix.prefix_cash[TAIL12],
                                 e0,suffix.prefix_soc[TAIL12],terminal)
                m1=float(first["reward_aud"]+terminal*(first["energy_mwh"]-e0))
                corr24=float(q24-m1)
                corr12=float(q12-m1)
                if abs((q24-m1)-corr24)>1e-8 or abs((q12-m1)-corr12)>1e-8:
                    raise AssertionError("Tail correction identity failed")
                branches[branch]=dict(first=first,suffix=suffix,cache_hit=cache_hit,
                                      weight=weight,q24=q24,q12=q12,m1=m1,
                                      corr24=corr24,corr12=corr12,alpha=alpha)
            no,call=branches["no_call"],branches["full_call"]
            q24exp=float((1-pi)*no["q24"]+pi*call["q24"])
            q12exp=float((1-pi)*no["q12"]+pi*call["q12"])
            m1exp=float((1-pi)*no["m1"]+pi*call["m1"])
            c24exp=float(q24exp-m1exp)
            c12exp=float(q12exp-m1exp)
            if not np.allclose([c24exp,c12exp],
                    [(1-pi)*no["corr24"]+pi*call["corr24"],
                     (1-pi)*no["corr12"]+pi*call["corr12"]],atol=1e-6,rtol=0):
                raise AssertionError("Expected weighted continuation correction identity failed")
            expected_vectors["M1_expected"].append(m1exp)
            expected_vectors["Q24_expected"].append(q24exp)
            expected_vectors["Q12_expected"].append(q12exp)
            expected_vectors["FQI_frozen_sensitivity"].append(float(proposal.fqi_expected_continued_score_aud))
            expected_vectors["adv_frozen_sensitivity"].append(float(proposal.adv_expected_continued_score_aud))
            candidate_rows.append(dict(sample_id=str(sample.sample_id),state_id=int(sample.state_id),
                trajectory_id=str(sample.trajectory_id),trajectory_seed=int(sample.trajectory_seed),
                activation_seed=int(sample.activation_seed),offset=off,decision_index=t,
                timestamp=str(sample.timestamp),starting_soc_mwh=e0,expert=expert,
                M1_expected_aud=m1exp,Q24_expected_aud=q24exp,Q12_prefix_expected_aud=q12exp,
                expected_tail_correction_aud=c24exp,expected_tail_correction12_aud=c12exp,
                no_call_M1_aud=no["m1"],full_call_M1_aud=call["m1"],
                no_call_Q24_aud=no["q24"],full_call_Q24_aud=call["q24"],
                no_call_Q12_aud=no["q12"],full_call_Q12_aud=call["q12"],
                no_call_tail_cash23_aud=no["suffix"].cash_to_end,
                full_call_tail_cash23_aud=call["suffix"].cash_to_end,
                no_call_endpoint_soc24_mwh=no["suffix"].endpoint_soc,
                full_call_endpoint_soc24_mwh=call["suffix"].endpoint_soc,
                no_call_tail_cash11_aud=no["suffix"].prefix_cash[TAIL12],
                full_call_tail_cash11_aud=call["suffix"].prefix_cash[TAIL12],
                no_call_endpoint_soc12_mwh=no["suffix"].prefix_soc[TAIL12],
                full_call_endpoint_soc12_mwh=call["suffix"].prefix_soc[TAIL12],
                tail_id_no_call=no["suffix"].tail_id,tail_id_full_call=call["suffix"].tail_id,
                tail_cache_hit_no_call=no["cache_hit"],tail_cache_hit_full_call=call["cache_hit"],
                future_path_seed=int(sample.activation_seed),future_request_start_offset=off+1,
                future_request_end_offset=off+23,
                one_step_fqi_max_aud=float(proposal.fqi_expected_continued_score_aud),
                one_step_adv_max_aud=float(proposal.adv_expected_continued_score_aud)))
            for branch,result in branches.items():
                branch_rows.append(dict(sample_id=str(sample.sample_id),state_id=int(sample.state_id),
                    trajectory_id=str(sample.trajectory_id),trajectory_seed=int(sample.trajectory_seed),
                    activation_seed=int(sample.activation_seed),offset=off,decision_index=t,
                    timestamp=str(sample.timestamp),starting_soc_mwh=e0,expert=expert,branch=branch,
                    branch_activation=result["alpha"],branch_probability_weight=result["weight"],
                    observed_current_request=path_activation,first_proposal_solver_id=int(proposal.solver_id),
                    first_control_charge_mw=float(action[0]),first_control_discharge_mw=float(action[1]),
                    first_control_curtail_fraction=float(action[2]),first_control_reserve_mw=float(action[5]),
                    first_cash_aud=float(result["first"]["reward_aud"]),
                    first_next_soc_mwh=float(result["first"]["energy_mwh"]),
                    tail_start_decision_index=t+1,tail_start_soc_mwh=float(result["first"]["energy_mwh"]),
                    tail_id=int(result["suffix"].tail_id),tail_cache_hit=bool(result["cache_hit"]),
                    continuation_intervals=int(result["suffix"].intervals),
                    continuation_cash23_aud=float(result["suffix"].cash_to_end),
                    endpoint_soc24_mwh=float(result["suffix"].endpoint_soc),
                    marked_total24_aud=float(result["q24"]),tail_correction24_aud=float(result["corr24"]),
                    tail_cash11_aud=float(result["suffix"].prefix_cash[TAIL12]),
                    endpoint_soc12_mwh=float(result["suffix"].prefix_soc[TAIL12]),
                    marked_total12_aud=float(result["q12"]),tail_correction12_aud=float(result["corr12"]),
                    endpoint_index24=end24,endpoint_index12=end12))
        q24=np.asarray(expected_vectors["Q24_expected"],float)
        q12=np.asarray(expected_vectors["Q12_expected"],float)
        m1=np.asarray(expected_vectors["M1_expected"],float)
        qfqi=np.asarray(expected_vectors["FQI_frozen_sensitivity"],float)
        qadv=np.asarray(expected_vectors["adv_frozen_sensitivity"],float)
        old_idx=EXPERTS.index(str(sample_proposals.reference_expert.iloc[0]))
        adv_idx=EXPERTS.index(str(sample_proposals.advantage_selected_expert.iloc[0]))
        mark_metrics=winner_set_shortfall(m1,q24)
        fqi_metrics=winner_set_shortfall(qfqi,q24)
        adv_metrics=winner_set_shortfall(qadv,q24)
        correction24=q24-m1
        correction12=q12-m1
        state_record=dict(sample_id=str(sample.sample_id),state_id=int(sample.state_id),
            trajectory_id=str(sample.trajectory_id),trajectory_seed=int(sample.trajectory_seed),
            activation_seed=int(sample.activation_seed),offset=off,decision_index=t,
            timestamp=str(sample.timestamp),starting_soc_mwh=e0,
            old_fqi_selected_expert=EXPERTS[old_idx],advantage_selected_expert=EXPERTS[adv_idx],
            mark_best_set=";".join(EXPERTS[i] for i in winner_set(m1)),
            tail24_best_set=";".join(EXPERTS[i] for i in winner_set(q24)),
            tail12_best_set=";".join(EXPERTS[i] for i in winner_set(q12)),
            tail12_vs_tail24_winner_sets_disjoint=not bool(set(winner_set(q12)).intersection(winner_set(q24))),
            fqi_sensitivity_best_set=";".join(EXPERTS[i] for i in winner_set(qfqi)),
            adv_sensitivity_best_set=";".join(EXPERTS[i] for i in winner_set(qadv)),
            mark_vs_tail24_disjoint=mark_metrics["winner_sets_disjoint"],
            fqi_sensitivity_vs_tail24_disjoint=fqi_metrics["winner_sets_disjoint"],
            adv_sensitivity_vs_tail24_disjoint=adv_metrics["winner_sets_disjoint"],
            mark_best_set_tail_shortfall24_aud=mark_metrics["continuation_best_minus_reference_winner_set_aud"],
            materially_costly_mark_miss24=mark_metrics["materially_costly"],
            fqi_best_set_tail_shortfall24_aud=fqi_metrics["continuation_best_minus_reference_winner_set_aud"],
            adv_best_set_tail_shortfall24_aud=adv_metrics["continuation_best_minus_reference_winner_set_aud"],
            tail24_gap_to_old_fqi_selected_aud=float(q24.max()-q24[old_idx]),
            tail24_gap_to_advantage_selected_aud=float(q24.max()-q24[adv_idx]),
            tail24_gap_to_joint_aud=float(q24.max()-q24[1]),tail24_span_aud=float(q24.max()-q24.min()),
            tail12_gap_to_old_fqi_selected_aud=float(q12.max()-q12[old_idx]),
            tail12_gap_to_advantage_selected_aud=float(q12.max()-q12[adv_idx]),
            tail12_gap_to_joint_aud=float(q12.max()-q12[1]),tail12_span_aud=float(q12.max()-q12.min()),
            expected_tail_correction_span_aud=float(correction24.max()-correction24.min()),
            expected_tail_correction12_span_aud=float(correction12.max()-correction12.min()),
            low_soc=bool(e0<=1),high_soc=bool(e0>=19),
            energy_spike=bool(abs(float(sample_proposals.actual_p.iloc[0]))>=1000),
            reserve_price_high=bool(float(sample_proposals.actual_q.iloc[0])>=100),
            selected_reserve=bool(float(sample_proposals.loc[EXPERTS[old_idx],"reserve_mw"])>1e-7))
        for j,e in enumerate(EXPERTS):
            state_record[f"M1_expected_{e}_aud"]=float(m1[j])
            state_record[f"Q24_expected_{e}_aud"]=float(q24[j])
            state_record[f"Q12_prefix_expected_{e}_aud"]=float(q12[j])
            state_record[f"FQI_one_step_sensitivity_{e}_aud"]=float(qfqi[j])
            state_record[f"Adv_one_step_sensitivity_{e}_aud"]=float(qadv[j])
            state_record[f"tail_correction24_{e}_aud"]=float(q24[j]-m1[j])
            state_record[f"tail_correction12_{e}_aud"]=float(q12[j]-m1[j])
        state_records.append(state_record)
    return pd.DataFrame(branch_rows), pd.DataFrame(candidate_rows), pd.DataFrame(state_records), tail


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("Existing policy-tail artifacts preserved; refusing overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((REF / "run_spec.json").read_text())["config"]
    if (json.loads((V5 / "verification.json").read_text())["status"] != "passed"
            or json.loads((V5 / "accounting_verification.json").read_text())["status"] != "passed"):
        raise RuntimeError("Both V5 audits must pass before policy-tail run")
    spec = freeze_spec(config)
    frame, points, previous_q, terminal, paths, _context, _ = load_block(config["validation"])
    battery = Battery(**config["battery"])
    planner = Planner(battery, points, previous_q, START, terminal)
    bank = seed_planner_cache(planner, V5 / "planning_solver.csv")
    outcomes, candidates, states, tail = self_state_comparisons(
        config, frame, paths, terminal, planner, OUT)
    pd.DataFrame(outcomes).to_csv(OUT / "branch_outcomes.csv", index=False)
    pd.DataFrame(candidates).to_csv(OUT / "candidate_comparison.csv", index=False)
    states.to_csv(OUT / "state_tail_scores.csv", index=False)
    states[["sample_id", "state_id", "trajectory_seed", "activation_seed", "offset",
        "mark_best_set", "tail24_best_set", "tail12_best_set", "fqi_sensitivity_best_set",
        "adv_sensitivity_best_set", "mark_vs_tail24_disjoint", "fqi_sensitivity_vs_tail24_disjoint",
        "adv_sensitivity_vs_tail24_disjoint", "tail12_vs_tail24_winner_sets_disjoint",
        "mark_best_set_tail_shortfall24_aud", "materially_costly_mark_miss24",
        "tail24_gap_to_old_fqi_selected_aud", "tail24_gap_to_advantage_selected_aud",
        "tail24_gap_to_joint_aud", "tail12_gap_to_old_fqi_selected_aud"]].to_csv(
            OUT / "rank_reversals.csv", index=False)
    pd.DataFrame(tail.steps).to_csv(OUT / "tail_steps.csv", index=False)
    planning = pd.DataFrame(planner.rows)
    if "source" not in planning:
        planning["source"] = "frozen_v5_solver_bank"
    planning["source"] = planning["source"].fillna("frozen_v5_solver_bank")
    planning.to_csv(OUT / "solver.csv", index=False)
    summary = summarize(outcomes, candidates, states, tail, config, OUT)
    summary.update(source_v5_solver_bank_rows=len(bank), planning_solver_rows=len(planning),
        new_solver_rows=sum(row.get("source") == "new_policy_tail_solver" for row in planner.rows),
        eligible_offsets_per_path=int(states.offset.nunique()), hourly_window_overlap_intervals=12,
        tail12_vs_tail24_winner_set_disjoint_fraction=float(
            states.tail12_vs_tail24_winner_sets_disjoint.mean()))
    write_json(OUT / "summary.json", summary)
    complete = dict(status="complete", states=len(states), candidate_first_actions=len(candidates),
        current_branch_outcomes=len(outcomes), tail_suffix_steps=len(tail.steps),
        suffix_cache_entries=len(tail.memo), suffix_cache_hits=tail.memo_hits,
        horizon24_intervals=24, horizon12_prefix_intervals=12, solver_rows=len(planning),
        source_v5_solver_bank_rows=len(bank),
        new_tail_solvers=sum(row.get("source") == "new_policy_tail_solver" for row in planner.rows),
        source_hashes=len(spec["source_hashes"]), August_accessed=False, learner_fit=False)
    write_json(OUT / "COMPLETE.json", complete)
    print(json.dumps(complete, indent=2))


if __name__ == "__main__":
    main()
