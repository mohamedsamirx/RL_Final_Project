"""Independent provenance, physics, cache, and ranking audit for policy-tail outputs."""
from pathlib import Path
import hashlib
import json
import sys
import traceback
import gzip

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
import verify_expert_selector as upstream  # noqa: E402
from expert_selector_core import EXPERTS  # noqa: E402
from run_expert_selector import load_block  # noqa: E402
from solar_bidding.model import Battery  # noqa: E402

OUT = ROOT/"reports/policy_tail"
V5 = ROOT/"reports/expert_opportunity"
REF = ROOT/"reports/expert_selector"
ADV = ROOT/"reports/advantage_selector"
START = 6048
PI = 1/96
ABS_TOL = 8e-7
REL_TOL = 1e-9
RANK_TOL = 1e-6


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b, message, atol=ABS_TOL, rtol=REL_TOL):
    if not np.allclose(np.asarray(a, float), np.asarray(b, float), atol=atol, rtol=rtol, equal_nan=False):
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def independent_cash(b, energy, action, market, activation):
    c, d, f, _, _, reserve = map(float, action)
    c = 0.0 if abs(c) < 1e-7 else c
    d = 0.0 if abs(d) < 1e-7 else d
    reserve = 0.0 if abs(reserve) < 1e-7 else reserve
    f = float(np.clip(f, 0, 1))
    nominal = energy + b.eta_charge*c/12-d/(12*b.eta_discharge)
    curtailed = max(float(market.solar_mw)*f,
                    float(market.solar_mw)+d-c+reserve-b.connection_mw, 0.0)
    base = float(market.solar_mw)-curtailed+d-c
    activation_mwh = reserve*float(activation)/12
    endpoint = float(np.clip(nominal-activation_mwh/b.eta_discharge, 0, b.capacity_mwh))
    base_cash = float(market.RRP)*base/12
    activation_cash = float(market.RRP)*activation_mwh
    capacity_cash = float(market.RAISE6SECRRP)*reserve/12
    degradation = b.degradation_aud_mwh*((c+d)/12+activation_mwh)
    reward = base_cash+activation_cash+capacity_cash-degradation
    return dict(nominal=nominal, endpoint=endpoint, curtailed=curtailed, base=base,
        activation_mwh=activation_mwh, base_cash=base_cash, activation_cash=activation_cash,
        capacity_cash=capacity_cash, degradation=degradation, reward=reward,
        mean_export=base+reserve*float(activation), peak_export=base+reserve)


def winner_set(values, tol=RANK_TOL):
    x = np.asarray(values, float)
    best = float(np.max(x))
    return tuple(i for i, v in enumerate(x) if best-float(v) <= tol)


def shortfall(reference, continuation):
    wins = winner_set(reference)
    tail_wins = winner_set(continuation)
    best_among = max(float(continuation[i]) for i in wins)
    return dict(wins=wins, tail_wins=tail_wins, disjoint=not bool(set(wins)&set(tail_wins)),
        shortfall=float(np.max(continuation)-best_among), best_among=best_among)


def check_sources(config):
    spec = json.loads((OUT/"spec.json").read_text())
    lock = json.loads((OUT/"execution_lock.json").read_text())
    require(digest(OUT/"spec.json") == lock["spec_sha256"], "Policy-tail execution-lock digest mismatch")
    for rel, expected in spec["source_hashes"].items():
        require((ROOT/rel).is_file() and digest(ROOT/rel) == expected, f"Frozen policy-tail source changed: {rel}")
    require("Post-outcome" in spec["scope"] and "no fitting" in spec["scope"].lower()
            and "August" in spec["scope"], "Scope lock changed")
    require(spec["continuation_policy"].startswith("joint_nominal"), "Unexpected continuation policy")
    require(spec["horizon24"]["total_intervals"] == 24 and spec["horizon12"]["total_intervals"] == 12,
            "Frozen tail horizons mismatch")
    require(spec["horizon12"]["extra_solver_queries"] == 0 and spec["current_activation_branches"] == [0., 1.],
            "Prefix or current activation design changed")
    require(spec["probability_current_full_call"] == PI, "Current activation probability mismatch")
    for upstream_report in (V5/"verification.json", V5/"accounting_verification.json",
                            REF/"verification.json", ADV/"verification.json"):
        report = json.loads(upstream_report.read_text())
        require(report["status"] == "passed", f"Prerequisite audit not passed: {upstream_report}")
    complete = json.loads((OUT/"COMPLETE.json").read_text())
    require(complete["status"] == "complete" and complete["August_accessed"] is False
            and complete["learner_fit"] is False, "Producer completion/scope mismatch")
    return spec, complete


def check_attempt01():
    attempt=ROOT/"reports/policy_tail_attempt_01"
    lock=json.loads((attempt/"execution_lock.json").read_text())
    manifest=json.loads((attempt/"source_snapshot/manifest.json").read_text())
    spec_path=attempt/"spec.json"
    require(digest(spec_path)==lock["spec_sha256"]==manifest["attempt_spec_sha256"],
            "Attempt-01 lock/spec/manifest hashes disagree")
    spec=json.loads(spec_path.read_text())
    for rel,entry in manifest["sources"].items():
        raw=gzip.open(attempt/"source_snapshot"/entry["snapshot_gzip"],"rb").read()
        require(hashlib.sha256(raw).hexdigest()==entry["sha256"],f"Attempt-01 source snapshot hash mismatch {rel}")
        require(spec["source_hashes"].get(rel)==entry["sha256"],f"Attempt-01 source hash differs from lock {rel}")
    log=(attempt/"run_interruption.log").read_text()
    require("KeyboardInterrupt" in log and "did not produce any tail score tables" in log,
            "Attempt-01 interruption note does not document the no-score interruption")
    score_outputs=("branch_outcomes.csv","candidate_comparison.csv","tail_steps.csv","solver.csv","COMPLETE.json")
    require(not any((attempt/name).exists() for name in score_outputs),"Attempt-01 unexpectedly contains numerical score outputs")
    return dict(spec_sha256=lock["spec_sha256"],snapshot_sources=len(manifest["sources"]),
                no_score_outputs=True,interrupted_during_first_solve=True)


def check_eligibility(spec, config, frame, paths, sample, candidate, branches):
    source_sample = read_csv(V5/"sampling.csv")
    eligible = source_sample[source_sample.offset <= 1992].copy().reset_index(drop=True)
    require(len(eligible) == 1503 and eligible.offset.nunique() == 167, "Frozen V5 eligible origin count mismatch")
    require(len(sample) == len(eligible), "Policy-tail sample row count mismatch")
    expected_sample = eligible.copy()
    expected_sample["tail_horizon_eligible"] = True
    expected_sample["tail_horizon24_endpoint_index"] = expected_sample.decision_index.astype(int)+23
    expected_sample["tail_horizon12_endpoint_index"] = expected_sample.decision_index.astype(int)+11
    require(sample.columns.tolist() == expected_sample.columns.tolist(), "Tail sample schema/order mismatch")
    for col in expected_sample:
        a, b = sample[col], expected_sample[col]
        if a.dtype == object:
            require(a.astype(str).tolist() == b.astype(str).tolist(), f"Tail sample identity mismatch: {col}")
        elif a.dtype == bool:
            require(np.array_equal(a.to_numpy(bool), b.to_numpy(bool)), f"Tail sample boolean mismatch: {col}")
        else:
            close(a, b, f"Tail sample numeric mismatch: {col}", atol=0, rtol=0)
    source_proposals = read_csv(V5/"proposals.csv")
    source_proposals = source_proposals[source_proposals.state_id.astype(int).isin(set(eligible.state_id.astype(int)))]
    require(len(source_proposals) == 1503*4 and len(candidate) == 1503*4, "Tail candidate count mismatch")
    require(len(branches) == 1503*4*2, "Current-activation branch count mismatch")
    require(not candidate.sample_id.is_unique, "Candidate table must contain four rows per state")
    source_by_key = {(str(r.sample_id), str(r.expert)): r for r in source_proposals.itertuples(index=False)}
    cand_by_key = {(str(r.sample_id), str(r.expert)): r for r in candidate.itertuples(index=False)}
    require(set(source_by_key) == set(cand_by_key), "Tail candidate identity set differs from V5 proposals")
    for (sid, expert), source in source_by_key.items():
        cand = cand_by_key[(sid, expert)]
        require(int(cand.state_id) == int(source.state_id) and int(cand.decision_index) == int(source.decision_index),
                f"Candidate state identity mismatch {sid}/{expert}")
        close(cand.starting_soc_mwh, source.energy_mwh, f"Candidate SOC differs from V5 {sid}/{expert}", atol=0, rtol=0)
        close(cand.M1_expected_aud, source.expected_pi_marked_value_aud,
              f"M1 source mismatch {sid}/{expert}")
        close(cand.one_step_fqi_max_aud,source.fqi_expected_continued_score_aud,
              f"FQI sensitivity source mismatch {sid}/{expert}")
        close(cand.one_step_adv_max_aud,source.adv_expected_continued_score_aud,
              f"Advantage sensitivity source mismatch {sid}/{expert}")
        off, seed = int(source.offset), int(source.activation_seed)
        t = int(source.decision_index)
        require(t == START+off and int(cand.offset) == off, f"Candidate date mapping mismatch {sid}")
        require(str(source.timestamp) == str(frame.timestamp.iloc[t]), f"V5 state timestamp mismatch {sid}")
        alpha = float(paths[f"iid_{seed}"].iloc[off])
        close(source.actual_activation_fraction, alpha, f"V5 path activation mismatch {sid}/{expert}", atol=0, rtol=0)
        require(t+23 < len(frame) and int(cand.decision_index)+23 == t+23,
                f"Candidate endpoint out of range {sid}")
    branch_keys = {(str(r.sample_id), str(r.expert), str(r.branch)) for r in branches.itertuples(index=False)}
    required = {(sid, e, branch) for sid, e in source_by_key for branch in ("no_call", "full_call")}
    require(branch_keys == required, "Branch outcome keys incomplete or duplicated")
    return source_by_key, cand_by_key


def check_solver_bank(config, frame, points, terminal, battery, solver, tail_steps):
    v5bank = read_csv(V5/"planning_solver.csv")
    require(len(v5bank) == 9088 and len(solver) >= len(v5bank), "V5 planner bank length mismatch")
    require(np.array_equal(solver.solve_id.to_numpy(), np.arange(len(solver))), "Policy-tail solve IDs not consecutive")
    for col in v5bank.columns:
        if pd.api.types.is_numeric_dtype(v5bank[col]):
            close(solver.iloc[:len(v5bank)][col], v5bank[col], f"V5 bank prefix changed: {col}", atol=1e-12, rtol=0)
        else:
            require(solver.iloc[:len(v5bank)][col].astype(str).tolist() == v5bank[col].astype(str).tolist(),
                    f"V5 bank prefix changed: {col}")
    require((solver.iloc[len(v5bank):].source.astype(str) == "new_policy_tail_solver").all(),
            "Tail solve rows have an invalid provenance label")
    cert = upstream.verify_solver_bank(solver, frame, points, terminal, battery, "policy-tail solver bank")
    keys = [(int(r.decision_index), float(r.energy_mwh).hex(), float(r.reserve_limit).hex(), str(r.variant))
            for r in solver.itertuples(index=False)]
    require(len(keys) == len(set(keys)), "Solver bank has duplicate exact planner cache keys")
    used_solver_ids = set(tail_steps.solver_id.astype(int))
    new_ids = set(solver.loc[len(v5bank):, "solve_id"].astype(int))
    require(new_ids <= used_solver_ids, "Unreferenced new policy-tail solver records")
    return cert, len(v5bank)


def tail_chain(tail_id, step_by_id, frame, paths, battery, solver):
    chain, seen = [], set()
    current = int(tail_id)
    while current >= 0:
        require(current in step_by_id and current not in seen, f"Missing/cyclic suffix link at tail id {current}")
        seen.add(current)
        row = step_by_id[current]
        chain.append(row)
        child = int(row.child_tail_id)
        if child >= 0:
            require(child < current, f"Suffix children must precede parents in postorder: {current}->{child}")
        current = child
    for i, row in enumerate(chain):
        t = int(row.decision_index)
        require(int(row.offset) == t-START and str(row.timestamp) == str(frame.timestamp.iloc[t]),
                f"Tail step date mapping mismatch {row.tail_id}")
        require(int(row.horizon_endpoint_index) >= t and int(row.activation_seed) in (1701,1702,1703),
                f"Tail step endpoint/path mismatch {row.tail_id}")
        if i+1 < len(chain):
            child = chain[i+1]
            require(int(child.decision_index) == t+1 and int(child.activation_seed) == int(row.activation_seed)
                    and int(child.horizon_endpoint_index) == int(row.horizon_endpoint_index),
                    f"Suffix temporal/path link mismatch {row.tail_id}")
            close(child.energy_before_mwh, independent_cash(battery, float(row.energy_before_mwh),
                  np.asarray([row.charge_mw,row.discharge_mw,0.,0.,0.,row.enabled_reserve_mw]),
                  frame.iloc[t], float(row.activation_fraction))["endpoint"],
                  f"Suffix SOC link mismatch {row.tail_id}")
        else:
            require(int(row.child_tail_id) == -1, "Suffix chain did not terminate")
    return chain


def check_tail_steps(config, frame, paths, battery, solver, steps):
    require(len(steps) > 0 and steps.tail_id.is_unique, "Tail step IDs are empty or duplicated")
    require(steps.tail_id.astype(int).tolist() == list(range(len(steps))), "Tail step IDs are not contiguous")
    step_by_id = {int(r.tail_id): r for r in steps.itertuples(index=False)}
    keys = steps.cache_key.astype(str).tolist()
    require(len(keys) == len(set(keys)), "Duplicate memoized tail suffix keys")
    reconstructed = {}
    for tid, row in step_by_id.items():
        t, off, seed = int(row.decision_index), int(row.offset), int(row.activation_seed)
        e = float(row.energy_before_mwh)
        require(row.energy_hex == e.hex(), f"Tail state SOC hex mismatch {tid}")
        expected_key = "|".join(map(str, (t, e.hex(), seed, int(row.horizon_endpoint_index), "joint_nominal", "original")))
        require(row.cache_key == expected_key, f"Tail memo key mismatch {tid}")
        require(int(row.solver_id) < len(solver), f"Tail solver id out of range {tid}")
        s = solver.iloc[int(row.solver_id)]
        require(int(s.decision_index) == t and float(s.energy_mwh).hex() == e.hex()
                and float(s.reserve_limit) == 4.0 and s.variant == "original",
                f"Tail step lacks exact joint/original solver query {tid}")
        alpha = float(paths[f"iid_{seed}"].iloc[off])
        close(row.activation_fraction, alpha, f"Tail activation not matched to saved path {tid}", atol=0, rtol=0)
        market = frame.iloc[t]
        close([row.price,row.reserve_price,row.solar_mw],
              [market.RRP,market.RAISE6SECRRP,market.solar_mw], f"Tail market input mismatch {tid}", atol=0, rtol=0)
        control = np.asarray([s[f"control_{j}"] for j in range(6)], float)
        for col, value in (("charge_mw",control[0]),("discharge_mw",control[1]),
                           ("enabled_reserve_mw",control[5])):
            close(getattr(row,col),value,f"Tail control differs from solver {tid}/{col}")
        cash = independent_cash(battery,e,control,market,alpha)
        checks=(("cash_aud","reward"),("base_energy_cash_aud","base_cash"),
                ("activation_energy_cash_aud","activation_cash"),("capacity_cash_aud","capacity_cash"),
                ("degradation_aud","degradation"),("curtailed_mw","curtailed"),
                ("base_export_mw","base"))
        for col,key in checks:
            close(getattr(row,col),cash[key],f"Independent tail cash/physics mismatch {tid}/{col}")
        child_id = int(row.child_tail_id)
        if child_id < 0:
            child_cash, endpoint, intervals = 0.0, cash["endpoint"], 0
        else:
            child = step_by_id[child_id]
            child_cash, endpoint, intervals = float(child.tail_cash_to_end_aud), float(child.endpoint_soc_mwh), int(child.tail_intervals)
        close(row.tail_cash_to_end_aud,cash["reward"]+child_cash,f"Tail suffix cash recursion mismatch {tid}")
        close(row.endpoint_soc_mwh,endpoint,f"Tail suffix endpoint recursion mismatch {tid}")
        require(int(row.tail_intervals)==intervals+1,f"Tail suffix interval recursion mismatch {tid}")
        # Independently walk up to the first eleven continuation intervals.
        chain = tail_chain(tid,step_by_id,frame,paths,battery,solver)
        prefix = chain[:11]
        prefix_cash = sum(float(x.cash_aud) for x in prefix)
        prefix_soc = float(prefix[-1].energy_before_mwh)
        last = prefix[-1]
        last_s = solver.iloc[int(last.solver_id)]
        last_action = np.asarray([last_s[f"control_{j}"] for j in range(6)],float)
        prefix_soc = independent_cash(battery,prefix_soc,last_action,frame.iloc[int(last.decision_index)],
                                      float(last.activation_fraction))["endpoint"]
        close(row.cash_first11_aud,prefix_cash,f"Tail first-11 cash mismatch {tid}")
        close(row.soc_after_first11_mwh,prefix_soc,f"Tail first-11 SOC mismatch {tid}")
        reconstructed[tid] = chain
    return step_by_id, reconstructed


def check_cache_events(branches, step_by_id, chains, solver, v5_rows):
    memo_seen=set()
    planner_cache={}
    for r in solver.iloc[:v5_rows].itertuples(index=False):
        key=(int(r.decision_index),float(r.energy_mwh).hex(),float(r.reserve_limit).hex(),str(r.variant))
        require(key not in planner_cache,"Duplicate V5 planner cache key")
        planner_cache[key]=int(r.solve_id)
    next_id=v5_rows
    first_tail_rows=set()
    for branch in branches.itertuples(index=False):
        tid=int(branch.tail_id)
        chain=chains[tid]
        root=chain[0]
        rootkey=str(root.cache_key)
        was_memoized=rootkey in memo_seen
        require(bool(branch.tail_cache_hit)==was_memoized,
                f"Suffix-cache hit flag mismatch {branch.sample_id}/{branch.expert}/{branch.branch}")
        if not was_memoized:
            for step in chain:
                cachekey=str(step.cache_key)
                if cachekey in memo_seen:
                    break
                if int(step.tail_id) in first_tail_rows:
                    raise AssertionError(f"Tail result created twice for ID {step.tail_id}")
                first_tail_rows.add(int(step.tail_id))
                childkey=None
                if int(step.child_tail_id)>=0:
                    childkey=str(step_by_id[int(step.child_tail_id)].cache_key)
                expect_child_hit=bool(childkey in memo_seen) if childkey is not None else False
                require(bool(step.child_suffix_cache_hit)==expect_child_hit,
                        f"Child suffix-cache hit mismatch tail_id={step.tail_id}")
                planner_key=(int(step.decision_index),float(step.energy_before_mwh).hex(),float(4.).hex(),"original")
                exists=planner_key in planner_cache
                expected_solver=planner_cache[planner_key] if exists else next_id
                require(int(step.solver_id)==expected_solver,
                        f"Planner solve ID/cache first-use sequence mismatch tail_id={step.tail_id}")
                require(bool(step.solver_cache_hit)==exists,
                        f"Planner exact-key hit flag mismatch tail_id={step.tail_id}")
                source=("frozen_v5_solver_bank" if expected_solver<v5_rows else
                        "new_tail_solver_cache" if exists else "new_policy_tail_solver")
                require(str(step.solver_cache_source)==source,
                        f"Planner cache-source mismatch tail_id={step.tail_id}")
                if exists:
                    require(planner_cache[planner_key]==int(step.solver_id),"Cached solver identity changed")
                else:
                    planner_cache[planner_key]=next_id
                    next_id+=1
            memo_seen.update(str(x.cache_key) for x in chain)
    require(first_tail_rows==set(step_by_id),"Some unique tail suffix rows were never first-created by a branch")
    require(next_id==len(solver),"New tail solver rows have missing or extra first-use queries")
    branch_hits=int(branches.tail_cache_hit.sum())
    recursive_child_hits=sum(bool(row.child_suffix_cache_hit) for row in step_by_id.values())
    return dict(unique_suffixes=len(memo_seen),branch_root_memo_hits=branch_hits,
                recursive_child_memo_hits=recursive_child_hits,
                total_memo_hits=branch_hits+recursive_child_hits,
                planner_cache_keys=len(planner_cache),new_solver_first_uses=next_id-v5_rows)


def check_branch_scores(config, frame, battery, terminal, sample, source_proposals,
                        candidates, branches, step_by_id, chains):
    cand_map={(str(r.sample_id),str(r.expert)):r for r in candidates.itertuples(index=False)}
    branch_map={(str(r.sample_id),str(r.expert),str(r.branch)):r for r in branches.itertuples(index=False)}
    source_map=source_proposals
    for s in sample.itertuples(index=False):
        sid=str(s.sample_id)
        t=int(s.decision_index)
        e0=float(source_map[(sid,EXPERTS[0])].energy_mwh)
        market=frame.iloc[t]
        for expert in EXPERTS:
            src=source_map[(sid,expert)]
            c=cand_map[(sid,expert)]
            action=np.asarray([src.charge_mw,src.discharge_mw,src.curtail_fraction,
                               src.nominal_post_energy_mwh,src.operating_mode,src.reserve_mw],float)
            result_by_branch={}
            for branch,alpha,weight in (("no_call",0.,1-PI),("full_call",1.,PI)):
                row=branch_map[(sid,expert,branch)]
                first=independent_cash(battery,e0,action,market,alpha)
                close(row.branch_activation,alpha,f"Current branch alpha mismatch {sid}/{expert}/{branch}",atol=0,rtol=0)
                close(row.branch_probability_weight,weight,f"Current branch weight mismatch {sid}/{expert}/{branch}",atol=0,rtol=0)
                close(row.observed_current_request,float(src.actual_activation_fraction),
                      f"Observed request field mismatch {sid}/{expert}/{branch}",atol=0,rtol=0)
                require(int(row.first_proposal_solver_id)==int(src.solver_id),f"First proposal solver ref mismatch {sid}/{expert}")
                close([row.first_control_charge_mw,row.first_control_discharge_mw,
                       row.first_control_curtail_fraction,row.first_control_reserve_mw],
                      [action[0],action[1],action[2],action[5]],f"First action controls mismatch {sid}/{expert}/{branch}")
                close(row.first_cash_aud,first["reward"],f"First action cash mismatch {sid}/{expert}/{branch}")
                close(row.first_next_soc_mwh,first["endpoint"],f"First action SOC mismatch {sid}/{expert}/{branch}")
                require(int(row.tail_start_decision_index)==t+1 and int(row.endpoint_index24)==t+23
                        and int(row.endpoint_index12)==t+11,f"Branch horizon indices mismatch {sid}/{expert}/{branch}")
                close(row.tail_start_soc_mwh,first["endpoint"],f"Tail start SOC mismatch {sid}/{expert}/{branch}")
                tail_id=int(row.tail_id)
                chain=chains[tail_id]
                require(int(chain[0].decision_index)==t+1 and int(chain[-1].decision_index)==t+23
                        and int(chain[0].activation_seed)==int(s.activation_seed),
                        f"Tail chain dates/path mismatch {sid}/{expert}/{branch}")
                tail_cash=sum(float(x.cash_aud) for x in chain)
                # The next SOC is stored on the parent suffix record; it is also the SOC after the last action.
                endpoint=float(step_by_id[tail_id].endpoint_soc_mwh)
                close(row.continuation_intervals,len(chain),f"Tail continuation length mismatch {sid}/{expert}/{branch}")
                close(row.continuation_cash23_aud,tail_cash,f"Tail continuation cash mismatch {sid}/{expert}/{branch}")
                close(row.endpoint_soc24_mwh,endpoint,f"Tail endpoint SOC mismatch {sid}/{expert}/{branch}")
                prefix=chain[:11]
                prefix_cash=sum(float(x.cash_aud) for x in prefix)
                # tail_steps stores first-11 endpoint directly for every suffix node.
                prefix_end=float(step_by_id[tail_id].soc_after_first11_mwh)
                close(row.tail_cash11_aud,prefix_cash,f"Tail prefix cash mismatch {sid}/{expert}/{branch}")
                close(row.endpoint_soc12_mwh,prefix_end,f"Tail prefix SOC mismatch {sid}/{expert}/{branch}")
                m1=first["reward"]+terminal*(first["endpoint"]-e0)
                q24=first["reward"]+tail_cash+terminal*(endpoint-e0)
                q12=first["reward"]+prefix_cash+terminal*(prefix_end-e0)
                close(row.marked_total24_aud,q24,f"Branch marked Q24 mismatch {sid}/{expert}/{branch}")
                close(row.marked_total12_aud,q12,f"Branch marked Q12 mismatch {sid}/{expert}/{branch}")
                close(row.tail_correction24_aud,q24-m1,f"Branch continuation correction mismatch {sid}/{expert}/{branch}")
                close(row.tail_correction12_aud,q12-m1,f"Branch prefix correction mismatch {sid}/{expert}/{branch}")
                result_by_branch[branch]=(m1,q24,q12,tail_cash,endpoint,prefix_cash,prefix_end)
            no,call=result_by_branch["no_call"],result_by_branch["full_call"]
            m1=(1-PI)*no[0]+PI*call[0]
            q24=(1-PI)*no[1]+PI*call[1]
            q12=(1-PI)*no[2]+PI*call[2]
            close(c.M1_expected_aud,m1,f"Candidate M1 expectation mismatch {sid}/{expert}")
            close(c.Q24_expected_aud,q24,f"Candidate Q24 expectation mismatch {sid}/{expert}")
            close(c.Q12_prefix_expected_aud,q12,f"Candidate Q12 expectation mismatch {sid}/{expert}")
            close(c.expected_tail_correction_aud,q24-m1,f"Expected Q24-M1 mismatch {sid}/{expert}")
            close(c.expected_tail_correction12_aud,q12-m1,f"Expected Q12-M1 mismatch {sid}/{expert}")
            close(c.no_call_tail_cash23_aud,no[3],f"Candidate no-call tail cash mismatch {sid}/{expert}")
            close(c.full_call_tail_cash23_aud,call[3],f"Candidate call tail cash mismatch {sid}/{expert}")
            close(c.no_call_endpoint_soc24_mwh,no[4],f"Candidate no-call endpoint mismatch {sid}/{expert}")
            close(c.full_call_endpoint_soc24_mwh,call[4],f"Candidate call endpoint mismatch {sid}/{expert}")
            close(c.no_call_tail_cash11_aud,no[5],f"Candidate no-call prefix cash mismatch {sid}/{expert}")
            close(c.full_call_tail_cash11_aud,call[5],f"Candidate call prefix cash mismatch {sid}/{expert}")
            close(c.no_call_endpoint_soc12_mwh,no[6],f"Candidate no-call prefix endpoint mismatch {sid}/{expert}")
            close(c.full_call_endpoint_soc12_mwh,call[6],f"Candidate call prefix endpoint mismatch {sid}/{expert}")


def check_rankings(sample, source_map, candidates, states, reversals):
    cand_map={(str(r.sample_id),str(r.expert)):r for r in candidates.itertuples(index=False)}
    state_map={str(r.sample_id):r for r in states.itertuples(index=False)}
    require(set(state_map)==set(sample.sample_id.astype(str)), "State-tail score identities mismatch")
    require(len(states)==len(sample)==1503 and len(candidates)==len(sample)*4, "State/candidate counts mismatch")
    rev_map={str(r.sample_id):r for r in reversals.itertuples(index=False)}
    require(set(rev_map)==set(state_map), "Rank reversal rows do not cover all states")
    for s in sample.itertuples(index=False):
        sid=str(s.sample_id)
        cand=[cand_map[(sid,e)] for e in EXPERTS]
        def vector(field):
            return np.asarray([float(getattr(row,field)) for row in cand],float)
        m1,q24,q12=vector("M1_expected_aud"),vector("Q24_expected_aud"),vector("Q12_prefix_expected_aud")
        fqi,adv=vector("one_step_fqi_max_aud"),vector("one_step_adv_max_aud")
        correction=q24-m1
        st=state_map[sid]
        expected_sets={
            "mark_best_set":winner_set(m1), "tail24_best_set":winner_set(q24),
            "tail12_best_set":winner_set(q12), "fqi_sensitivity_best_set":winner_set(fqi),
            "adv_sensitivity_best_set":winner_set(adv),
        }
        for column,indices in expected_sets.items():
            value=";".join(EXPERTS[i] for i in indices)
            require(str(getattr(st,column))==value,f"Winner-set mismatch {sid}/{column}")
        mark=shortfall(m1,q24)
        fqi_gap=shortfall(fqi,q24)
        adv_gap=shortfall(adv,q24)
        for col,expected in (("mark_vs_tail24_disjoint",mark["disjoint"]),
                             ("fqi_sensitivity_vs_tail24_disjoint",fqi_gap["disjoint"]),
                             ("adv_sensitivity_vs_tail24_disjoint",adv_gap["disjoint"]),
                             ("tail12_vs_tail24_winner_sets_disjoint",not bool(set(winner_set(q12))&set(winner_set(q24)))),
                             ("materially_costly_mark_miss24",mark["shortfall"]>1.0)):
            require(bool(getattr(st,col))==bool(expected),f"Rank boolean mismatch {sid}/{col}")
        for col,expected in (("mark_best_set_tail_shortfall24_aud",mark["shortfall"]),
                             ("fqi_best_set_tail_shortfall24_aud",fqi_gap["shortfall"]),
                             ("adv_best_set_tail_shortfall24_aud",adv_gap["shortfall"]),
                             ("tail24_gap_to_old_fqi_selected_aud",float(q24.max()-q24[EXPERTS.index(str(source_map[(sid,EXPERTS[0])].reference_expert))])),
                             ("tail24_gap_to_advantage_selected_aud",float(q24.max()-q24[EXPERTS.index(str(source_map[(sid,EXPERTS[0])].advantage_selected_expert))])),
                             ("tail24_gap_to_joint_aud",float(q24.max()-q24[1])),
                             ("tail24_span_aud",float(q24.max()-q24.min())),
                             ("tail12_gap_to_joint_aud",float(q12.max()-q12[1])),
                             ("tail12_span_aud",float(q12.max()-q12.min())),
                             ("expected_tail_correction_span_aud",float(correction.max()-correction.min())),
                             ("expected_tail_correction12_span_aud",float((q12-m1).max()-(q12-m1).min()))):
            close(getattr(st,col),expected,f"Rank metric mismatch {sid}/{col}")
        old_idx=EXPERTS.index(str(source_map[(sid,EXPERTS[0])].reference_expert))
        adv_idx=EXPERTS.index(str(source_map[(sid,EXPERTS[0])].advantage_selected_expert))
        for col,expected in (("tail12_gap_to_old_fqi_selected_aud",float(q12.max()-q12[old_idx])),
                             ("tail12_gap_to_advantage_selected_aud",float(q12.max()-q12[adv_idx]))):
            close(getattr(st,col),expected,f"Prefix rank metric mismatch {sid}/{col}")
        for j,e in enumerate(EXPERTS):
            close(getattr(st,f"M1_expected_{e}_aud"),m1[j],f"State M1 vector mismatch {sid}/{e}")
            close(getattr(st,f"Q24_expected_{e}_aud"),q24[j],f"State Q24 vector mismatch {sid}/{e}")
            close(getattr(st,f"Q12_prefix_expected_{e}_aud"),q12[j],f"State Q12 vector mismatch {sid}/{e}")
            close(getattr(st,f"tail_correction24_{e}_aud"),correction[j],f"State correction vector mismatch {sid}/{e}")
            close(getattr(st,f"tail_correction12_{e}_aud"),q12[j]-m1[j],f"State prefix correction mismatch {sid}/{e}")
        rev=rev_map[sid]
        for col in reversals.columns:
            if col == "sample_id":
                continue
            require(getattr(rev,col)==getattr(st,col),f"Rank reversal projection mismatch {sid}/{col}")


def compare_table(saved, expected, label, atol=5e-7):
    require(saved.columns.tolist()==expected.columns.tolist(),f"{label} schema mismatch")
    require(len(saved)==len(expected),f"{label} row count mismatch")
    for col in expected:
        a,b=saved[col],expected[col]
        if pd.api.types.is_object_dtype(b.dtype):
            require(a.astype(str).tolist()==b.astype(str).tolist(),f"{label} text mismatch {col}")
        elif pd.api.types.is_bool_dtype(b.dtype):
            require(np.array_equal(a.to_numpy(bool),b.to_numpy(bool)),f"{label} bool mismatch {col}")
        else:
            av,bv=a.to_numpy(float),b.to_numpy(float)
            require(np.array_equal(np.isnan(av),np.isnan(bv)),f"{label} missing-value mask mismatch {col}")
            finite=np.isfinite(bv)
            close(av[finite],bv[finite],f"{label} numeric mismatch {col}",atol=atol,rtol=0)


def check_aggregates(states, summary, concentration, strata, paths):
    metrics=("tail24_gap_to_old_fqi_selected_aud","tail24_gap_to_advantage_selected_aud",
        "tail24_gap_to_joint_aud","mark_best_set_tail_shortfall24_aud",
        "fqi_best_set_tail_shortfall24_aud","adv_best_set_tail_shortfall24_aud",
        "expected_tail_correction_span_aud","tail12_gap_to_old_fqi_selected_aud")
    definitions={"all_states":np.ones(len(states),bool)}
    for name in ("low_soc","high_soc","energy_spike","reserve_price_high","selected_reserve"):
        definitions[name]=states[name].to_numpy(bool)
    records=[]
    for name,mask in definitions.items():
        for metric in metrics:
            x=states.loc[mask,metric].to_numpy(float)
            records.append(dict(stratum=name,metric=metric,state_count=len(x),
                mean=float(x.mean()) if len(x) else None,median=float(np.median(x)) if len(x) else None,
                p90=float(np.quantile(x,.9)) if len(x) else None,
                scope="unweighted overlapping July diagnostic sample"))
    expected_strata=pd.DataFrame(records)
    compare_table(strata,expected_strata,"Strata summary")
    path_rows=[]
    for (seed,path),sub in states.groupby(["trajectory_seed","activation_seed"],sort=True):
        row=dict(trajectory_seed=int(seed),activation_seed=int(path),states=len(sub))
        for metric in metrics:
            row[f"mean_{metric}"]=float(sub[metric].mean())
            row[f"median_{metric}"]=float(sub[metric].median())
        path_rows.append(row)
    expected_paths=pd.DataFrame(path_rows)
    compare_table(paths,expected_paths,"Path summary")
    conc_metrics=("tail24_gap_to_old_fqi_selected_aud","tail24_gap_to_joint_aud",
                  "mark_best_set_tail_shortfall24_aud","expected_tail_correction_span_aud")
    conc_rows=[]
    for metric in conc_metrics:
        x=np.maximum(states[metric].to_numpy(float),0.)
        count=max(1,int(np.ceil(.05*len(x))))
        total=float(x.sum())
        top=float(np.sort(x)[::-1][:count].sum())
        conc_rows.append(dict(metric=metric,top_fraction=.05,top_count=count,sample_count=len(x),
            total_local_gap_aud=total,top_local_gap_aud=top,top_share=top/total if total else 0.,
            interpretation="descriptive reused-sample concentration; not weekly recoverable value"))
    compare_table(concentration,pd.DataFrame(conc_rows),"Gap concentration")
    require(summary["status"]=="tail_outputs_written_not_yet_independently_verified",
            "Unexpected aggregate summary status")
    require(summary["states"]==len(states) and summary["first_proposals"]==len(states)*4
            and summary["current_branches"]==len(states)*8, "Summary row counts mismatch")
    for field,col in (("expected24_gap_mean_aud","tail24_gap_to_old_fqi_selected_aud"),
                      ("expected24_gap_median_aud","tail24_gap_to_old_fqi_selected_aud"),
                      ("mark_best_set_shortfall24_mean_aud","mark_best_set_tail_shortfall24_aud"),
                      ("expected_tail_correction_span_mean_aud","expected_tail_correction_span_aud"),
                      ("expected12_gap_mean_aud","tail12_gap_to_old_fqi_selected_aud")):
        expected=float(states[col].median() if "median" in field else states[col].mean())
        close(summary[field],expected,f"Summary scalar mismatch {field}")
    require(summary["material_rank_miss_count"]==int(states.materially_costly_mark_miss24.sum()),
            "Summary material-miss count mismatch")
    close(summary["mark_vs_tail_winner_set_disjoint_fraction"],states.mark_vs_tail24_disjoint.mean(),
          "Summary winner-disjoint fraction mismatch")
    close(summary["tail12_vs_tail24_winner_set_disjoint_fraction"],states.tail12_vs_tail24_winner_sets_disjoint.mean(),
          "Summary horizon winner-disjoint fraction mismatch")


def main():
    run_spec=json.loads((REF/"run_spec.json").read_text())
    config=run_spec["config"]
    spec,complete=check_sources(config)
    frame,points,previous_q,terminal,activation_paths,context,_=load_block(config["validation"])
    paths={f"iid_{seed}":activation_paths[f"iid_{seed}"] for seed in config["activation_seeds"]}
    battery=Battery(**config["battery"])
    sample=read_csv(OUT/"sampling.csv")
    branches=read_csv(OUT/"branch_outcomes.csv")
    candidate=read_csv(OUT/"candidate_comparison.csv")
    states=read_csv(OUT/"state_tail_scores.csv")
    reversals=read_csv(OUT/"rank_reversals.csv")
    steps=read_csv(OUT/"tail_steps.csv")
    solver=read_csv(OUT/"solver.csv")
    summary=json.loads((OUT/"summary.json").read_text())
    concentration=read_csv(OUT/"gap_concentration.csv")
    strata=read_csv(OUT/"strata_summary.csv")
    path_summary=read_csv(OUT/"path_summary.csv")
    source_map,candidate_map=check_eligibility(spec,config,frame,paths,sample,candidate,branches)
    solver_cert,v5_rows=check_solver_bank(config,frame,points,terminal,battery,solver,steps)
    step_by_id,chains=check_tail_steps(config,frame,paths,battery,solver,steps)
    cache_counts=check_cache_events(branches,step_by_id,chains,solver,v5_rows)
    check_branch_scores(config,frame,battery,terminal,sample,source_map,candidate,branches,
                        step_by_id,chains)
    check_rankings(sample,source_map,candidate,states,reversals)
    check_aggregates(states,summary,concentration,strata,path_summary)
    attempt=check_attempt01()
    require(complete["states"]==1503 and complete["candidate_first_actions"]==6012
            and complete["current_branch_outcomes"]==12024,
            "Policy-tail completion count mismatch")
    require(complete["horizon24_intervals"]==24 and complete["horizon12_prefix_intervals"]==12,
            "Completion horizon mismatch")
    require(complete["solver_rows"]==len(solver) and complete["source_v5_solver_bank_rows"]==v5_rows,
            "Completion solver-bank counts mismatch")
    require(complete["new_tail_solvers"]==len(solver)-v5_rows,
            "Completion new-solver count mismatch")
    require(summary["suffix_cache_entries"]==len(steps) and summary["unique_tail_steps"]==len(steps),
            "Suffix-cache/unique step totals mismatch")
    require(summary["suffix_memo_hits"]==cache_counts["total_memo_hits"],
            "Suffix memo hit count does not match branch roots plus recursive children")
    report=dict(status="passed",verifier_sha256=digest(__file__),
        checks=["attempt01_exact_source_snapshot_and_no_scores","frozen_input_hashes_and_scope",
            "V5_sample_eligibility_and_all_first_proposals","complete_solver_certificates_and_V5_bank_prefix",
            "exact_solver_cache_identity_and_first_use_sequence","all_tail_step_cash_physics_and_suffix_recursion",
            "all_12024_current_branches_and_marked_Q24_Q12","candidate_expected_scores_and_M1_corrections",
            "winner_sets_rank_reversals_and_state_gaps","concentration_strata_path_and_summary_tables"],
        counts=dict(states=len(sample),candidate_rows=len(candidate),branch_rows=len(branches),
            suffix_nodes=len(steps),solver_rows=len(solver),v5_solver_prefix_rows=v5_rows,
            new_tail_solver_rows=len(solver)-v5_rows,origin_offsets=int(sample.offset.nunique()),
            origin_occurrences_per_seed_path=int(sample.groupby(["trajectory_seed","activation_seed"]).size().min())),
        solver_certificate=solver_cert,cache_accounting=cache_counts,attempt01=attempt,
        key_results=dict(mark_tail_disjoint_states=int(states.mark_vs_tail24_disjoint.sum()),
            material_mark_rank_miss_states=int(states.materially_costly_mark_miss24.sum()),
            unique_offsets_with_material_miss=int(states.loc[states.materially_costly_mark_miss24,
                ["offset"]].drop_duplicates().shape[0]),
            q24_gap_old_fqi_mean_aud=float(states.tail24_gap_to_old_fqi_selected_aud.mean()),
            q24_gap_advantage_mean_aud=float(states.tail24_gap_to_advantage_selected_aud.mean()),
            q24_gap_joint_mean_aud=float(states.tail24_gap_to_joint_aud.mean()),
            q12_q24_winner_set_disjoint_states=int(states.tail12_vs_tail24_winner_sets_disjoint.sum())),
        source_hashes_verified=len(spec["source_hashes"]),
        limitations=["reused July development week; hourly origins and same paths overlap",
            "only current activation is probability-weighted; future requests follow realized historical paths",
            "tail scores are conditional fixed-policy sensitivities, not true expected Q or a sequential upper bound",
            "no August data, learner training, tuning, or statistical market inference"])
    report["numerical_output_sha256"]={name:digest(OUT/name) for name in (
        "sampling.csv","branch_outcomes.csv","candidate_comparison.csv","state_tail_scores.csv",
        "rank_reversals.csv","tail_steps.csv","solver.csv","summary.json","COMPLETE.json",
        "gap_concentration.csv","strata_summary.csv","path_summary.csv")}
    (OUT/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    (OUT/"audit.log").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    try:
        main()
    except Exception:
        failure=OUT/"audit_failure_01.log"
        if OUT.exists() and not failure.exists():
            failure.write_text(traceback.format_exc())
        raise
