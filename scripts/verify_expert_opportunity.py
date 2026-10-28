"""Independent numerical and provenance audit for the V5 expert diagnostic."""
from pathlib import Path
import hashlib
import json
import traceback
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from expert_selector_core import EXPERTS, observations  # noqa: E402
from run_expert_selector import load_block  # noqa: E402
import verify_expert_selector as old_audit  # noqa: E402
from solar_bidding.model import Battery  # noqa: E402

OUT = ROOT / "reports/expert_opportunity"
REF = ROOT / "reports/expert_selector"
ADV = ROOT / "reports/advantage_selector"
SCALE, PI, START = 100.0, 1 / 96, 6048
TOL = 1e-7


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b, message, atol=5e-7, rtol=1e-9):
    if not np.allclose(np.asarray(a, float), np.asarray(b, float), atol=atol, rtol=rtol, equal_nan=False):
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def independent_cash(b, energy, action, row, activation):
    c, d, f, _, _, r = map(float, action)
    c = 0.0 if abs(c) < 1e-7 else c
    d = 0.0 if abs(d) < 1e-7 else d
    f, r = float(np.clip(f, 0, 1)), 0.0 if abs(r) < 1e-7 else r
    nominal = energy + b.eta_charge*c/12 - d/(12*b.eta_discharge)
    curtailed = max(float(row.solar_mw)*f,
                    float(row.solar_mw)+d-c+r-b.connection_mw, 0.0)
    base = float(row.solar_mw)-curtailed+d-c
    activation_mwh = r*activation/12
    nxt = float(np.clip(nominal-activation_mwh/b.eta_discharge, 0, b.capacity_mwh))
    base_cash = float(row.RRP)*base/12
    activation_cash = float(row.RRP)*activation_mwh
    capacity_cash = float(row.RAISE6SECRRP)*r/12
    wear = b.degradation_aud_mwh*((c+d)/12+activation_mwh)
    return dict(cash=base_cash+activation_cash+capacity_cash-wear, next=nxt,
                curtailed=curtailed, base=base, nominal=nominal)


def check_locked_sources():
    spec = json.loads((OUT/"spec.json").read_text())
    lock = json.loads((OUT/"execution_lock.json").read_text())
    require(sha(OUT/"spec.json") == lock["spec_sha256"], "Spec/execution lock digest mismatch")
    for rel, expected in spec["source_hashes"].items():
        require(sha(ROOT/rel) == expected, f"Frozen diagnostic input hash mismatch: {rel}")
    complete = json.loads((OUT/"COMPLETE.json").read_text())
    require(complete["status"] == "complete" and complete["August_accessed"] is False and complete["learner_fit"] is False,
            "Producer completion/scope record mismatch")
    require(spec["scope"].startswith("Post-outcome diagnostic only"), "Scope label changed")
    require(spec["activation_probability"] == PI and spec["physical_equality_tolerance"] == TOL,
            "Frozen probability or physical equality threshold mismatch")
    for report in (REF/"verification.json", ADV/"verification.json"):
        require(json.loads(report.read_text())["status"] == "passed", f"Prior source audit not passed: {report}")
    c = json.loads((ROOT/"configs/expert_selector.json").read_text())
    require(c["validation"]["name"] == spec["validation_window"] == "reserve_validation_2025_07", "Wrong reused July window")
    require(spec["sampling_rule"]["stop_exclusive"] == 2015 and spec["sampling_rule"]["stride"] == 12,
            "Sampling rule drift")
    require(spec["sampling_rule"]["inverse_probability_weighting"] is False and spec["sampling_rule"]["sample_weight"] == 1,
            "Sample must remain unweighted descriptive data")
    return spec, complete, c


def check_sample(spec, frame, trajectories, sample):
    offsets = list(range(0, 2015, 12))
    p = frame.RRP.iloc[START:START+2015].to_numpy(float)
    q = frame.RAISE6SECRRP.iloc[START:START+2015].to_numpy(float)
    offsets = sorted(set(offsets) | {i for i in range(2015) if abs(p[i]) >= 1000 or q[i] >= 100})
    expected = []
    state_id = 0
    for seed in spec["sampling_rule"]["trajectory_seeds"]:
        for activation_seed in spec["sampling_rule"]["activation_paths"]:
            stem = f"fqi_{seed}_iid_{activation_seed}"
            tr = trajectories[stem]
            for off in offsets:
                t = START+off
                require(str(tr.timestamp.iloc[off]) == str(frame.timestamp.iloc[t]),
                        f"Saved rollout timestamp differs from July market at {stem}:{off}")
                why = ";".join(x for x, yes in (("stride", off % 12 == 0),
                      ("rare_energy_price", abs(float(frame.RRP.iloc[t])) >= 1000),
                      ("rare_reserve_price", float(frame.RAISE6SECRRP.iloc[t]) >= 100)) if yes)
                expected.append(dict(sample_id=f"{stem}_offset_{off:04d}", state_id=state_id,
                    trajectory_id=stem, trajectory_seed=int(seed), activation_seed=int(activation_seed),
                    offset=off, decision_index=t, timestamp=str(frame.timestamp.iloc[t]),
                    rare_energy_price=abs(float(frame.RRP.iloc[t])) >= 1000,
                    rare_reserve_price=float(frame.RAISE6SECRRP.iloc[t]) >= 100, stride_included=off % 12 == 0,
                    selection_reason=why, sample_weight=1.0, weighting="unweighted diagnostic sample"))
                state_id += 1
    exp = pd.DataFrame(expected)
    require(sample.columns.tolist() == exp.columns.tolist() and len(sample) == len(exp), "Sample schema/count mismatch")
    for col in exp:
        if exp[col].dtype == object:
            require(sample[col].astype(str).tolist() == exp[col].astype(str).tolist(), f"Sample identity mismatch: {col}")
        elif exp[col].dtype == bool:
            require(np.array_equal(sample[col].to_numpy(bool), exp[col].to_numpy(bool)), f"Sample flag mismatch: {col}")
        else:
            close(sample[col], exp[col], f"Sample numeric mismatch: {col}", atol=0, rtol=0)
    require(not sample.rare_energy_price.any() and not sample.rare_reserve_price.any(), "Unexpected rare sample flags")
    return offsets


def check_probe(spec, proposals):
    p_spec = json.loads((OUT/"continuation_probe_spec.json").read_text())
    for rel, expected in p_spec["source_hashes"].items():
        require(sha(ROOT/rel) == expected, f"Posthoc probe source hash mismatch: {rel}")
    require("Post-outcome exploratory" in p_spec["role"] and "No policy fitting" in p_spec["scope"],
            "Probe is not labeled post hoc/exploratory")
    grid = np.asarray(p_spec["energy_grid_mwh"], float)
    contexts = proposals.drop_duplicates(["model_seed", "offset"]).sort_values(["model_seed", "offset"])
    features = sorted(x for x in proposals.columns if x.startswith("next_context_"))
    saved_grid = csv(OUT/"continuation_soc_grid.csv")
    saved_ranges = csv(OUT/"continuation_soc_grid_spans.csv")
    expected_rows, range_rows = [], []
    for seed in (42, 43, 44):
        sub = contexts[contexts.model_seed == seed]
        contexts_x = sub[features].to_numpy(float)
        for family, model_path in (("fqi", REF/f"models/fqi_{seed}.joblib"), ("adv", ADV/f"models/adv_fqi_{seed}.joblib")):
            model = joblib.load(model_path)
            # Preserve context-major, SOC-minor ordering, then compare every stored head.
            x = np.concatenate([np.column_stack([grid/20, np.repeat(ctx[None, :], len(grid), axis=0)])
                                for ctx in contexts_x], axis=0)
            scores = np.asarray(model.predict(x), float).reshape(len(sub), len(grid), 4)*100
            for j, (_, ctxrow) in enumerate(sub.iterrows()):
                spans = np.ptp(scores[j], axis=0)
                maxspan = float(np.ptp(scores[j].max(axis=1)))
                range_rows.append(dict(model_seed=seed, offset=int(ctxrow.offset), family=family,
                    max_value_soc_grid_span_aud=maxspan, largest_action_head_soc_grid_span_aud=float(spans.max())))
                for k, e in enumerate(grid):
                    expected_rows.append(dict(model_seed=seed, offset=int(ctxrow.offset), family=family,
                        successor_soc_mwh=float(e), maximum_q_aud=float(scores[j,k].max()),
                        **{f"q_{h}_aud": float(scores[j,k,h]) for h in range(4)}))
    exp_grid, exp_ranges = pd.DataFrame(expected_rows), pd.DataFrame(range_rows)
    require(len(saved_grid) == len(exp_grid) == 9072 and len(saved_ranges) == len(exp_ranges) == 1008,
            "SOC-grid continuation probe counts mismatch")
    for col in exp_grid:
        if exp_grid[col].dtype == object:
            require(saved_grid[col].astype(str).tolist() == exp_grid[col].astype(str).tolist(),
                    f"SOC-grid identity mismatch: {col}")
        else:
            close(saved_grid[col], exp_grid[col], f"SOC-grid model prediction mismatch: {col}", atol=1e-10, rtol=1e-10)
    for col in exp_ranges:
        if exp_ranges[col].dtype == object:
            require(saved_ranges[col].astype(str).tolist() == exp_ranges[col].astype(str).tolist(),
                    f"SOC-grid span identity mismatch: {col}")
        else:
            close(saved_ranges[col], exp_ranges[col], f"SOC-grid span mismatch: {col}", atol=1e-10, rtol=1e-10)
    summary = json.loads((OUT/"continuation_probe_summary.json").read_text())
    for family, part in exp_ranges.groupby("family"):
        rec = summary["grid_families"][family]
        require(rec["contexts"] == len(part), f"Probe context count mismatch {family}")
        require(rec["exactly_flat_maximum_contexts"] == int((part.max_value_soc_grid_span_aud == 0).sum()),
                f"Probe exact-flat max count mismatch {family}")
        require(rec["exactly_flat_all_heads_contexts"] == int((part.largest_action_head_soc_grid_span_aud == 0).sum()),
                f"Probe exact-flat head count mismatch {family}")
        close(rec["maximum_q_span_aud"], part.max_value_soc_grid_span_aud.max(), f"Probe max span mismatch {family}")
        close(rec["median_q_span_aud"], part.max_value_soc_grid_span_aud.median(), f"Probe median span mismatch {family}")
    # Verify local candidate spans from exact saved model predictions, not the producer's summary.
    local = csv(OUT/"continuation_candidate_spans.csv")
    require(len(local) == len(proposals.sample_id.unique()) == 1512, "Candidate-span row count mismatch")
    # The source reports the exact zero local FQI successor-max span; confirm independently from proposal rows.
    local_span = proposals.groupby("sample_id").agg(
        fqi_no=("fqi_next_no_call_max_scaled", lambda x: float(np.ptp(x.to_numpy(float)*100))),
        fqi_call=("fqi_next_full_call_max_scaled", lambda x: float(np.ptp(x.to_numpy(float)*100))),
        fqi_real=("fqi_next_realized_max_scaled", lambda x: float(np.ptp(x.to_numpy(float)*100))))
    require((local_span.to_numpy() == 0).all(), "Independent local successor-max span is not exactly zero")
    return exp_ranges


def check_proposals(config, frame, points, context, terminal, battery, proposals, planning):
    models = {seed: (joblib.load(REF/f"models/fqi_{seed}.joblib"),
                     joblib.load(ADV/f"models/adv_fqi_{seed}.joblib")) for seed in config["learner_seeds"]}
    for row in proposals.itertuples(index=False):
        t, off = int(row.decision_index), int(row.offset)
        energy = float(row.energy_mwh)
        require(str(row.timestamp) == str(frame.timestamp.iloc[t]), f"Proposal timestamp mismatch: {row.sample_id}")
        close([row.actual_p, row.actual_q, row.actual_solar],
              [frame.RRP.iloc[t], frame.RAISE6SECRRP.iloc[t], frame.solar_mw.iloc[t]],
              f"Proposal market inputs mismatch {row.sample_id}", atol=0, rtol=0)
        solver = planning.iloc[int(row.solver_id)]
        require(int(solver.decision_index) == t and solver.energy_hex == energy.hex(),
                f"Proposal does not point to exact SOC/origin solver key {row.sample_id}")
        expected_limit = 0.0 if row.expert in ("energy_only", "fixed_mark") else 4.0
        expected_variant = "persistence" if row.expert == "q_persistence" else "original"
        require(float(solver.reserve_limit) == expected_limit and solver.variant == expected_variant,
                f"Proposal solver variant/limit mismatch {row.sample_id}")
        action = np.asarray([solver[f"control_{i}"] for i in range(6)], float)
        if row.expert == "fixed_mark":
            action[5] = float(row.chosen_reserve_mw)
        close([row.charge_mw, row.discharge_mw, row.curtail_fraction, row.operating_mode, row.reserve_mw],
              [action[0], action[1], action[2], action[4], action[5]], f"Proposal action mismatch {row.sample_id}")
        ctx = np.asarray([getattr(row, f"next_context_{i:02d}") for i in range(32)], float)
        cur_ctx = np.asarray(context[off], float)
        fqi, adv = models[int(row.model_seed)]
        qcur = np.asarray(fqi.predict(observations(cur_ctx, energy))[0], float)
        acur = np.asarray(adv.predict(observations(cur_ctx, energy))[0], float)
        for j, e in enumerate(EXPERTS):
            close(getattr(row, f"fqi_current_score_{e}_scaled"), qcur[j], f"Current FQI prediction mismatch {row.sample_id}/{e}", atol=2e-7)
            close(getattr(row, f"adv_current_score_{e}_scaled"), acur[j], f"Current advantage prediction mismatch {row.sample_id}/{e}", atol=2e-7)
        market = frame.iloc[t]
        branch = {}
        for name, activation in (("none", 0.0), ("call", 1.0), ("realized", float(row.actual_activation_fraction))):
            vals = independent_cash(battery, energy, action, market, activation)
            branch[name] = vals
        close(row.realized_reward_aud, branch["realized"]["cash"], f"Realized cash mismatch {row.sample_id}")
        close(row.branch_none_cash_aud, branch["none"]["cash"], f"No-call cash mismatch {row.sample_id}")
        close(row.branch_call_cash_aud, branch["call"]["cash"], f"Call cash mismatch {row.sample_id}")
        close([row.branch_none_next_soc_mwh, row.branch_call_next_soc_mwh],
              [branch["none"]["next"], branch["call"]["next"]], f"Branch SOC mismatch {row.sample_id}")
        close([row.branch_none_curtailed_mw, row.branch_call_curtailed_mw],
              [branch["none"]["curtailed"], branch["call"]["curtailed"]], f"Branch curtailment mismatch {row.sample_id}")
        close([row.branch_none_base_export_mw, row.branch_call_base_export_mw],
              [branch["none"]["base"], branch["call"]["base"]], f"Branch export mismatch {row.sample_id}")
        terminal_mark = float(terminal)
        for name, tag in (("none", "branch_none"), ("call", "branch_call"), ("realized", "realized")):
            mark = branch[name]["cash"]+terminal_mark*(branch[name]["next"]-energy)
            if name == "realized":
                close(row.realized_marked_value_aud, mark, f"Realized marked cash mismatch {row.sample_id}")
            else:
                close(getattr(row, f"{tag}_marked_value_aud"), mark, f"Branch marked value mismatch {row.sample_id}")
        no, call = branch["none"], branch["call"]
        passive = float(market.RRP)*min(float(market.solar_mw), battery.connection_mw)/12
        shaped_no = (no["cash"]-passive+terminal_mark*(no["next"]-energy))/SCALE
        shaped_call = (call["cash"]-passive+terminal_mark*(call["next"]-energy))/SCALE
        expected = (1-PI)*(no["cash"]+terminal_mark*(no["next"]-energy))+PI*(call["cash"]+terminal_mark*(call["next"]-energy))
        close(row.expected_pi_marked_value_aud, expected, f"Expected-pi marked score mismatch {row.sample_id}")
        close(row.expected_pi_shaped_value_aud, ((1-PI)*shaped_no+PI*shaped_call)*SCALE,
              f"Expected-pi shaped score mismatch {row.sample_id}")
        qno = np.asarray(fqi.predict(observations(ctx, no["next"]))[0], float)
        qcall = np.asarray(fqi.predict(observations(ctx, call["next"]))[0], float)
        ano = np.asarray(adv.predict(observations(ctx, no["next"]))[0], float)
        acall = np.asarray(adv.predict(observations(ctx, call["next"]))[0], float)
        qreal = np.asarray(fqi.predict(observations(ctx, branch["realized"]["next"]))[0], float)
        areal = np.asarray(adv.predict(observations(ctx, branch["realized"]["next"]))[0], float)
        for j, e in enumerate(EXPERTS):
            close(getattr(row, f"fqi_next_no_call_{e}_scaled"), qno[j], f"FQI no-call successor score mismatch {row.sample_id}/{e}", atol=2e-9)
            close(getattr(row, f"fqi_next_full_call_{e}_scaled"), qcall[j], f"FQI call successor score mismatch {row.sample_id}/{e}", atol=2e-9)
            close(getattr(row, f"adv_next_no_call_{e}_scaled"), ano[j], f"Adv no-call successor score mismatch {row.sample_id}/{e}", atol=2e-9)
            close(getattr(row, f"adv_next_full_call_{e}_scaled"), acall[j], f"Adv call successor score mismatch {row.sample_id}/{e}", atol=2e-9)
        close([row.fqi_next_no_call_max_scaled, row.fqi_next_full_call_max_scaled,
               row.fqi_next_realized_max_scaled, row.adv_next_no_call_max_scaled,
               row.adv_next_full_call_max_scaled, row.adv_next_realized_max_scaled],
              [qno.max(), qcall.max(), qreal.max(), ano.max(), acall.max(), areal.max()],
              f"Successor max score mismatch {row.sample_id}", atol=2e-9)
        fqi_cont = ((1-PI)*(shaped_no+qno.max())+PI*(shaped_call+qcall.max()))*SCALE
        adv_cont = ((1-PI)*(shaped_no+ano.max())+PI*(shaped_call+acall.max()))*SCALE
        close([row.fqi_expected_continued_score_aud, row.adv_expected_continued_score_aud],
              [fqi_cont, adv_cont], f"Continuation equation mismatch {row.sample_id}")
        shaped_real = (branch["realized"]["cash"]-passive+terminal_mark*(branch["realized"]["next"]-energy))/SCALE
        close([row.fqi_realized_continuation_score_aud, row.adv_realized_continuation_score_aud],
              [(shaped_real+qreal.max())*SCALE, (shaped_real+areal.max())*SCALE],
              f"Realized branch continuation mismatch {row.sample_id}")




def main():
    spec, complete, config = check_locked_sources()
    frame, points, previous_q, terminal, paths_frame, context, _ = load_block(config["validation"])
    battery = Battery(**config["battery"])
    require(len(paths_frame) == len(frame)-START, "July activation path length mismatch")
    planning = csv(OUT/"planning_solver.csv")
    solver_cert = old_audit.verify_solver_bank(planning, frame, points, terminal, battery,
                                               "expert opportunity planner bank")
    frozen = csv(REF/"validation/planning_solver.csv")
    require(len(planning) == complete["planner_rows"] and len(frozen) == complete["saved_planner_bank_rows"],
            "Solver bank size differs from completion record")
    for col in frozen.columns:
        if pd.api.types.is_numeric_dtype(frozen[col]):
            close(planning.iloc[:len(frozen)][col], frozen[col], f"Frozen solver bank prefix changed: {col}", atol=1e-12, rtol=0)
        else:
            require(planning.iloc[:len(frozen)][col].astype(str).tolist() == frozen[col].astype(str).tolist(),
                    f"Frozen solver prefix changed: {col}")
    require((planning.source.iloc[:len(frozen)] == "frozen_validation_bank").all(), "Old solver rows not marked reused")
    require((planning.source.iloc[len(frozen):] == "new_solver").all(), "New solve rows mislabeled")
    sample = csv(OUT/"sampling.csv")
    trajectories = {f"fqi_{seed}_iid_{a}": csv(REF/f"validation/fqi_{seed}_iid_{a}_trajectory.csv")
                    for seed in config["learner_seeds"] for a in config["activation_seeds"]}
    offsets = check_sample(spec, frame, trajectories, sample)
    proposals = csv(OUT/"proposals.csv")
    gaps = csv(OUT/"state_gaps.csv")
    require(len(proposals) == len(sample)*4 and len(gaps) == len(sample), "Proposal/gap row totals mismatch")
    require(proposals.groupby("sample_id").expert.apply(list).map(lambda x: x == list(EXPERTS)).all(), "Proposal expert order mismatch")
    require(len(sample) == 1512 and len(offsets) == 168, "Expected deterministic sampled states/offsets mismatch")
    check_proposals(config, frame, points, context, terminal, battery, proposals, planning)
    grid_ranges = check_probe(spec, proposals)
    report = dict(status="passed", checks=["locked_source_hashes", "upstream_audits", "sampling_and_no_rare_hits",
        "solver_certificates_and_frozen_prefix", "proposal_physics_cash_and_model_scores",
        "saved_model_SOC_grid_probe_replay", "local_continuation_flatness"],
        states=len(sample), proposals=len(proposals), sampled_offsets_per_path=len(offsets),
        rare_energy_rows=int(sample.rare_energy_price.sum()), rare_reserve_rows=int(sample.rare_reserve_price.sum()),
        solver_rows=len(planning), frozen_solver_rows=len(frozen), new_solver_rows=len(planning)-len(frozen),
        solver_certificate=solver_cert, probe_grid_predictions=9072, probe_seed_contexts=504,
        probe_soc_grid=list(json.loads((OUT/"continuation_probe_spec.json").read_text())["energy_grid_mwh"]),
        fqi_grid_flat_max_contexts=int((grid_ranges[grid_ranges.family=="fqi"].max_value_soc_grid_span_aud==0).sum()),
        adv_grid_flat_max_contexts=int((grid_ranges[grid_ranges.family=="adv"].max_value_soc_grid_span_aud==0).sum()),
        limitations=["July is reused development validation", "sample is descriptive and unweighted; no rare intervals occurred",
            "continuation is same-seed frozen-model approximation, not ground-truth Q", "greedy hindsight replay is not a sequential upper bound",
            "SOC-grid probe is post hoc and exploratory, with no policy fitting"])
    accounting_path = OUT/"accounting_verification.json"
    if accounting_path.exists():
        accounting = json.loads(accounting_path.read_text())
        require(accounting.get("status") == "passed", "Independent accounting audit has not passed")
        report["accounting_audit_status"] = accounting["status"]
        report["accounting_audit_checks"] = accounting["checks"]
    else:
        raise AssertionError("Independent pairwise/gap/replay accounting audit is missing")
    (OUT/"verification.json").write_text(json.dumps(report, indent=2)+"\n")
    (OUT/"audit.log").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Preserve the literal active traceback for reproducibility.
        failure = OUT/"audit_failure_01.log"
        if not failure.exists():
            failure.write_text(traceback.format_exc())
        raise
