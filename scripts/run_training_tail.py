"""Fixed-policy continuation on saved training-grid states; no model fitting."""

from pathlib import Path
import hashlib
import json
import time
import joblib
import numpy as np
import pandas as pd
from run_expert_selector import load_block
from run_policy_tail import TailSimulator, seed_planner_cache
from policy_tail_core import EXPERTS, marked_total, winner_set, winner_set_shortfall
from reserve_validation_core import Planner
from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reports/expert_selector"
OUT = ROOT / "reports/training_tail"
START = 6048


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("Refusing to overwrite existing study")
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((REF / "run_spec.json").read_text())["config"]
    sources = [
        Path(__file__),
        ROOT / "docs/training_tail_protocol.md",
        ROOT / "scripts/run_policy_tail.py",
        ROOT / "scripts/policy_tail_core.py",
        ROOT / "scripts/run_expert_selector.py",
        ROOT / "scripts/expert_selector_core.py",
        ROOT / "scripts/reserve_validation_core.py",
        ROOT / "scripts/run_confirmatory.py",
        ROOT / "configs/expert_selector.json",
        REF / "run_spec.json",
        REF / "COMPLETE.json",
        REF / "verification.json",
    ]
    sources.extend(sorted((ROOT / "src/solar_bidding").glob("*.py")))
    for seed in config["learner_seeds"]:
        sources.extend(
            [
                REF / "models" / f"fqi_{seed}.joblib",
                ROOT / "reports/advantage_selector/models" / f"adv_fqi_{seed}.joblib",
            ]
        )
    for block in config["train_windows"]:
        d = REF / "training" / block["name"]
        sources.extend(
            d / x
            for x in (
                "dataset.npz",
                "sampling.csv",
                "planning_solver.csv",
                "teacher_queries.csv",
                "COMPLETE.json",
            )
        )
        sources.extend(
            ROOT / block[k] for k in ("market", "forecast", "activation_path")
        )
    spec = dict(
        date="2026-10-28",
        scope="Existing synthetic training grid; no fitting, promotion or August",
        sources={str(p.relative_to(ROOT)): sha(p) for p in sorted(set(sources))},
        horizon=24,
        prefix=12,
        request_path=1701,
        current_branch_probability=config["activation_probability"],
        max_offset=1992,
        experts=list(EXPERTS),
        tie_tolerance_aud=1e-6,
        material_shortfall_aud=1.0,
        terminal="existing training-window median mark",
        weighting="inverse original origin inclusion probability",
        source_sampling="all included training origins and nine saved SOC values; not visited states",
        continuation="joint_nominal with original issued forecasts",
        future_requests="conditioned on saved IID 1701 path, not integrated",
    )
    write(OUT / "spec.json", spec)
    write(
        OUT / "execution_lock.json",
        dict(
            spec_sha256=sha(OUT / "spec.json"),
            frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ),
    )
    for block in config["train_windows"]:
        name = block["name"]
        folder = OUT / name
        folder.mkdir()
        frame, points, previous_q, terminal, paths, _, _ = load_block(block)
        planner = Planner(
            Battery(**config["battery"]), points, previous_q, START, terminal
        )
        source = REF / "training" / name
        bank = seed_planner_cache(planner, source / "planning_solver.csv")
        tail = TailSimulator(
            frame, paths, planner, planner.b, START, len(frame) - 1, folder
        )
        with np.load(source / "dataset.npz") as z:
            origin = z["origin"].copy()
            energy = z["energy"].copy()
            controls = z["controls"].copy()
            weights = z["weight"].copy()
            features = z["X"].copy()
        predictions = {}
        for seed in config["learner_seeds"]:
            for kind, path in [
                ("fqi", REF / "models" / f"fqi_{seed}.joblib"),
                (
                    "adv",
                    ROOT
                    / "reports/advantage_selector/models"
                    / f"adv_fqi_{seed}.joblib",
                ),
            ]:
                predictions[(kind, seed)] = (
                    joblib.load(path).predict(features).argmax(axis=1)
                )
        sampling = pd.read_csv(source / "sampling.csv").set_index("decision_index")
        states = []
        candidates = []
        branches = []
        for idx in np.flatnonzero(origin <= START + 1992):
            t = int(origin[idx])
            off = t - START
            e = float(energy[idx])
            row = frame.iloc[t]
            pi = float(config["activation_probability"])
            vectors = [[], [], []]
            for j, expert in enumerate(EXPERTS):
                action = controls[idx, j]
                vals = []
                for alpha in (0.0, 1.0):
                    first = execute_joint(
                        planner.b,
                        e,
                        action,
                        float(row.RRP),
                        float(row.RAISE6SECRRP),
                        float(row.solar_mw),
                        alpha,
                    )
                    suffix, hit = tail.suffix(
                        t + 1, float(first["energy_mwh"]), 1701, t + 23
                    )
                    m = marked_total(
                        first["reward_aud"], e, first["energy_mwh"], terminal
                    )
                    q24 = marked_total(
                        first["reward_aud"] + suffix.cash_to_end,
                        e,
                        suffix.endpoint_soc,
                        terminal,
                    )
                    q12 = marked_total(
                        first["reward_aud"] + suffix.prefix_cash[11],
                        e,
                        suffix.prefix_soc[11],
                        terminal,
                    )
                    vals.append((m, q24, q12))
                    branches.append(
                        dict(
                            state_id=int(idx),
                            expert=expert,
                            activation=alpha,
                            first_cash_aud=first["reward_aud"],
                            first_next_soc_mwh=first["energy_mwh"],
                            tail_id=suffix.tail_id,
                            tail_cache_hit=hit,
                            M1=m,
                            Q24=q24,
                            Q12=q12,
                        )
                    )
                expected = (1 - pi) * np.asarray(vals[0]) + pi * np.asarray(vals[1])
                for k in range(3):
                    vectors[k].append(float(expected[k]))
                candidates.append(
                    dict(
                        state_id=int(idx),
                        expert=expert,
                        M1=expected[0],
                        Q24=expected[1],
                        Q12=expected[2],
                    )
                )
            m, q24, q12 = map(np.asarray, vectors)
            rank = winner_set_shortfall(m, q24)
            selected = {
                f"{kind}_{seed}_gap_aud": float(
                    max(q24) - q24[int(predictions[(kind, seed)][idx])]
                )
                for kind in ("fqi", "adv")
                for seed in config["learner_seeds"]
            }
            physical = controls[idx][:, [0, 1, 2, 5]]
            distinct = any(
                not np.allclose(physical[0], a, atol=1e-7, rtol=0) for a in physical[1:]
            )
            states.append(
                dict(
                    **selected,
                    distinct_controls=distinct,
                    state_id=int(idx),
                    decision_index=t,
                    offset=off,
                    timestamp=str(row.timestamp),
                    energy_mwh=e,
                    weight=float(weights[idx]),
                    rare=bool(sampling.loc[t, "rare"]),
                    energy_spike=abs(float(row.RRP)) >= 1000,
                    reserve_price_high=float(row.RAISE6SECRRP) >= 100,
                    disjoint=rank["winner_sets_disjoint"],
                    shortfall_aud=rank[
                        "continuation_best_minus_reference_winner_set_aud"
                    ],
                    material=rank["materially_costly"],
                    prefix_disjoint=not bool(
                        set(winner_set(q12)) & set(winner_set(q24))
                    ),
                    joint_gap_aud=float(max(q24) - q24[1]),
                    correction_span_aud=float(np.ptp(q24 - m)),
                    mark_winners=";".join(EXPERTS[i] for i in winner_set(m)),
                    tail_winners=";".join(EXPERTS[i] for i in winner_set(q24)),
                )
            )
            if len(states) % 100 == 0:
                print(name, len(states), len(planner.rows) - len(bank), flush=True)
        for filename, rows in [
            ("state_scores.csv", states),
            ("candidates.csv", candidates),
            ("branches.csv", branches),
            ("tail_steps.csv", tail.steps),
            ("solver.csv", planner.rows),
        ]:
            pd.DataFrame(rows).to_csv(folder / filename, index=False)
        write(
            folder / "COMPLETE.json",
            dict(
                states=len(states),
                branches=len(branches),
                tail_steps=len(tail.steps),
                suffix_hits=tail.memo_hits,
                original_solver_rows=len(bank),
                solver_rows=len(planner.rows),
            ),
        )
    write(
        OUT / "COMPLETE.json",
        dict(
            status="complete",
            source_spec_sha256=sha(OUT / "spec.json"),
            weeks=[b["name"] for b in config["train_windows"]],
            August_accessed=False,
            learner_fit=False,
        ),
    )


if __name__ == "__main__":
    main()
