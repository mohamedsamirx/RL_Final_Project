"""V23: counterfactual reserve-opportunity study.

For a collection of states, evaluate every scalar reserve candidate under the
same actual future trajectory and the same continuation policy (the learned
six-band scenario LP).  The reserve is held fixed for a 12-hour rollout; the
bid is replanned every interval.

Outputs:
- state-level counterfactual values;
- leave-one-window-out best fixed reserve;
- per-state hindsight-best reserve;
- a causal RandomForest selector trained on the other windows.

The future path is used only for evaluation.  The policy and the causal
selector see only causal features up to the decision time.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor

from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.dab_net import extract_causal_features, get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import solve_hypograph_continuation_scenario_lp_bid

from v18_evaluation_core import REGIMES, load_frame, terminal_mark
from v19_evaluation import evaluate_with_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / os.environ.get("V23_OUT", "reports/v23_reserve_opportunity")
WINDOWS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "jul_2025", "fresh_nov_2026"]
RESERVES = [0.0, 2.0, 4.0, 6.0, 8.0]
HORIZON = int(os.environ.get("V23_HORIZON", "144"))
STATES_PER_WINDOW = int(os.environ.get("V23_STATES", "30"))
SEED = 42
CHECKPOINT = ROOT / "reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt"
GRID6 = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)


def _battery() -> Battery:
    return Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )


def _load_critic():
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4)
    critic.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False))
    critic.eval()
    return critic


def _sample_states() -> pd.DataFrame:
    """Sample realistic states from a frozen R=6 trajectory in each window."""
    rng = np.random.default_rng(SEED)
    device = torch.device("cpu")
    critic = _load_critic()
    battery = _battery()
    rows = []
    for window in WINDOWS:
        frame = load_frame(window)
        entry = REGIMES[window]
        start, steps = entry["start"], entry["steps"]
        mark = terminal_mark(frame, window)
        _, trajectory = evaluate_with_trajectory(
            critic,
            frame,
            start,
            steps,
            battery,
            device,
            terminal=mark,
            reserve_mwh=6.0,
            p_d_grid=GRID6,
        )
        last_t = start + steps - HORIZON - 2
        valid = np.arange(start + 1, last_t + 1)
        prices = frame.RRP.iloc[start : start + steps].to_numpy(float)
        spikes = np.flatnonzero(prices >= 5000.0)
        chosen = []
        if window in ("oct_stress_2026", "jun_stress_2025") and len(spikes):
            for _ in range(12):
                spike = int(spikes[rng.integers(0, len(spikes))])
                t = start + spike - int(rng.integers(1, 25))
                t = int(np.clip(t, start + 1, last_t))
                chosen.append(t)
        remaining = STATES_PER_WINDOW - len(chosen)
        pool = np.setdiff1d(valid, np.array(chosen, dtype=int), assume_unique=False)
        chosen.extend(int(v) for v in rng.choice(pool, size=remaining, replace=False))
        for t in sorted(set(chosen)):
            energy = float(trajectory.iloc[t - start]["energy_before_mwh"])
            rows.append(dict(window=window, t=int(t), E0=energy))
    return pd.DataFrame(rows)


def _rollout(frame, t, E0, reserve, critic, battery, terminal):
    energy = float(E0)
    total = 0.0
    for step in range(HORIZON):
        tt = t + step
        price = float(frame.RRP.iloc[tt])
        cap = get_market_cap_for_timestamp(pd.to_datetime(frame.timestamp.iloc[tt]))
        bid = solve_hypograph_continuation_scenario_lp_bid(
            frame,
            tt,
            energy,
            battery,
            cap,
            critic=critic,
            device=torch.device("cpu"),
            beta_cvar=0.05,
            reserve_mwh=reserve,
            reserve_price_threshold=5000.0,
            p_d_grid=np.asarray(GRID6, dtype=float),
        )
        charge, discharge = clear_bdu_bid(bid, spot_price=price)
        control = np.array([charge, discharge, 0.0, energy, 0.0, 0.0])
        row = execute_joint(
            battery,
            energy,
            control,
            price,
            float(frame.RAISE6SECRRP.iloc[tt]),
            float(frame.solar_mw.iloc[tt]),
            0.0,
            recourse_curtailment=True,
        )
        total += float(row["reward_aud"])
        energy = float(row["energy_mwh"])
    return total + float(terminal) * (energy - float(E0))


def _window_job(job: dict) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    frame = load_frame(job["window"])
    mark = terminal_mark(frame, job["window"])
    critic = _load_critic()
    battery = _battery()
    rows = []
    for state in job["states"]:
        t = int(state["t"])
        E0 = float(state["E0"])
        feature = extract_causal_features(frame, t)[1:].astype(float).tolist()
        feature.append(E0 / battery.capacity_mwh)
        values = {}
        for reserve in RESERVES:
            values[reserve] = _rollout(
                frame, t, E0, reserve, critic, battery, mark
            )
        best_reserve = max(RESERVES, key=lambda r: values[r])
        rows.append(
            dict(
                window=job["window"],
                t=t,
                E0=E0,
                feature_json=json.dumps(feature),
                **{f"value_R{int(r)}": values[r] for r in RESERVES},
                best_reserve=best_reserve,
                hindsight_value=values[best_reserve],
            )
        )
    return rows


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    states = _sample_states()
    states.to_csv(OUT / "v23_states.csv", index=False)
    jobs = []
    for window, group in states.groupby("window"):
        records = group.to_dict("records")
        for start in range(0, len(records), 10):
            jobs.append(dict(window=window, states=records[start : start + 10]))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(_window_job, jobs), 1):
            rows.extend(result)
            print(f"evaluated chunk {index}/{len(jobs)}", flush=True)
    values = pd.DataFrame(rows)
    values["features"] = values.feature_json.map(json.loads)
    values.to_csv(OUT / "v23_counterfactual_values.csv", index=False)

    fold_rows = []
    for test_window in WINDOWS:
        train = values[values.window != test_window]
        test = values[values.window == test_window]
        if len(train) == 0 or len(test) == 0:
            continue
        X_train = np.asarray(train.features.tolist(), dtype=float)
        X_test = np.asarray(test.features.tolist(), dtype=float)
        y_train = {
            reserve: train[f"value_R{int(reserve)}"].to_numpy(float)
            for reserve in RESERVES
        }
        y_test = np.column_stack(
            [test[f"value_R{int(reserve)}"].to_numpy(float) for reserve in RESERVES]
        )
        fixed_train_means = {
            reserve: float(np.mean(y_train[reserve])) for reserve in RESERVES
        }
        fixed_reserve = max(RESERVES, key=lambda reserve: fixed_train_means[reserve])
        fixed_value = float(np.mean(y_test[:, RESERVES.index(fixed_reserve)]))
        hindsight_value = float(np.mean(y_test.max(axis=1)))
        opportunity = hindsight_value - fixed_value

        predicted = []
        for reserve in RESERVES:
            model = RandomForestRegressor(
                n_estimators=200,
                max_depth=4,
                min_samples_leaf=3,
                random_state=SEED,
                n_jobs=1,
            )
            model.fit(X_train, y_train[reserve])
            predicted.append(model.predict(X_test))
        predicted = np.column_stack(predicted)
        choice = predicted.argmax(axis=1)
        causal_value = float(np.mean(y_test[np.arange(len(test)), choice]))
        capture = (
            (causal_value - fixed_value) / opportunity
            if abs(opportunity) > 1e-9
            else float("nan")
        )
        fold_rows.append(
            dict(
                test_window=test_window,
                train_states=len(train),
                test_states=len(test),
                fixed_reserve=fixed_reserve,
                fixed_value=fixed_value,
                hindsight_value=hindsight_value,
                opportunity=opportunity,
                causal_value=causal_value,
                causal_capture=capture,
                causal_choice_counts={
                    str(RESERVES[i]): int((choice == i).sum())
                    for i in range(len(RESERVES))
                },
            )
        )
    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(OUT / "v23_fold_summary.csv", index=False)
    summary = dict(
        horizon_steps=HORIZON,
        horizon_hours=HORIZON * 5 / 60,
        reserves=RESERVES,
        states=int(len(values)),
        windows=WINDOWS,
        folds=fold_rows,
        mean_opportunity=float(fold_frame.opportunity.mean()),
        mean_causal_capture=float(fold_frame.causal_capture.mean()),
        best_reserve_frequency={
            str(reserve): int((values.best_reserve == reserve).sum())
            for reserve in RESERVES
        },
    )
    (OUT / "v23_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
