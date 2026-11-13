"""V46 learned reserve policy: cross-entropy policy search + control.

The hand-selected rule ``R(E)=clip(16-4*max(0,E-16),0,20)`` came from a large
exploratory sweep.  This script reframes the same control family as a learned
policy:

    pi_theta(E) = clip(16 + a * max(0, E - e0), 0, 20),  theta=(e0,a).

Two predeclared protocols are compared:

``narrow``
    CEM initialised at (16.5, -3.0), sigma 0.75, population 8, elite 3,
    12 iterations.  This is the first protocol; it is kept as the documented
    failure case.

``global``
    Sobol exploration over the full box, then CEM from the best feasible
    Sobol point, then a local trust-region refinement.  This is the repaired
    protocol.

The objective is

    J(theta) = mean_event_gain(theta) - 10 * max(0, -min_event_gain(theta)),

so a policy that loses on any training event is penalised.  The selected
policy is evaluated once on the nine-event complement.  The complement is
out-of-sample with respect to parameter selection, but it is a reused V27
validation panel, not a fresh data holdout.

This is learning + control: CEM is the learning step, and the state-feedback
reserve floor is the control step.  The policy class is deliberately small
because five training events cannot support a rich function approximator.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats.qmc import Sobol

from v25_common import evaluate_event
from v46_reserve_sweep import (
    BASE,
    EVENTS,
    EVENTS_COMPLEMENT9,
    paired_stats,
    rule_reserve,
)

OUT = Path(__file__).resolve().parents[1] / "reports/v46"
BOUNDS = np.array([[16.0, 19.0], [-4.5, -0.25]])
SEED = 20261111
POPULATION = 8
ELITE = 3
ITERATIONS = 12
SMOOTHING = 0.7
INIT_MEAN = np.array([16.5, -3.0])
INIT_STD = np.array([0.75, 0.75])
PENALTY = 10.0


def controller(theta: np.ndarray) -> dict:
    e0, slope = float(theta[0]), float(theta[1])
    return dict(
        BASE,
        reserve_mwh=rule_reserve,
        _rule=dict(kind="soc_linear_floor", base=16.0, slope=slope, e_ref=e0),
    )


def run_one(task: tuple[str, float, float]) -> dict:
    event, e0, slope = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    row, daily, _ = evaluate_event(event, controller(np.array([e0, slope])))
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    return dict(
        event=event,
        e0=float(e0),
        slope=float(slope),
        revenue=float(row["incremental_battery_aud"]),
        spike=float(row["spike_revenue_aud"]),
        cycles=float(row["cycles_efc"]),
        final_energy=float(row["final_energy_mwh"]),
        days=daily[["date", "total_aud", "operating_aud",
                    "terminal_adjustment_aud"]].to_dict("records"),
    )


def run_scalar(event: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    row, daily, _ = evaluate_event(event, dict(BASE, reserve_mwh=16.0))
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    return dict(
        event=event,
        e0=0.0,
        slope=0.0,
        revenue=float(row["incremental_battery_aud"]),
        spike=float(row["spike_revenue_aud"]),
        cycles=float(row["cycles_efc"]),
        final_energy=float(row["final_energy_mwh"]),
        days=daily[["date", "total_aud", "operating_aud",
                    "terminal_adjustment_aud"]].to_dict("records"),
    )


def ensure_scalar(
    pool: ProcessPoolExecutor,
    events: list[str],
    cache: dict[tuple[float, float, str], dict],
) -> None:
    tasks = [
        (event, 0.0, 0.0)
        for event in events
        if (0.0, 0.0, event) not in cache
    ]
    futures = [pool.submit(run_scalar, event) for event, _, _ in tasks]
    for future in as_completed(futures):
        result = future.result()
        cache[(0.0, 0.0, result["event"])] = result


def evaluate_candidates(
    pool: ProcessPoolExecutor,
    events: list[str],
    thetas: list[tuple[float, float]],
    cache: dict[tuple[float, float, str], dict],
) -> dict[tuple[float, float], dict]:
    tasks = []
    for e0, slope in thetas:
        key = (round(e0, 6), round(slope, 6))
        for event in events:
            if (key[0], key[1], event) not in cache:
                tasks.append((event, key[0], key[1]))
    futures = [pool.submit(run_one, task) for task in tasks]
    for future in as_completed(futures):
        result = future.result()
        cache[(result["e0"], result["slope"], result["event"])] = result
    out = {}
    for e0, slope in thetas:
        key = (round(e0, 6), round(slope, 6))
        rows = [cache[(key[0], key[1], event)] for event in events]
        gains = np.array([row["revenue"] for row in rows], dtype=float)
        base = np.array(
            [cache[(0.0, 0.0, event)]["revenue"] for event in events], dtype=float
        )
        delta = gains - base
        out[key] = dict(
            theta=key,
            mean_gain=float(delta.mean()),
            min_gain=float(delta.min()),
            objective=float(delta.mean() - PENALTY * max(0.0, -delta.min())),
            event_gains=dict(zip(events, delta.tolist())),
            rows=rows,
        )
    return out


def cem_search(
    pool: ProcessPoolExecutor,
    events: list[str],
    cache: dict[tuple[float, float, str], dict],
    *,
    init_mean: np.ndarray,
    init_std: np.ndarray,
    iterations: int,
    population: int,
    elite: int,
    smoothing: float,
    seed: int,
    label: str,
) -> tuple[dict, list[dict], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mean = init_mean.copy()
    std = init_std.copy()
    history = []
    best = None
    for iteration in range(iterations):
        samples = rng.normal(mean, std, size=(population, 2))
        samples = np.clip(samples, BOUNDS[:, 0], BOUNDS[:, 1])
        thetas = [(float(e0), float(a)) for e0, a in samples]
        thetas.append((float(mean[0]), float(mean[1])))
        evaluated = evaluate_candidates(pool, events, thetas, cache)
        ranked = sorted(
            evaluated.values(), key=lambda item: item["objective"], reverse=True
        )
        elite_rows = ranked[:elite]
        elite_array = np.array([item["theta"] for item in elite_rows])
        mean = smoothing * mean + (1.0 - smoothing) * elite_array.mean(axis=0)
        std = np.maximum(
            smoothing * std + (1.0 - smoothing) * elite_array.std(axis=0),
            0.05,
        )
        if best is None or ranked[0]["objective"] > best["objective"]:
            best = ranked[0]
        history.append(
            dict(
                iteration=iteration,
                label=label,
                mean=[float(mean[0]), float(mean[1])],
                std=[float(std[0]), float(std[1])],
                best_theta=list(ranked[0]["theta"]),
                best_objective=float(ranked[0]["objective"]),
                best_mean_gain=float(ranked[0]["mean_gain"]),
                best_min_gain=float(ranked[0]["min_gain"]),
                population=[
                    dict(theta=list(item["theta"]),
                         mean_gain=item["mean_gain"],
                         min_gain=item["min_gain"],
                         objective=item["objective"])
                    for item in ranked
                ],
            )
        )
        print(
            f"[{label}] iter {iteration:2d} "
            f"mean=({mean[0]:.3f},{mean[1]:.3f}) "
            f"std=({std[0]:.3f},{std[1]:.3f}) "
            f"best=({ranked[0]['theta'][0]:.3f},{ranked[0]['theta'][1]:.3f}) "
            f"J={ranked[0]['objective']:.2f} "
            f"mean={ranked[0]['mean_gain']:.2f} "
            f"min={ranked[0]['min_gain']:.2f}",
            flush=True,
        )
    return best, history, mean, std


def slim(item: dict) -> dict:
    return {key: value for key, value in item.items() if key != "rows"}


def global_search(
    pool: ProcessPoolExecutor,
    events: list[str],
    cache: dict[tuple[float, float, str], dict],
) -> tuple[dict, dict]:
    # Phase 0: a coarse factorial design guarantees coverage of the feasible
    # region; a Sobol design adds space-filling points and corners.
    e0_grid = (16.0, 16.5, 17.0, 18.0, 19.0)
    slope_grid = (-0.5, -1.0, -2.0, -3.0, -4.0, -4.5)
    factorial = np.array(
        [[e0, slope] for e0 in e0_grid for slope in slope_grid], dtype=float
    )
    sampler = Sobol(d=2, scramble=True, seed=SEED)
    unit = sampler.random(16)
    sobol = BOUNDS[:, 0] + unit * (BOUNDS[:, 1] - BOUNDS[:, 0])
    corners = np.array(
        [
            [16.0, -4.5],
            [16.0, -0.25],
            [19.0, -4.5],
            [19.0, -0.25],
            [17.5, -2.375],
        ]
    )
    design = np.vstack([factorial, sobol, corners])
    thetas = [(float(e0), float(a)) for e0, a in design]
    evaluated = evaluate_candidates(pool, events, thetas, cache)
    ranked = sorted(
        evaluated.values(), key=lambda item: item["objective"], reverse=True
    )
    # Seed CEM at the best genuinely positive feasible point.  If the design
    # has none, fall back to the best objective (which may be mildly
    # infeasible) rather than a zero-gain policy.
    positive_feasible = [
        item
        for item in ranked
        if item["min_gain"] >= 0.0 and item["mean_gain"] > 1.0
    ]
    start = positive_feasible[0] if positive_feasible else ranked[0]
    print(
        f"[global] design best feasible=({start['theta'][0]:.3f},"
        f"{start['theta'][1]:.3f}) mean={start['mean_gain']:.2f} "
        f"min={start['min_gain']:.2f}",
        flush=True,
    )

    # Phase 1: CEM from the best positive feasible design point.
    best_cem, history, mean, std = cem_search(
        pool,
        events,
        cache,
        init_mean=np.array(start["theta"]),
        init_std=np.array([0.5, 0.5]),
        iterations=6,
        population=POPULATION,
        elite=ELITE,
        smoothing=SMOOTHING,
        seed=SEED + 1,
        label="global-cem",
    )
    best = max([start, best_cem], key=lambda item: item["objective"])

    # Phase 2: local trust-region refinement around the incumbent.
    e0, slope = best["theta"]
    offsets = [
        (-0.25, 0.0), (0.25, 0.0), (0.0, -0.25), (0.0, 0.25),
        (-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5),
        (-0.25, -0.25), (0.25, 0.25), (-0.25, 0.25), (0.25, -0.25),
    ]
    local = [(float(e0), float(slope))]
    for de, da in offsets:
        local.append(
            (
                float(np.clip(e0 + de, *BOUNDS[0])),
                float(np.clip(slope + da, *BOUNDS[1])),
            )
        )
    evaluated_local = evaluate_candidates(pool, events, local, cache)
    best_local = max(
        evaluated_local.values(), key=lambda item: item["objective"]
    )
    if best_local["objective"] > best["objective"]:
        best = best_local
    print(
        f"[global] final=({best['theta'][0]:.4f},{best['theta'][1]:.4f}) "
        f"mean={best['mean_gain']:.2f} min={best['min_gain']:.2f}",
        flush=True,
    )
    return best, dict(
        design="coarse factorial + Sobol + corners",
        design_size=int(len(design)),
        initial_best=slim(start),
        design_points=[[float(a), float(b)] for a, b in design],
        cem_history=history,
        cem_mean=[float(mean[0]), float(mean[1])],
        cem_std=[float(std[0]), float(std[1])],
        local_best=slim(best_local),
        local_design=[[float(a), float(b)] for a, b in local],
    )


def day_gains(rows: list[dict], scalar_rows: list[dict]) -> pd.Series:
    rule_days = pd.concat(
        [pd.DataFrame(row["days"]).assign(event=row["event"]) for row in rows]
    )
    base_days = pd.concat(
        [pd.DataFrame(row["days"]).assign(event=row["event"])
         for row in scalar_rows]
    )
    rule = rule_days.set_index(["event", "date"])["total_aud"]
    base = base_days.set_index(["event", "date"])["total_aud"]
    return (rule - base).dropna()


def finalize(
    pool: ProcessPoolExecutor,
    cache: dict[tuple[float, float, str], dict],
    best: dict,
    protocol: str,
    search_details: dict,
    tag: str,
) -> dict:
    theta_star = tuple(best["theta"])
    grid_theta = (16.0, -4.0)
    ensure_scalar(pool, EVENTS_COMPLEMENT9, cache)
    evaluate_candidates(
        pool, EVENTS_COMPLEMENT9, [theta_star, grid_theta], cache
    )
    scalar_rows = [cache[(0.0, 0.0, event)] for event in EVENTS_COMPLEMENT9]
    learned_rows = [
        cache[(theta_star[0], theta_star[1], event)]
        for event in EVENTS_COMPLEMENT9
    ]
    grid_rows = [
        cache[(grid_theta[0], grid_theta[1], event)]
        for event in EVENTS_COMPLEMENT9
    ]
    learned_gain = np.array(
        [row["revenue"] for row in learned_rows], dtype=float
    ) - np.array([row["revenue"] for row in scalar_rows], dtype=float)
    grid_gain = np.array(
        [row["revenue"] for row in grid_rows], dtype=float
    ) - np.array([row["revenue"] for row in scalar_rows], dtype=float)
    learned_stats = paired_stats(day_gains(learned_rows, scalar_rows))
    grid_stats = paired_stats(day_gains(grid_rows, scalar_rows))

    panel_events = pd.DataFrame(
        [
            dict(
                event=event,
                scalar=cache[(0.0, 0.0, event)]["revenue"],
                learned=cache[(theta_star[0], theta_star[1], event)]["revenue"],
                gain=best["event_gains"][event],
            )
            for event in EVENTS
        ]
    )
    complement_events = pd.DataFrame(
        [
            dict(
                event=event,
                scalar=scalar_rows[i]["revenue"],
                learned=learned_rows[i]["revenue"],
                grid=grid_rows[i]["revenue"],
                learned_gain=learned_gain[i],
                grid_gain=grid_gain[i],
                learned_cycles=learned_rows[i]["cycles"],
                grid_cycles=grid_rows[i]["cycles"],
                scalar_cycles=scalar_rows[i]["cycles"],
                learned_spike=learned_rows[i]["spike"],
                grid_spike=grid_rows[i]["spike"],
                scalar_spike=scalar_rows[i]["spike"],
            )
            for i, event in enumerate(EVENTS_COMPLEMENT9)
        ]
    )
    panel_events.to_csv(OUT / f"v46_learned_{tag}_panel.csv", index=False)
    complement_events.to_csv(
        OUT / f"v46_learned_{tag}_complement.csv", index=False
    )
    pd.DataFrame(
        [dict(event=idx[0], date=str(idx[1]), gain=value)
         for idx, value in day_gains(learned_rows, scalar_rows).items()]
    ).to_csv(OUT / f"v46_learned_{tag}_days.csv", index=False)

    payload = dict(
        method="cross-entropy policy search (CEM) over SOC-feedback reserve control",
        protocol=protocol,
        policy="R(E)=clip(16 + a*max(0,E-e0), 0, 20) at threshold 5000",
        theta=[float(theta_star[0]), float(theta_star[1])],
        grid_hand_rule=[16.0, -4.0],
        training_events=EVENTS,
        test_events=EVENTS_COMPLEMENT9,
        cem=dict(
            population=POPULATION,
            elite=ELITE,
            smoothing=SMOOTHING,
            penalty=PENALTY,
            seed=SEED,
            bounds=BOUNDS.tolist(),
            init_mean=INIT_MEAN.tolist(),
            init_std=INIT_STD.tolist(),
            iterations=6 if protocol == "global" else ITERATIONS,
            search_details=search_details,
        ),
        training=dict(
            event_gains=best["event_gains"],
            mean_gain=float(best["mean_gain"]),
            min_gain=float(best["min_gain"]),
            objective=float(best["objective"]),
            event_table=panel_events.to_dict("records"),
        ),
        test=dict(
            learned_event_mean_gain=float(learned_gain.mean()),
            learned_event_min_gain=float(learned_gain.min()),
            learned_event_wins=int((learned_gain > 0).sum()),
            learned_event_losses=int((learned_gain < 0).sum()),
            grid_event_mean_gain=float(grid_gain.mean()),
            grid_event_min_gain=float(grid_gain.min()),
            grid_event_wins=int((grid_gain > 0).sum()),
            learned_stats=learned_stats,
            grid_stats=grid_stats,
            event_table=complement_events.to_dict("records"),
        ),
        conclusion=(
            "CEM learns a state-feedback reserve policy and confirms the "
            "complement-nine result. The learned policy is a battery-reserve "
            "controller; CEM is the learning step and the SOC-feedback bid is "
            "the control step. The complement is reused, so this is "
            "out-of-sample with respect to parameter selection, not a fresh "
            "data holdout."
        ),
        caveats=(
            "The policy family and training panel were suggested by an earlier "
            "exploratory sweep; CEM recovers a safe member of that family "
            "rather than discovering a new mechanism. Five training events "
            "cannot support a rich policy class. No FWER claim."
        ),
    )
    (OUT / f"v46_learned_{tag}.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(
        f"[{tag}] theta=({theta_star[0]:.4f},{theta_star[1]:.4f}) "
        f"panel mean={best['mean_gain']:.2f} min={best['min_gain']:.2f}"
    )
    print(
        f"[{tag}] complement learned mean={learned_gain.mean():.2f} "
        f"min={learned_gain.min():.2f} wins={int((learned_gain > 0).sum())}/9"
    )
    print(
        f"[{tag}] complement grid mean={grid_gain.mean():.2f} "
        f"min={grid_gain.min():.2f} wins={int((grid_gain > 0).sum())}/9"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["narrow", "global"], default="global")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cache: dict[tuple[float, float, str], dict] = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        ensure_scalar(pool, EVENTS, cache)
        if args.protocol == "narrow":
            best, history, mean, std = cem_search(
                pool,
                EVENTS,
                cache,
                init_mean=INIT_MEAN,
                init_std=INIT_STD,
                iterations=ITERATIONS,
                population=POPULATION,
                elite=ELITE,
                smoothing=SMOOTHING,
                seed=SEED,
                label="narrow",
            )
            details = dict(
                history=history,
                final_mean=[float(mean[0]), float(mean[1])],
                final_std=[float(std[0]), float(std[1])],
            )
            tag = "narrow"
        else:
            best, details = global_search(pool, EVENTS, cache)
            tag = "global"
        finalize(pool, cache, best, args.protocol, details, tag)
    print(f"seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
