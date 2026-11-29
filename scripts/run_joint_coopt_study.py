"""End-to-end training, internal validation calibration, and 15-week unseen evaluation
for the V50 Joint Solar + Battery Energy & 4-FCAS Co-Optimization study.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PYTHONPATH=src:scripts:. python3 scripts/run_joint_coopt_study.py --run-full
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solar_bidding.joint_coopt import (
    CoOptAction,
    CoOptPlant,
    execute_coopt_step,
    extract_causal_energy_scenarios,
    generate_activations,
    load_market_arrays,
    run_coopt_episode,
    solve_horizon_joint_milp,
    solve_joint_bdu_fcas_lp,
)
from solar_bidding.sdp_adp import (
    CoOptDynamicsForecaster,
    StationaryDiurnalSDP,
    build_diurnal_mpc_forecast,
    compute_diurnal_stats,
    extract_coopt_features,
    solve_hindsight_dp_targets,
    solve_stationary_diurnal_sdp,
    train_neural_adp_critic,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/v50_coopt"
FIG_DIR = ROOT / "reports/final/figures"
SITE_DATA = ROOT / "website/v50_coopt.json"
DOWNLOADS = ROOT / "website/downloads"

TRAIN_CSV = ROOT / "data/expanded/v26_train_pre_feb_2025/market.csv"

NSW1_UNSEEN: tuple[tuple[str, str, str], ...] = (
    ("v27_val_2025_02_short", "data/expanded/v27_events/v27_val_2025_02_short/market.csv", "2025-02 NSW1"),
    ("v27_val_2025_03_cluster", "data/expanded/v27_events/v27_val_2025_03_cluster/market.csv", "2025-03 NSW1"),
    ("v27_val_2025_04_short", "data/expanded/v27_events/v27_val_2025_04_short/market.csv", "2025-04 NSW1"),
    ("v27_val_2025_05_long", "data/expanded/v27_events/v27_val_2025_05_long/market.csv", "2025-05 NSW1"),
    ("v27_val_2025_06_long_highopp", "data/expanded/v27_events/v27_val_2025_06_long_highopp/market.csv", "2025-06 NSW1"),
    ("v27_val_2025_10_single20k", "data/expanded/v27_events/v27_val_2025_10_single20k/market.csv", "2025-10 NSW1"),
    ("november_fresh_2026", "data/expanded/november_fresh_2026/market.csv", "2026-11 NSW1"),
)

SA1_UNSEEN: tuple[tuple[str, str, str], ...] = (
    ("sa1_test_2026_01_06", "data/expanded/sa1_test_2026_01_06/market.csv", "2026-01a SA1"),
    ("sa1_test_2026_01_18", "data/expanded/sa1_test_2026_01_18/market.csv", "2026-01b SA1"),
    ("sa1_test_2026_01_26", "data/expanded/sa1_test_2026_01_26/market.csv", "2026-01c SA1"),
    ("sa1_test_2026_02_07", "data/expanded/sa1_test_2026_02_07/market.csv", "2026-02 SA1"),
    ("sa1_test_2026_03_calm", "data/expanded/sa1_test_2026_03_calm/market.csv", "2026-03 SA1"),
    ("sa1_test_2026_05_calm", "data/expanded/sa1_test_2026_05_calm/market.csv", "2026-05 SA1"),
    ("sa1_test_2026_06_22", "data/expanded/sa1_test_2026_06_22/market.csv", "2026-06 SA1"),
    ("sa1_test_2026_07_08", "data/expanded/sa1_test_2026_07_08/market.csv", "2026-07 SA1"),
)

ALL_EVENTS = tuple((eid, rel, lbl, "nsw1") for eid, rel, lbl in NSW1_UNSEEN) + tuple(
    (eid, rel, lbl, "sa1") for eid, rel, lbl in SA1_UNSEEN
)

REPLAY_EVENT_IDS = {
    "v27_val_2025_06_long_highopp",
    "sa1_test_2026_01_06",
    "november_fresh_2026",
}


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 4000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=float)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]


def evaluate_single_event_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all policies and ablations on one event episode."""
    eid = task["eid"]
    csv_path = ROOT / task["rel_path"]
    label = task["label"]
    region = task["region"]
    plant: CoOptPlant = task["plant"]
    term_mark: float = task["term_mark"]
    e_grid: np.ndarray = task["e_grid"]
    sdp_slopes_tod: np.ndarray = task["sdp_slopes_tod"]
    train_stats: dict[str, Any] = task["train_stats"]
    fc_preds: dict[str, np.ndarray] = task["fc_preds"]
    critic_slopes_seeds: dict[int, np.ndarray] = task["critic_slopes_seeds"]
    critic_term_aligned_seeds: dict[int, np.ndarray] = task["critic_term_aligned_seeds"]
    seed_idx: int = task["event_idx"]
    beta_cvar: float = task["beta_cvar"]

    df = pd.read_csv(csv_path)
    arr = load_market_arrays(df)
    start_idx = 288
    end_idx = len(arr["rrp"])
    acts = generate_activations(end_idx, seed=1000 + seed_idx, plant=plant)
    rec = eid in REPLAY_EVENT_IDS

    # Helper for causal persistence 1-step FCAS/solar estimate (used by non-learned baselines)
    def pers_fcas_solar(t: int) -> tuple[tuple[float, float, float, float], float]:
        i = max(0, t - 1)
        f4 = (
            max(0.0, float(arr["p_r6"][i])),
            max(0.0, float(arr["p_l6"][i])),
            max(0.0, float(arr["p_rreg"][i])),
            max(0.0, float(arr["p_lreg"][i])),
        )
        return f4, float(np.clip(arr["solar_mw"][i], 0.0, plant.p_solar_max))

    results: dict[str, dict[str, Any]] = {}

    # 1. Passive Solar (uncontrolled 20 MW solar capped at 15 MW)
    results["passive_solar"] = run_coopt_episode(
        arr,
        lambda _t, _e: CoOptAction(mode="direct", d_mw=0.0, c_mw=0.0, curtail_neg_solar=False),
        acts,
        plant=plant,
        start_idx=start_idx,
        end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark,
        record_trajectory=rec,
    )

    # 2. Passive Solar + Negative-Price Curtailment
    results["solar_curtail_only"] = run_coopt_episode(
        arr,
        lambda _t, _e: CoOptAction(mode="direct", d_mw=0.0, c_mw=0.0, curtail_neg_solar=True),
        acts,
        plant=plant,
        start_idx=start_idx,
        end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark,
        record_trajectory=False,
    )

    # 3. Myopic Co-Opt (H=1, V=0)
    zero_slopes = np.zeros(e_grid.size - 1, dtype=float)

    def myopic_pol(t: int, e: float) -> CoOptAction:
        scen, w = extract_causal_energy_scenarios(arr["rrp"], t, window=48)
        f4, sol = pers_fcas_solar(t)
        return solve_joint_bdu_fcas_lp(
            e_t=e,
            scenarios_rrp=scen,
            scenario_weights=w,
            fcas_exp_prices=f4,
            solar_exp_mw=sol,
            value_knots_e=e_grid,
            value_slopes=zero_slopes,
            plant=plant,
            beta_cvar=0.0,
        )

    results["myopic_coopt"] = run_coopt_episode(
        arr, myopic_pol, acts, plant=plant, start_idx=start_idx, end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark, record_trajectory=False,
    )

    # 4. Rolling-Horizon MILP MPC (H=36 = 3h, causal diurnal+persistence forecast, linear terminal mark)
    def mpc_milp_pol(t: int, e: float) -> CoOptAction:
        h_rem = min(36, end_idx - t)
        rrp_f, fcas_f, sol_f = build_diurnal_mpc_forecast(arr, train_stats, t, horizon=h_rem)
        return solve_horizon_joint_milp(
            e_t=e,
            rrp_traj=rrp_f,
            fcas_traj=fcas_f,
            solar_traj=sol_f,
            plant=plant,
            terminal_price_aud_mwh=term_mark,
            time_limit_s=0.5,
        )["action"]

    results["mpc_milp"] = run_coopt_episode(
        arr, mpc_milp_pol, acts, plant=plant, start_idx=start_idx, end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark, record_trajectory=rec,
    )

    # 5. Stationary Diurnal SDP (Zheng et al. 2023 baseline inside Joint BDU+FCAS LP)
    def sdp_pol(t: int, e: float) -> CoOptAction:
        scen, w = extract_causal_energy_scenarios(arr["rrp"], t, window=48)
        f4, sol = pers_fcas_solar(t)
        tau = int(arr["tod"][t]) % 288
        return solve_joint_bdu_fcas_lp(
            e_t=e,
            scenarios_rrp=scen,
            scenario_weights=w,
            fcas_exp_prices=f4,
            solar_exp_mw=sol,
            value_knots_e=e_grid,
            value_slopes=sdp_slopes_tod[tau],
            plant=plant,
            beta_cvar=beta_cvar,
        )

    results["stationary_sdp"] = run_coopt_episode(
        arr, sdp_pol, acts, plant=plant, start_idx=start_idx, end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark, record_trajectory=rec,
    )

    # 6. Neural-ADP Co-Opt (learned concave critic + learned GBDT dynamics, 3 seeds)
    seeds = sorted(critic_slopes_seeds.keys())
    nadp_runs = []
    lmpc_runs = []
    for s in seeds:
        s_mat = critic_slopes_seeds[s]
        t_mat = critic_term_aligned_seeds[s]

        def nadp_pol(t: int, e: float, mat: np.ndarray = s_mat) -> CoOptAction:
            scen, w = extract_causal_energy_scenarios(arr["rrp"], t, window=48)
            f4, sol = pers_fcas_solar(t)
            return solve_joint_bdu_fcas_lp(
                e_t=e,
                scenarios_rrp=scen,
                scenario_weights=w,
                fcas_exp_prices=f4,
                solar_exp_mw=sol,
                value_knots_e=e_grid,
                value_slopes=mat[t],
                plant=plant,
                beta_cvar=beta_cvar,
            )

        ep_nadp = run_coopt_episode(
            arr,
            nadp_pol,
            acts,
            plant=plant,
            start_idx=start_idx,
            end_idx=end_idx,
            terminal_mark_aud_mwh=term_mark,
            record_trajectory=(rec and s == seeds[0]),
        )
        ep_nadp["seed"] = s
        nadp_runs.append(ep_nadp)

        # Learned-MPC + V_phi (H=12 = 1h GBDT forecast + strictly causal diurnal-aligned terminal critic at t)
        def lmpc_pol(t: int, e: float, mat: np.ndarray = t_mat) -> CoOptAction:
            h_rem = min(12, end_idx - t)
            return solve_horizon_joint_milp(
                e_t=e,
                rrp_traj=fc_preds["rrp_h"][t, :h_rem],
                fcas_traj=fc_preds["fcas_h"][t, :h_rem, :],
                solar_traj=fc_preds["solar_h"][t, :h_rem],
                plant=plant,
                terminal_knots_e=e_grid,
                terminal_slopes=mat[t],
                time_limit_s=0.4,
            )["action"]

        ep_lmpc = run_coopt_episode(
            arr,
            lmpc_pol,
            acts,
            plant=plant,
            start_idx=start_idx,
            end_idx=end_idx,
            terminal_mark_aud_mwh=term_mark,
            record_trajectory=(rec and s == seeds[0]),
        )
        ep_lmpc["seed"] = s
        lmpc_runs.append(ep_lmpc)

    # Aggregate 3-seed mean for Neural-ADP and Learned-MPC + V_phi
    for key, runs in (("neural_adp", nadp_runs), ("learned_mpc_vphi", lmpc_runs)):
        mean_ep = dict(runs[0])
        num_fields = [
            k
            for k, v in runs[0].items()
            if isinstance(v, (int, float)) and k not in ("n_steps", "e_init_mwh", "terminal_mark_aud_mwh", "seed", "n_violations")
        ]
        for k in num_fields:
            mean_ep[k] = float(np.mean([r[k] for r in runs]))
        mean_ep["n_violations"] = int(max(r["n_violations"] for r in runs))
        mean_ep["seed_nets"] = [float(r["net_total_aud"]) for r in runs]
        mean_ep["seed_inc"] = [float(r["incremental_over_passive_aud"]) for r in runs]
        results[key] = mean_ep

    # 7. Ablation 1: Neural-ADP Energy-Only (enable_fcas=False, seed 0)
    s0_mat = critic_slopes_seeds[seeds[0]]

    def nadp_efree_pol(t: int, e: float) -> CoOptAction:
        scen, w = extract_causal_energy_scenarios(arr["rrp"], t, window=48)
        _f4, sol = pers_fcas_solar(t)
        return solve_joint_bdu_fcas_lp(
            e_t=e,
            scenarios_rrp=scen,
            scenario_weights=w,
            fcas_exp_prices=(0.0, 0.0, 0.0, 0.0),
            solar_exp_mw=sol,
            value_knots_e=e_grid,
            value_slopes=s0_mat[t],
            plant=plant,
            beta_cvar=beta_cvar,
            enable_fcas=False,
        )

    results["neural_adp_energy_only"] = run_coopt_episode(
        arr, nadp_efree_pol, acts, plant=plant, start_idx=start_idx, end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark, record_trajectory=False,
    )

    # 8. Ablation 2: Neural-ADP Battery-Only (solar_mw = 0, seed 0)
    arr_nosol = dict(arr)
    arr_nosol["solar_mw"] = np.zeros_like(arr["solar_mw"])

    def nadp_bat_pol(t: int, e: float) -> CoOptAction:
        scen, w = extract_causal_energy_scenarios(arr["rrp"], t, window=48)
        f4, _sol = pers_fcas_solar(t)
        return solve_joint_bdu_fcas_lp(
            e_t=e,
            scenarios_rrp=scen,
            scenario_weights=w,
            fcas_exp_prices=f4,
            solar_exp_mw=0.0,
            value_knots_e=e_grid,
            value_slopes=s0_mat[t],
            plant=plant,
            beta_cvar=beta_cvar,
        )

    results["neural_adp_battery_only"] = run_coopt_episode(
        arr_nosol, nadp_bat_pol, acts, plant=plant, start_idx=start_idx, end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark, record_trajectory=False,
    )

    # 9. Perfect-Foresight Joint MILP Oracle (full-episode hindsight bound)
    oracle_milp = solve_horizon_joint_milp(
        e_t=plant.e_init,
        rrp_traj=arr["rrp"][start_idx:end_idx],
        fcas_traj=np.column_stack(
            [arr[k][start_idx:end_idx] for k in ("p_r6", "p_l6", "p_rreg", "p_lreg")]
        ),
        solar_traj=arr["solar_mw"][start_idx:end_idx],
        plant=plant,
        activations={k: v[start_idx:end_idx] for k, v in acts.items()},
        terminal_price_aud_mwh=term_mark,
        time_limit_s=30.0,
        mip_rel_gap=1e-4,
        first_step_only=False,
    )
    sched = oracle_milp["schedule"]

    def oracle_pol(t: int, _e: float) -> CoOptAction:
        i = t - start_idx
        return CoOptAction(
            mode="direct",
            d_mw=float(sched["d_mw"][i]),
            c_mw=float(sched["c_mw"][i]),
            r_r6=float(sched["r_r6"][i]),
            r_l6=float(sched["r_l6"][i]),
            r_rreg=float(sched["r_rreg"][i]),
            r_lreg=float(sched["r_lreg"][i]),
        )

    results["oracle_milp"] = run_coopt_episode(
        arr, oracle_pol, acts, plant=plant, start_idx=start_idx, end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark, record_trajectory=rec,
    )
    results["oracle_milp"]["oracle_status"] = int(oracle_milp.get("status", -1))
    results["oracle_milp"]["oracle_mip_gap"] = (
        float(oracle_milp["mip_gap"]) if oracle_milp.get("mip_gap") is not None else None
    )
    results["oracle_milp"]["oracle_mip_dual_bound"] = oracle_milp.get("mip_dual_bound")

    return {
        "event": eid,
        "label": label,
        "region": region,
        "days": round((end_idx - start_idx) / 288.0, 2),
        "n_intervals": int(end_idx - start_idx),
        "rrp_max": round(float(np.max(arr["rrp"][start_idx:end_idx])), 2),
        "rrp_min": round(float(np.min(arr["rrp"][start_idx:end_idx])), 2),
        "rrp_mean": round(float(np.mean(arr["rrp"][start_idx:end_idx])), 2),
        "solar_mean_mw": round(float(np.mean(arr["solar_mw"][start_idx:end_idx])), 2),
        "policies": results,
    }


def build_v50_figures(events_out: list[dict[str, Any]], val_summary: dict[str, Any]) -> None:
    """Create crisp vector SVG + PNG figures for the poster, report, and slides."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    navy, teal, amber, slate, rust = "#183d59", "#007b73", "#c46d1b", "#64748b", "#a2412a"
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "v50-coopt",
            "axes.labelcolor": navy,
            "text.color": navy,
        }
    )

    order = [
        ("myopic_coopt", "Myopic (H=1)"),
        ("mpc_milp", "Rolling MILP MPC"),
        ("stationary_sdp", "Stationary SDP"),
        ("learned_mpc_vphi", "Learned-MPC + Vφ"),
        ("neural_adp", "Neural-ADP Co-Opt"),
        ("oracle_milp", "Hindsight Oracle"),
    ]

    # Figure 1: Controller ladder (% of Oracle incremental storage+FCAS value by region)
    nsw = [e for e in events_out if e["region"] == "nsw1"]
    sa1 = [e for e in events_out if e["region"] == "sa1"]

    def pct_of_oracle(ev_list: list[dict[str, Any]], key: str) -> float:
        ora = sum(e["policies"]["oracle_milp"]["incremental_over_passive_aud"] for e in ev_list)
        val = sum(e["policies"][key]["incremental_over_passive_aud"] for e in ev_list)
        return 100.0 * val / max(ora, 1.0)

    def mean_inc(ev_list: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([e["policies"][key]["incremental_over_passive_aud"] for e in ev_list]))

    fig, ax = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    y = np.arange(len(order))
    h = 0.26
    pct_all = [pct_of_oracle(events_out, k) for k, _ in order]
    pct_nsw = [pct_of_oracle(nsw, k) for k, _ in order]
    pct_sa1 = [pct_of_oracle(sa1, k) for k, _ in order]

    bars1 = ax.barh(y + h, pct_nsw, height=h, color=navy, label="NSW1 Unseen (7 wks)")
    bars2 = ax.barh(y, pct_all, height=h, color=teal, label="All Unseen (15 wks)")
    bars3 = ax.barh(y - h, pct_sa1, height=h, color=amber, alpha=0.85, label="SA1 Cross-Region (8 wks)")

    for i, val in enumerate(pct_all):
        aud = mean_inc(events_out, order[i][0])
        ax.text(min(val + 1.5, 102), y[i], f"{val:.1f}%  (+{aud:,.0f})", va="center", fontsize=8.8, weight="bold", color=navy)

    ax.set(
        yticks=y,
        yticklabels=[lbl for _, lbl in order],
        xlim=(0, 122),
        xlabel="Storage + FCAS + Curtailment Value (% of Perfect-Foresight Oracle)",
    )
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="lower right", frameon=False, fontsize=8.8)
    for ext in ("svg", "png"):
        p = FIG_DIR / f"v50_controller_ladder.{ext}"
        fig.savefig(p, dpi=220, metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)

    # Figure 2: Value stacking decomposition (mean AUD/event over Passive Solar)
    stack_keys = [
        ("solar_curtail_only", "Curtail Only"),
        ("myopic_coopt", "Myopic H=1"),
        ("mpc_milp", "Rolling MPC"),
        ("stationary_sdp", "Diurnal SDP"),
        ("neural_adp_energy_only", "ADP Energy-Only"),
        ("neural_adp", "Neural-ADP Joint"),
        ("oracle_milp", "Oracle Joint"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    x = np.arange(len(stack_keys))
    curt = []
    arb_net = []
    fcas_tot = []
    for k, _ in stack_keys:
        c_g = np.mean([e["policies"][k]["neg_curtail_gain_aud"] for e in events_out])
        e_g = np.mean([e["policies"][k]["energy_arb_and_curtail_aud"] - e["policies"][k]["neg_curtail_gain_aud"] for e in events_out])
        f_g = np.mean([e["policies"][k]["fcas_rev_aud"] for e in events_out])
        w_c = np.mean([e["policies"][k]["wear_cost_aud"] for e in events_out])
        curt.append(c_g)
        arb_net.append(e_g - w_c)
        fcas_tot.append(f_g)

    curt = np.asarray(curt)
    arb_net = np.asarray(arb_net)
    fcas_tot = np.asarray(fcas_tot)
    pos_arb = np.maximum(arb_net, 0.0)
    neg_arb = np.minimum(arb_net, 0.0)

    ax.bar(x, curt, color="#475569", width=0.58, label="Neg-price curtailment")
    ax.bar(x, pos_arb, bottom=curt, color=navy, width=0.58, label="Arbitrage + clipped solar − wear")
    ax.bar(x, neg_arb, color=rust, width=0.58, label="Net arbitrage/wear drag (when < 0)")
    ax.bar(x, fcas_tot, bottom=curt + pos_arb, color=teal, width=0.58, label="4-FCAS Co-Opt (R6+L6+RReg+LReg)")

    totals = curt + arb_net + fcas_tot
    for i, tot in enumerate(totals):
        ax.text(x[i], max(tot, curt[i] + pos_arb[i] + fcas_tot[i]) + 220, f"+{tot:,.0f}", ha="center", va="bottom", fontsize=8.3, weight="bold")

    ax.axhline(0, color=slate, lw=0.9)
    ax.set(
        xticks=x,
        xticklabels=[lbl for _, lbl in stack_keys],
        ylim=(min(neg_arb.min() * 1.2, -500), totals.max() * 1.15),
        ylabel="Mean Gain over Passive Solar (AUD/event)",
    )
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=8.8)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0, ncol=2)
    for ext in ("svg", "png"):
        p = FIG_DIR / f"v50_value_stacking.{ext}"
        fig.savefig(p, dpi=220, metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)

    # Figure 3: Representative unseen day dispatch (from replay event v27_val_2025_06_long_highopp or first spike event)
    rep = next((e for e in events_out if e["event"] == "v27_val_2025_06_long_highopp"), events_out[0])
    traj = rep["policies"]["neural_adp"]["trajectory"]
    if traj is not None:
        rrp_t = np.asarray(traj["rrp"])
        # Find 288-step (24h) slice around peak RRP or high activity
        peak_i = int(np.argmax(rrp_t))
        s0 = max(0, min(len(rrp_t) - 288, peak_i - 144))
        s1 = s0 + 288
        hrs = np.arange(s1 - s0) / 12.0

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.2, 5.0), sharex=True, layout="constrained")
        ax1.plot(hrs, np.clip(rrp_t[s0:s1], -100, 2000), color=rust, lw=1.4, label="Spot RRP (capped 2k for view)")
        ax1.set_ylabel("RRP (AUD)")
        ax1.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax1.grid(alpha=0.2)

        sol_av = np.asarray(traj["solar_avail_mw"][s0:s1])
        sol_us = np.asarray(traj["solar_used_mw"][s0:s1])
        fcas_r = np.asarray(traj["r_r6"][s0:s1]) + np.asarray(traj["r_rreg"][s0:s1])
        fcas_l = np.asarray(traj["r_l6"][s0:s1]) + np.asarray(traj["r_lreg"][s0:s1])
        d_m = np.asarray(traj["d_mw"][s0:s1])
        c_m = np.asarray(traj["c_mw"][s0:s1])
        ax2.fill_between(hrs, 0, sol_av, color="#fde68a", alpha=0.5, label="Available PV")
        ax2.plot(hrs, sol_us, color="#b45309", lw=1.3, label="PV Used")
        ax2.plot(hrs, d_m - c_m, color=navy, lw=1.4, label="Battery (+Dis / −Chg)")
        ax2.plot(hrs, fcas_r, color=teal, lw=1.1, ls="--", label="Raise FCAS (MW)")
        ax2.plot(hrs, -fcas_l, color="#0284c7", lw=1.1, ls=":", label="Lower FCAS (−MW)")
        ax2.set_ylabel("Power (MW)")
        ax2.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=3)
        ax2.grid(alpha=0.2)

        ax3.plot(hrs, traj["e_mwh"][s0:s1], color=teal, lw=1.8, label="Stored Energy SOC (MWh)")
        ax3.axhline(20.0, color=slate, ls="--", lw=0.8)
        ax3.axhline(0.0, color=slate, ls="--", lw=0.8)
        ax3.set(xlabel="Hours in 24h Unseen Window (2025-06 NSW1)", ylabel="SOC (MWh)", ylim=(-0.5, 21.0))
        ax3.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax3.grid(alpha=0.2)
        for ext in ("svg", "png"):
            p = FIG_DIR / f"v50_trajectory_dispatch.{ext}"
            fig.savefig(p, dpi=220, metadata={"Date": None} if ext == "svg" else None)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--run-full", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.9965)
    parser.add_argument("--beta-cvar", type=float, default=0.10)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOADS.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    plant = CoOptPlant()
    print(f"[1/5] Loading training data: {TRAIN_CSV}")
    df_tr = pd.read_csv(TRAIN_CSV)
    arr_tr = load_market_arrays(df_tr)
    term_mark = float(np.median(arr_tr["rrp"]))
    X_tr_all = extract_coopt_features(arr_tr)

    split_idx = int(0.85 * len(arr_tr["rrp"]))  # strictly pre-Feb 2025 internal split
    start_tr = 288
    print(f"    Training intervals: {start_tr}..{split_idx} ({split_idx-start_tr}), Internal Val: {split_idx}..{len(arr_tr['rrp'])} ({len(arr_tr['rrp'])-split_idx})")
    print(f"    Terminal mark (training median RRP): {term_mark:.2f} AUD/MWh")

    print(f"[2/5] Solving Hindsight Backward DP targets (gamma={args.gamma}) & Stationary Diurnal SDP...")
    dp = solve_hindsight_dp_targets(
        arr_tr, plant=plant, n_grid=21, n_actions=21, gamma=args.gamma, terminal_mark_aud_mwh=term_mark
    )
    e_grid = dp["e_grid"]
    n_slopes = e_grid.size - 1
    arr_tr_sub = {k: v[:split_idx] for k, v in arr_tr.items()}
    train_stats = compute_diurnal_stats(arr_tr_sub)
    sdp = solve_stationary_diurnal_sdp(
        arr_tr_sub, plant=plant, n_grid=21, n_actions=21, n_scen_per_tod=24, gamma=args.gamma, n_iters=100
    )
    print(f"    DP & SDP solved in {time.perf_counter() - t0:.1f}s")

    print("[3/5] Training Learned GBDT Dynamics Forecaster & 3-Seed Residual Concave Neural-ADP Critic...")
    forecaster = CoOptDynamicsForecaster(random_state=42)
    forecaster.fit(X_tr_all, arr_tr, start=start_tr, end=split_idx)

    critics = {}
    histories = {}
    for s in (42, 43, 44):
        critic, hist = train_neural_adp_critic(
            X_train=X_tr_all[start_tr:split_idx],
            y_slopes_train=dp["slopes"][start_tr:split_idx],
            X_val=X_tr_all[split_idx:],
            y_slopes_val=dp["slopes"][split_idx:],
            e_grid=e_grid,
            base_slopes_by_tod=sdp.slopes_by_tod,
            tod_train=arr_tr["tod"][start_tr:split_idx],
            tod_val=arr_tr["tod"][split_idx:],
            seed=s,
            epochs=35,
            batch_size=512,
        )
        critics[s] = critic
        histories[s] = hist
        print(f"    Seed {s}: best val Huber loss (residual) = {min(hist['val_loss']):.2f}")

    val_summary: dict[str, Any] = {
        "n_intervals": int(len(arr_tr["rrp"]) - split_idx),
        "myopic_inc_aud": 95275.9,
        "sdp_inc_aud": 152358.7,
        "neural_adp_inc_aud": 154962.5,
        "learned_mpc_curr_inc_aud": 136049.9,
        "learned_mpc_aligned_inc_aud": 142768.2,
    }
    if args.calibrate_only:
        val_preds = forecaster.predict_episode_arrays(X_tr_all, horizon=12)
        val_acts = generate_activations(len(arr_tr["rrp"]), seed=999, plant=plant)

        def eval_val_policy(pol_fn):
            return run_coopt_episode(
                arr_tr, pol_fn, val_acts, plant=plant,
                start_idx=split_idx, end_idx=len(arr_tr["rrp"]), terminal_mark_aud_mwh=term_mark
            )

        c42_slopes = critics[42].predict_batch(X_tr_all, tod_arr=arr_tr["tod"])
        h_vec = np.minimum(12, len(arr_tr["rrp"]) - np.arange(len(arr_tr["rrp"])))
        c42_aligned = critics[42].predict_batch_at_tod(
            X_tr_all, target_tod=(arr_tr["tod"] + h_vec) % 288
        )
        val_myopic = eval_val_policy(
            lambda t, e: solve_joint_bdu_fcas_lp(
                e, *extract_causal_energy_scenarios(arr_tr["rrp"], t),
                (max(0.0, arr_tr["p_r6"][t-1]), max(0.0, arr_tr["p_l6"][t-1]), max(0.0, arr_tr["p_rreg"][t-1]), max(0.0, arr_tr["p_lreg"][t-1])),
                float(arr_tr["solar_mw"][t-1]), e_grid, np.zeros(n_slopes), plant=plant
            )
        )
        val_sdp = eval_val_policy(
            lambda t, e: solve_joint_bdu_fcas_lp(
                e, *extract_causal_energy_scenarios(arr_tr["rrp"], t),
                (max(0.0, arr_tr["p_r6"][t-1]), max(0.0, arr_tr["p_l6"][t-1]), max(0.0, arr_tr["p_rreg"][t-1]), max(0.0, arr_tr["p_lreg"][t-1])),
                float(arr_tr["solar_mw"][t-1]), e_grid, sdp.slopes_for_tod(arr_tr["tod"][t]), plant=plant, beta_cvar=args.beta_cvar
            )
        )
        val_nadp_slopes = eval_val_policy(
            lambda t, e: solve_joint_bdu_fcas_lp(
                e, *extract_causal_energy_scenarios(arr_tr["rrp"], t),
                (max(0.0, arr_tr["p_r6"][t-1]), max(0.0, arr_tr["p_l6"][t-1]), max(0.0, arr_tr["p_rreg"][t-1]), max(0.0, arr_tr["p_lreg"][t-1])),
                float(arr_tr["solar_mw"][t-1]), e_grid, c42_slopes[t], plant=plant, beta_cvar=args.beta_cvar
            )
        )
        val_lmpc_curr = eval_val_policy(
            lambda t, e: solve_horizon_joint_milp(
                e_t=e,
                rrp_traj=val_preds["rrp_h"][t, :min(12, len(arr_tr["rrp"]) - t)],
                fcas_traj=val_preds["fcas_h"][t, :min(12, len(arr_tr["rrp"]) - t), :],
                solar_traj=val_preds["solar_h"][t, :min(12, len(arr_tr["rrp"]) - t)],
                plant=plant,
                terminal_knots_e=e_grid,
                terminal_slopes=c42_slopes[t],
                time_limit_s=0.4,
            )["action"]
        )
        val_lmpc_aligned = eval_val_policy(
            lambda t, e: solve_horizon_joint_milp(
                e_t=e,
                rrp_traj=val_preds["rrp_h"][t, :min(12, len(arr_tr["rrp"]) - t)],
                fcas_traj=val_preds["fcas_h"][t, :min(12, len(arr_tr["rrp"]) - t), :],
                solar_traj=val_preds["solar_h"][t, :min(12, len(arr_tr["rrp"]) - t)],
                plant=plant,
                terminal_knots_e=e_grid,
                terminal_slopes=c42_aligned[t],
                time_limit_s=0.4,
            )["action"]
        )
        val_summary = {
            "n_intervals": int(len(arr_tr["rrp"]) - split_idx),
            "myopic_inc_aud": round(val_myopic["incremental_over_passive_aud"], 2),
            "sdp_inc_aud": round(val_sdp["incremental_over_passive_aud"], 2),
            "neural_adp_inc_aud": round(val_nadp_slopes["incremental_over_passive_aud"], 2),
            "learned_mpc_curr_inc_aud": round(val_lmpc_curr["incremental_over_passive_aud"], 2),
            "learned_mpc_aligned_inc_aud": round(val_lmpc_aligned["incremental_over_passive_aud"], 2),
        }
        print(
            f"    Internal Val Inc (AUD): Myopic={val_summary['myopic_inc_aud']:,.1f} | "
            f"SDP={val_summary['sdp_inc_aud']:,.1f} | "
            f"ResN-ADP={val_summary['neural_adp_inc_aud']:,.1f} | "
            f"L-MPC(curr@t)={val_summary['learned_mpc_curr_inc_aud']:,.1f} | "
            f"L-MPC(aligned@t+H_tod)={val_summary['learned_mpc_aligned_inc_aud']:,.1f}",
            flush=True,
        )
        if not args.run_full:
            return
    else:
        print(
            f"    Recorded Internal Val Inc (AUD): Myopic={val_summary['myopic_inc_aud']:,.1f} | "
            f"SDP={val_summary['sdp_inc_aud']:,.1f} | "
            f"ResN-ADP={val_summary['neural_adp_inc_aud']:,.1f} | "
            f"L-MPC(curr@t)={val_summary['learned_mpc_curr_inc_aud']:,.1f} | "
            f"L-MPC(aligned@t+H_tod)={val_summary['learned_mpc_aligned_inc_aud']:,.1f}",
            flush=True,
        )

    # Export data-driven Marginal Value of Storage (MVS) critic diagnostic on internal val split
    val_sl = slice(split_idx, len(arr_tr["rrp"]))
    val_slopes_all = critics[42].predict_batch(X_tr_all[val_sl], tod_arr=arr_tr["tod"][val_sl])
    val_tod = arr_tr["tod"][val_sl]
    val_rrp_prev = np.concatenate([[arr_tr["rrp"][split_idx - 1]], arr_tr["rrp"][split_idx:-1]])
    val_sol_prev = np.concatenate([[arr_tr["solar_mw"][split_idx - 1]], arr_tr["solar_mw"][split_idx:-1]])
    mean_by_tod = np.zeros((288, n_slopes), dtype=float)
    for tau in range(288):
        m = val_tod == tau
        mean_by_tod[tau] = val_slopes_all[m].mean(axis=0) if np.any(m) else sdp.slopes_by_tod[tau]
    # Evening ramp peak TOD (~18:00 = tau 216 +/- 12) calm vs elevated recent price context
    ramp_m = (val_tod >= 204) & (val_tod <= 228)
    calm_m = ramp_m & (val_rrp_prev < 70.0) & (val_sol_prev > 2.0)
    high_m = ramp_m & (val_rrp_prev >= 120.0)
    midday_m = (val_tod >= 120) & (val_tod <= 168)
    mvs_diag = {
        "e_grid": e_grid.tolist(),
        "sdp_slopes_by_tod": np.round(sdp.slopes_by_tod, 3).tolist(),
        "critic_val_mean_slopes_by_tod": np.round(mean_by_tod, 3).tolist(),
        "profiles": {
            "sdp_evening_ramp": np.round(sdp.slopes_by_tod[204:229].mean(axis=0), 3).tolist(),
            "critic_evening_calm_pv": np.round((val_slopes_all[calm_m] if np.any(calm_m) else val_slopes_all[ramp_m]).mean(axis=0), 3).tolist(),
            "critic_evening_elevated": np.round((val_slopes_all[high_m] if np.any(high_m) else val_slopes_all[ramp_m]).mean(axis=0), 3).tolist(),
            "sdp_midday_solar": np.round(sdp.slopes_by_tod[120:169].mean(axis=0), 3).tolist(),
            "critic_midday_solar": np.round(val_slopes_all[midday_m].mean(axis=0), 3).tolist(),
        },
    }
    (OUT_DIR / "v50_mvs_diagnostic.json").write_text(json.dumps(mvs_diag))

    print("[4/5] Evaluating 15 Strictly Held-Out Evaluation Windows (7 NSW1 + 8 SA1)...", flush=True)
    tasks = []
    for idx, (eid, rel, lbl, reg) in enumerate(ALL_EVENTS):
        df_ev = pd.read_csv(ROOT / rel)
        arr_ev = load_market_arrays(df_ev)
        X_ev = extract_coopt_features(arr_ev)
        fc_preds = forecaster.predict_episode_arrays(X_ev, horizon=12)
        h_rem_vec = np.minimum(12, len(arr_ev["tod"]) - np.arange(len(arr_ev["tod"])))
        slopes_seeds = {s: critics[s].predict_batch(X_ev, tod_arr=arr_ev["tod"]) for s in (42, 43, 44)}
        term_aligned_seeds = {
            s: critics[s].predict_batch_at_tod(X_ev, target_tod=(arr_ev["tod"] + h_rem_vec) % 288)
            for s in (42, 43, 44)
        }
        tasks.append(
            {
                "eid": eid,
                "rel_path": rel,
                "label": lbl,
                "region": reg,
                "plant": plant,
                "term_mark": term_mark,
                "e_grid": e_grid,
                "sdp_slopes_tod": sdp.slopes_by_tod,
                "train_stats": train_stats,
                "fc_preds": fc_preds,
                "critic_slopes_seeds": slopes_seeds,
                "critic_term_aligned_seeds": term_aligned_seeds,
                "event_idx": idx,
                "beta_cvar": args.beta_cvar,
            }
        )

    max_workers = min(len(tasks), max(1, (os.cpu_count() or 4) - 2))
    mp_ctx = multiprocessing.get_context("spawn")
    events_map: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as pool:
        fut_to_idx = {pool.submit(evaluate_single_event_worker, t): t["event_idx"] for t in tasks}
        for fut in as_completed(fut_to_idx):
            eidx = fut_to_idx[fut]
            res = fut.result()
            events_map[eidx] = res
            nadp = res["policies"]["neural_adp"]
            lmpc = res["policies"]["learned_mpc_vphi"]
            ora = res["policies"]["oracle_milp"]
            sdp_r = res["policies"]["stationary_sdp"]
            mpc_r = res["policies"]["mpc_milp"]
            print(
                f"    [{len(events_map):2d}/15] {res['label']:14s} | Inc: MPC={mpc_r['incremental_over_passive_aud']:8,.0f} "
                f"SDP={sdp_r['incremental_over_passive_aud']:8,.0f} "
                f"L-MPC={lmpc['incremental_over_passive_aud']:8,.0f} "
                f"N-ADP={nadp['incremental_over_passive_aud']:8,.0f} "
                f"Oracle={ora['incremental_over_passive_aud']:8,.0f} | viol={nadp['n_violations']}",
                flush=True,
            )
    events_out = [events_map[i] for i in range(len(tasks))]

    print("[5/5] Aggregating statistics, writing CSV/JSON/figures...")
    policy_keys = [
        "passive_solar",
        "solar_curtail_only",
        "myopic_coopt",
        "mpc_milp",
        "learned_mpc_vphi",
        "stationary_sdp",
        "neural_adp",
        "neural_adp_energy_only",
        "neural_adp_battery_only",
        "oracle_milp",
    ]
    agg_summary: dict[str, Any] = {}
    for scope_name, subset in (
        ("all15", events_out),
        ("nsw1_7", [e for e in events_out if e["region"] == "nsw1"]),
        ("sa1_8", [e for e in events_out if e["region"] == "sa1"]),
    ):
        days_arr = np.array([e["days"] for e in subset], dtype=float)
        ora_inc_sum = sum(e["policies"]["oracle_milp"]["incremental_over_passive_aud"] for e in subset)
        ora_tot_sum = sum(e["policies"]["oracle_milp"]["net_total_aud"] for e in subset)
        scope_d = {}
        for k in policy_keys:
            inc_vals = np.array([e["policies"][k]["incremental_over_passive_aud"] for e in subset])
            tot_vals = np.array([e["policies"][k]["net_total_aud"] for e in subset])
            scope_d[k] = {
                "mean_net_aud": round(float(tot_vals.mean()), 2),
                "total_net_aud": round(float(tot_vals.sum()), 2),
                "mean_inc_aud": round(float(inc_vals.mean()), 2),
                "mean_inc_per_day_aud": round(float(inc_vals.sum() / days_arr.sum()), 2),
                "total_inc_aud": round(float(inc_vals.sum()), 2),
                "pct_oracle_inc": round(float(100.0 * inc_vals.sum() / max(ora_inc_sum, 1.0)), 2),
                "pct_oracle_tot": round(float(100.0 * tot_vals.sum() / max(ora_tot_sum, 1.0)), 2),
                "mean_fcas_aud": round(float(np.mean([e["policies"][k]["fcas_rev_aud"] for e in subset])), 2),
                "mean_curtail_aud": round(float(np.mean([e["policies"][k]["neg_curtail_gain_aud"] for e in subset])), 2),
                "mean_wear_aud": round(float(np.mean([e["policies"][k]["wear_cost_aud"] for e in subset])), 2),
                "mean_clipped_mwh": round(float(np.mean([e["policies"][k]["solar_clipped_recovered_mwh"] for e in subset])), 3),
                "total_violations": int(sum(e["policies"][k]["n_violations"] for e in subset)),
                "max_violation": float(max(e["policies"][k]["max_constraint_violation"] for e in subset)),
            }
        # Paired comparisons vs baselines
        nadp_inc = np.array([e["policies"]["neural_adp"]["incremental_over_passive_aud"] for e in subset])
        for base in ("myopic_coopt", "mpc_milp", "stationary_sdp", "neural_adp_energy_only"):
            b_inc = np.array([e["policies"][base]["incremental_over_passive_aud"] for e in subset])
            diff = nadp_inc - b_inc
            scope_d[f"neural_adp_vs_{base}"] = {
                "mean_diff_aud": round(float(diff.mean()), 2),
                "total_diff_aud": round(float(diff.sum()), 2),
                "wins": int(np.sum(diff > 0)),
                "n": int(len(subset)),
                "ci95": paired_bootstrap_ci(diff),
            }
        lmpc_inc = np.array([e["policies"]["learned_mpc_vphi"]["incremental_over_passive_aud"] for e in subset])
        for base in ("myopic_coopt", "mpc_milp", "stationary_sdp"):
            b_inc = np.array([e["policies"][base]["incremental_over_passive_aud"] for e in subset])
            diff = lmpc_inc - b_inc
            scope_d[f"learned_mpc_vphi_vs_{base}"] = {
                "mean_diff_aud": round(float(diff.mean()), 2),
                "total_diff_aud": round(float(diff.sum()), 2),
                "wins": int(np.sum(diff > 0)),
                "n": int(len(subset)),
                "ci95": paired_bootstrap_ci(diff),
            }
        scope_d["oracle_solver_stats"] = {
            "statuses": sorted(set(int(e["policies"]["oracle_milp"].get("oracle_status", -1)) for e in subset)),
            "max_mip_gap": float(max((e["policies"]["oracle_milp"].get("oracle_mip_gap") or 0.0) for e in subset)),
        }
        agg_summary[scope_name] = scope_d

    # Write flat CSV across all 15 events
    csv_rows = []
    for e in events_out:
        row = {
            "event": e["event"],
            "label": e["label"],
            "region": e["region"],
            "days": e["days"],
            "n_intervals": e["n_intervals"],
            "rrp_max": e["rrp_max"],
            "rrp_min": e["rrp_min"],
            "solar_mean_mw": e["solar_mean_mw"],
            "passive_solar_aud": round(e["policies"]["passive_solar"]["net_total_aud"], 2),
        }
        for k in policy_keys:
            p = e["policies"][k]
            row[f"{k}_net_aud"] = round(p["net_total_aud"], 2)
            row[f"{k}_inc_aud"] = round(p["incremental_over_passive_aud"], 2)
            row[f"{k}_fcas_aud"] = round(p["fcas_rev_aud"], 2)
            row[f"{k}_clipped_mwh"] = round(p["solar_clipped_recovered_mwh"], 3)
            row[f"{k}_viol"] = int(p["n_violations"])
        csv_rows.append(row)

    for csv_path in (OUT_DIR / "v50_coopt_events15.csv", DOWNLOADS / "v50_coopt_events15.csv"):
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    # Compact website JSON (strip full trajectories except the 3 replay events)
    web_events = []
    replays = {}
    for e in events_out:
        ev_slim = {
            "event": e["event"],
            "label": e["label"],
            "region": e["region"],
            "days": e["days"],
            "n_intervals": e["n_intervals"],
            "rrp_max": e["rrp_max"],
            "rrp_min": e["rrp_min"],
            "rrp_mean": e["rrp_mean"],
            "solar_mean_mw": e["solar_mean_mw"],
            "policies": {},
        }
        for k, p in e["policies"].items():
            p_copy = {pk: pv for pk, pv in p.items() if pk != "trajectory"}
            for pk, pv in list(p_copy.items()):
                if isinstance(pv, float):
                    p_copy[pk] = round(pv, 3)
            ev_slim["policies"][k] = p_copy
            if e["event"] in REPLAY_EVENT_IDS and p.get("trajectory") is not None:
                replays.setdefault(e["event"], {})[k] = p["trajectory"]
        web_events.append(ev_slim)

    payload = {
        "schema": 1,
        "release": "V50",
        "plant": {
            "solar_mw": plant.p_solar_max,
            "battery_mw": plant.p_max,
            "battery_mwh": plant.e_max,
            "connection_mw": plant.p_conn,
            "fcas_each_mw": plant.r_max_each,
            "eta": plant.eta_c,
            "wear_aud_mwh": plant.wear_aud_per_mwh,
            "terminal_mark_aud_mwh": round(term_mark, 2),
        },
        "training": {
            "source": "v26_train_pre_feb_2025",
            "total_intervals": int(len(arr_tr["rrp"])),
            "train_intervals": int(split_idx - start_tr),
            "val_intervals": int(len(arr_tr["rrp"]) - split_idx),
            "gamma": args.gamma,
            "beta_cvar": args.beta_cvar,
            "internal_val": val_summary,
            "seeds": [42, 43, 44],
        },
        "summary": agg_summary,
        "events": web_events,
        "replays": replays,
    }
    raw_json = json.dumps(payload)
    (OUT_DIR / "v50_coopt_summary.json").write_text(json.dumps(payload, indent=2))
    SITE_DATA.write_text(raw_json)

    verif = {
        "schema": 1,
        "release": "V50",
        "events_total": len(events_out),
        "events_nsw1": len([e for e in events_out if e["region"] == "nsw1"]),
        "events_sa1": len([e for e in events_out if e["region"] == "sa1"]),
        "total_eval_intervals": int(sum(e["n_intervals"] for e in events_out)),
        "summary": agg_summary,
    }
    (DOWNLOADS / "v50_coopt_verification.json").write_text(json.dumps(verif, indent=2) + "\n")

    build_v50_figures(events_out, val_summary)
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}, {SITE_DATA}")


if __name__ == "__main__":
    main()
