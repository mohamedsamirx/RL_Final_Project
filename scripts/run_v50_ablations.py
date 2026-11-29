"""Run V50.1 controlled ablations without touching report/slides:
1. Forecast vs. V_phi decomposition across all 15 unseen weeks (`learned_mpc_no_vphi`).
2. Controlled SA1 regional adaptation trained strictly on 9 pre-2026 SA1 datasets
   (`sa1_val_2024_*`, `sa1_val_2025_*`) and evaluated on the 8 unseen 2026 SA1 weeks.

Writes `reports/v50_coopt/v50_ablations.json` and merges the verified ablation block
into `reports/v50_coopt/v50_coopt_summary.json`, `website/v50_coopt.json`, and
`website/downloads/v50_coopt_verification.json`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from solar_bidding.joint_coopt import (
    CoOptAction,
    CoOptPlant,
    extract_causal_energy_scenarios,
    generate_activations,
    load_market_arrays,
    run_coopt_episode,
    solve_horizon_joint_milp,
    solve_joint_bdu_fcas_lp,
)
from solar_bidding.sdp_adp import (
    CoOptDynamicsForecaster,
    build_diurnal_mpc_forecast,
    compute_diurnal_stats,
    extract_coopt_features,
    solve_hindsight_dp_targets,
    solve_stationary_diurnal_sdp,
    train_neural_adp_critic,
)
from run_joint_coopt_study import ALL_EVENTS, SA1_UNSEEN, TRAIN_CSV, paired_bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/v50_coopt"
SITE_DATA = ROOT / "website/v50_coopt.json"
VERIF_JSON = ROOT / "website/downloads/v50_coopt_verification.json"


def _eval_no_vphi_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Learned-MPC without V_phi (linear median terminal mark) on 1 event."""
    df = pd.read_csv(ROOT / task["rel_path"])
    arr = load_market_arrays(df)
    plant: CoOptPlant = task["plant"]
    start_idx = 288
    end_idx = len(arr["rrp"])
    acts = generate_activations(end_idx, seed=1000 + task["event_idx"], plant=plant)
    fc = task["fc_preds"]
    term_mark = task["term_mark"]

    def lmpc_nov_pol(t: int, e: float) -> CoOptAction:
        h_rem = min(12, end_idx - t)
        return solve_horizon_joint_milp(
            e_t=e,
            rrp_traj=fc["rrp_h"][t, :h_rem],
            fcas_traj=fc["fcas_h"][t, :h_rem, :],
            solar_traj=fc["solar_h"][t, :h_rem],
            plant=plant,
            terminal_price_aud_mwh=term_mark,
            time_limit_s=0.4,
        )["action"]

    res = run_coopt_episode(
        arr, lmpc_nov_pol, acts, plant=plant, start_idx=start_idx, end_idx=end_idx,
        terminal_mark_aud_mwh=term_mark, record_trajectory=False,
    )
    res["event"] = task["eid"]
    res["region"] = task["region"]
    res["label"] = task["label"]
    return res


def _fit_forecaster_multiepisode(
    ep_data: list[dict[str, Any]], val_cutoff_ts: str, random_state: int = 42
) -> CoOptDynamicsForecaster:
    """Fit CoOptDynamicsForecaster across multiple independent pre-2026 SA1 episodes
    without leaking targets across episode boundaries or duplicating timestamps."""
    fc = CoOptDynamicsForecaster(random_state=random_state)

    # Collect unique-timestamp (row, targets) per anchor h from episode slices < val_cutoff_ts
    X_clf_parts, sp_parts, ng_parts = [], [], []
    seen_clf: set[str] = set()
    for ep in ep_data:
        arr = ep["arr"]
        X = ep["X"]
        ts = arr["timestamps"]
        for t in range(288, len(ts)):
            tss = str(ts[t])
            if tss >= val_cutoff_ts or tss in seen_clf:
                continue
            seen_clf.add(tss)
            X_clf_parts.append(X[t])
            sp_parts.append(1 if arr["rrp"][t] >= 300.0 else 0)
            ng_parts.append(1 if arr["rrp"][t] < 0.0 else 0)
    fc.spike_clf.fit(np.asarray(X_clf_parts), np.asarray(sp_parts))
    fc.neg_clf.fit(np.asarray(X_clf_parts), np.asarray(ng_parts))

    for k in fc.fcas_models:
        fc.fcas_models[k].clear()
    fc.solar_models.clear()
    fc.rrp_models.clear()

    for h in fc.HORIZON_ANCHORS:
        Xh_l, yr_l, ys_l = [], [], []
        yf_l = {k: [] for k in ("p_r6", "p_l6", "p_rreg", "p_lreg")}
        seen_h: set[str] = set()
        for ep in ep_data:
            arr = ep["arr"]
            X = ep["X"]
            ts = arr["timestamps"]
            for t in range(288, len(ts) - h):
                t_tgt = t + h
                tss = str(ts[t_tgt])
                if tss >= val_cutoff_ts or tss in seen_h:
                    continue
                seen_h.add(tss)
                Xh_l.append(X[t])
                yr_l.append(np.arcsinh(arr["rrp"][t_tgt] / 50.0))
                ys_l.append(np.clip(arr["solar_mw"][t_tgt], 0.0, 20.0))
                for k in yf_l:
                    yf_l[k].append(np.log1p(np.clip(arr[k][t_tgt], 0.0, 5000.0)))
        Xh = np.asarray(Xh_l)
        m_rrp = HistGradientBoostingRegressor(
            loss="absolute_error", max_depth=4, max_iter=120, learning_rate=0.06,
            random_state=random_state + h,
        ).fit(Xh, np.asarray(yr_l))
        fc.rrp_models.append(m_rrp)

        m_sol = HistGradientBoostingRegressor(
            max_depth=4, max_iter=100, learning_rate=0.06, random_state=random_state + 20 + h,
        ).fit(Xh, np.asarray(ys_l))
        fc.solar_models.append(m_sol)

        for k_idx, k in enumerate(("p_r6", "p_l6", "p_rreg", "p_lreg")):
            m_f = HistGradientBoostingRegressor(
                max_depth=4, max_iter=100, learning_rate=0.06,
                random_state=random_state + 40 + 10 * k_idx + h,
            ).fit(Xh, np.asarray(yf_l[k]))
            fc.fcas_models[k].append(m_f)

    return fc


def _eval_sa1_adapted_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all SA1-adapted controllers on one unseen 2026 SA1 test week."""
    eid = task["eid"]
    df = pd.read_csv(ROOT / task["rel_path"])
    arr = load_market_arrays(df)
    plant: CoOptPlant = task["plant"]
    term_mark: float = task["term_mark"]
    e_grid: np.ndarray = task["e_grid"]
    sdp_slopes_tod: np.ndarray = task["sdp_slopes_tod"]
    sa1_stats: dict[str, Any] = task["sa1_stats"]
    fc: dict[str, np.ndarray] = task["fc_preds"]
    slopes_seeds: dict[int, np.ndarray] = task["critic_slopes_seeds"]
    term_aligned_seeds: dict[int, np.ndarray] = task["critic_term_aligned_seeds"]
    beta_cvar: float = task["beta_cvar"]

    start_idx = 288
    end_idx = len(arr["rrp"])
    acts = generate_activations(end_idx, seed=1000 + task["event_idx"], plant=plant)

    def pers_fcas_solar(t: int) -> tuple[tuple[float, float, float, float], float]:
        i = max(0, t - 1)
        f4 = (
            max(0.0, float(arr["p_r6"][i])),
            max(0.0, float(arr["p_l6"][i])),
            max(0.0, float(arr["p_rreg"][i])),
            max(0.0, float(arr["p_lreg"][i])),
        )
        return f4, float(np.clip(arr["solar_mw"][i], 0.0, plant.p_solar_max))

    out: dict[str, dict[str, Any]] = {}

    # SA1 Adapted Stationary SDP
    out["sa1_adapted_sdp"] = run_coopt_episode(
        arr,
        lambda t, e: solve_joint_bdu_fcas_lp(
            e, *extract_causal_energy_scenarios(arr["rrp"], t, window=48),
            *pers_fcas_solar(t), value_knots_e=e_grid,
            value_slopes=sdp_slopes_tod[int(arr["tod"][t]) % 288],
            plant=plant, beta_cvar=beta_cvar,
        ),
        acts, plant=plant, start_idx=start_idx, end_idx=end_idx, terminal_mark_aud_mwh=term_mark,
    )

    # SA1 Adapted Rolling MILP MPC (H=36 with SA1 diurnal stats)
    out["sa1_adapted_mpc_milp"] = run_coopt_episode(
        arr,
        lambda t, e: solve_horizon_joint_milp(
            e, *build_diurnal_mpc_forecast(arr, sa1_stats, t, horizon=min(36, end_idx - t)),
            plant=plant, terminal_price_aud_mwh=term_mark, time_limit_s=0.45,
        )["action"],
        acts, plant=plant, start_idx=start_idx, end_idx=end_idx, terminal_mark_aud_mwh=term_mark,
    )

    # SA1 Adapted Learned-MPC (no V_phi)
    out["sa1_adapted_learned_mpc_no_vphi"] = run_coopt_episode(
        arr,
        lambda t, e: solve_horizon_joint_milp(
            e, fc["rrp_h"][t, :min(12, end_idx - t)],
            fc["fcas_h"][t, :min(12, end_idx - t), :],
            fc["solar_h"][t, :min(12, end_idx - t)],
            plant=plant, terminal_price_aud_mwh=term_mark, time_limit_s=0.4,
        )["action"],
        acts, plant=plant, start_idx=start_idx, end_idx=end_idx, terminal_mark_aud_mwh=term_mark,
    )

    # 3-seed SA1 Adapted Neural-ADP and SA1 Adapted Learned-MPC + V_phi
    seeds = sorted(slopes_seeds.keys())
    nadp_runs, lmpc_runs = [], []
    for s in seeds:
        smat = slopes_seeds[s]
        tmat = term_aligned_seeds[s]
        nadp_runs.append(
            run_coopt_episode(
                arr,
                lambda t, e, m=smat: solve_joint_bdu_fcas_lp(
                    e, *extract_causal_energy_scenarios(arr["rrp"], t, window=48),
                    *pers_fcas_solar(t), value_knots_e=e_grid, value_slopes=m[t],
                    plant=plant, beta_cvar=beta_cvar,
                ),
                acts, plant=plant, start_idx=start_idx, end_idx=end_idx, terminal_mark_aud_mwh=term_mark,
            )
        )
        lmpc_runs.append(
            run_coopt_episode(
                arr,
                lambda t, e, m=tmat: solve_horizon_joint_milp(
                    e, fc["rrp_h"][t, :min(12, end_idx - t)],
                    fc["fcas_h"][t, :min(12, end_idx - t), :],
                    fc["solar_h"][t, :min(12, end_idx - t)],
                    plant=plant, terminal_knots_e=e_grid,
                    terminal_slopes=m[t],
                    time_limit_s=0.4,
                )["action"],
                acts, plant=plant, start_idx=start_idx, end_idx=end_idx, terminal_mark_aud_mwh=term_mark,
            )
        )

    for key, runs in (("sa1_adapted_neural_adp", nadp_runs), ("sa1_adapted_learned_mpc_vphi", lmpc_runs)):
        m = dict(runs[0])
        for fk, fv in runs[0].items():
            if isinstance(fv, (int, float)) and fk not in ("n_steps", "e_init_mwh", "terminal_mark_aud_mwh", "n_violations"):
                m[fk] = float(np.mean([r[fk] for r in runs]))
        m["n_violations"] = int(max(r["n_violations"] for r in runs))
        m["seed_inc"] = [float(r["incremental_over_passive_aud"]) for r in runs]
        out[key] = m

    return {"event": eid, "label": task["label"], "policies": out}


def main() -> None:
    t0 = time.perf_counter()
    plant = CoOptPlant()
    beta_cvar = 0.10
    gamma = 0.9965

    summary_path = OUT_DIR / "v50_coopt_summary.json"
    summary_data = json.loads(summary_path.read_text())
    events = summary_data["events"]

    # ------------------------------------------------------------------
    # Experiment 1: Forecast Gain vs V_phi Gain on NSW1-trained pipeline
    # ------------------------------------------------------------------
    print("[Exp 1/2] Running Forecast vs V_phi ablation (`learned_mpc_no_vphi`) across 15 unseen weeks...", flush=True)
    df_tr = pd.read_csv(TRAIN_CSV)
    arr_tr = load_market_arrays(df_tr)
    term_mark = float(np.median(arr_tr["rrp"]))  # 76.72 AUD/MWh
    X_tr_all = extract_coopt_features(arr_tr)
    split_idx = int(0.85 * len(arr_tr["rrp"]))
    forecaster_nsw = CoOptDynamicsForecaster(random_state=42)
    forecaster_nsw.fit(X_tr_all, arr_tr, start=288, end=split_idx)

    tasks_e1 = []
    for idx, (eid, rel, lbl, reg) in enumerate(ALL_EVENTS):
        arr_ev = load_market_arrays(pd.read_csv(ROOT / rel))
        X_ev = extract_coopt_features(arr_ev)
        tasks_e1.append({
            "eid": eid, "rel_path": rel, "label": lbl, "region": reg,
            "plant": plant, "term_mark": term_mark, "event_idx": idx,
            "fc_preds": forecaster_nsw.predict_episode_arrays(X_ev, horizon=12),
        })

    max_workers = min(15, max(1, (os.cpu_count() or 4) - 2))
    mp_ctx = multiprocessing.get_context("spawn")
    e1_map: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as pool:
        for res in pool.map(_eval_no_vphi_worker, tasks_e1):
            e1_map[res["event"]] = res

    # Attach learned_mpc_no_vphi cleanly and compute exact paired decomposition
    ev_by_id = {e["event"]: e for e in events}
    for eid, res in e1_map.items():
        ev_by_id[eid]["policies"]["learned_mpc_no_vphi"] = {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in res.items() if k != "trajectory"
        }

    exp1_summary: dict[str, Any] = {}
    for scope_name, sub in (
        ("all15", events),
        ("nsw1_7", [e for e in events if e["region"] == "nsw1"]),
        ("sa1_8", [e for e in events if e["region"] == "sa1"]),
    ):
        mpc_b = np.array([e["policies"]["mpc_milp"]["incremental_over_passive_aud"] for e in sub])
        nov = np.array([e["policies"]["learned_mpc_no_vphi"]["incremental_over_passive_aud"] for e in sub])
        lmpc = np.array([e["policies"]["learned_mpc_vphi"]["incremental_over_passive_aud"] for e in sub])
        ora = sum(e["policies"]["oracle_milp"]["incremental_over_passive_aud"] for e in sub)
        f_gain = nov - mpc_b
        v_gain = lmpc - nov
        tot_gain = lmpc - mpc_b
        exp1_summary[scope_name] = {
            "mpc_milp_mean_inc_aud": round(float(mpc_b.mean()), 2),
            "learned_mpc_no_vphi_mean_inc_aud": round(float(nov.mean()), 2),
            "learned_mpc_no_vphi_pct_oracle": round(float(100.0 * nov.sum() / ora), 2),
            "learned_mpc_vphi_mean_inc_aud": round(float(lmpc.mean()), 2),
            "learned_mpc_vphi_pct_oracle": round(float(100.0 * lmpc.sum() / ora), 2),
            "forecast_gain_over_mpc": {
                "mean_aud": round(float(f_gain.mean()), 2),
                "wins": int((f_gain > 0).sum()), "n": int(len(sub)),
                "ci95": paired_bootstrap_ci(f_gain),
            },
            "vphi_gain_over_no_vphi": {
                "mean_aud": round(float(v_gain.mean()), 2),
                "wins": int((v_gain > 0).sum()), "n": int(len(sub)),
                "ci95": paired_bootstrap_ci(v_gain),
            },
            "total_gain_over_mpc": {
                "mean_aud": round(float(tot_gain.mean()), 2),
                "wins": int((tot_gain > 0).sum()), "n": int(len(sub)),
                "ci95": paired_bootstrap_ci(tot_gain),
            },
            "total_violations": int(sum(e["policies"]["learned_mpc_no_vphi"]["n_violations"] for e in sub)),
        }
        print(
            f"    {scope_name:7s}: MPC={mpc_b.mean():8,.0f} | L-MPC(no V)={nov.mean():8,.0f} "
            f"(+{f_gain.mean():,.0f}, {int((f_gain>0).sum())}/{len(sub)}) | "
            f"L-MPC+V={lmpc.mean():8,.0f} (+{v_gain.mean():,.0f} from Vφ, {int((v_gain>0).sum())}/{len(sub)}) | viol={exp1_summary[scope_name]['total_violations']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Experiment 2: Controlled SA1 Regional Adaptation (strictly pre-2026)
    # ------------------------------------------------------------------
    print("[Exp 2/2] Training SA1-adapted models on 9 pre-2026 SA1 weeks (2024-02..2025-06)...", flush=True)
    sa1_val_paths = sorted((ROOT / "data/expanded").glob("sa1_val_*/market.csv"))
    assert len(sa1_val_paths) == 9
    sa1_eps = []
    # Build deduplicated SA1 rows & per-episode backward DP targets
    dedup_rows = []
    seen_ts: set[str] = set()
    all_raw_sa1_rrp = []
    for p in sa1_val_paths:
        arr_ep = load_market_arrays(pd.read_csv(p))
        all_raw_sa1_rrp.append(arr_ep["rrp"])
    sa1_term_mark = float(np.median(np.concatenate(all_raw_sa1_rrp)))

    for p in sa1_val_paths:
        arr_ep = load_market_arrays(pd.read_csv(p))
        X_ep = extract_coopt_features(arr_ep)
        dp_ep = solve_hindsight_dp_targets(
            arr_ep, plant=plant, n_grid=21, n_actions=21, gamma=gamma,
            terminal_mark_aud_mwh=sa1_term_mark,
        )
        sa1_eps.append({"name": p.parent.name, "arr": arr_ep, "X": X_ep, "dp": dp_ep})
        ts = arr_ep["timestamps"]
        for t in range(288, len(ts)):
            tss = str(ts[t])
            if tss in seen_ts:
                continue
            seen_ts.add(tss)
            dedup_rows.append((
                tss, X_ep[t], dp_ep["slopes"][t], int(arr_ep["tod"][t]),
                float(arr_ep["rrp"][t]), float(arr_ep["p_r6"][t]), float(arr_ep["p_l6"][t]),
                float(arr_ep["p_rreg"][t]), float(arr_ep["p_lreg"][t]), float(arr_ep["solar_mw"][t]),
            ))
    dedup_rows.sort(key=lambda r: r[0])
    n_tot = len(dedup_rows)
    n_split = int(0.85 * n_tot)
    val_cutoff_ts = dedup_rows[n_split][0]
    print(f"    SA1 pre-2026 deduplicated rows: {n_tot} (train={n_split}, val={n_tot-n_split}, cutoff={val_cutoff_ts[:10]}, SA1 med={sa1_term_mark:.2f})", flush=True)

    tr_rows = dedup_rows[:n_split]
    va_rows = dedup_rows[n_split:]
    sa1_train_arr = {
        "tod": np.array([r[3] for r in tr_rows], dtype=np.int32),
        "rrp": np.array([r[4] for r in tr_rows], dtype=float),
        "p_r6": np.array([r[5] for r in tr_rows], dtype=float),
        "p_l6": np.array([r[6] for r in tr_rows], dtype=float),
        "p_rreg": np.array([r[7] for r in tr_rows], dtype=float),
        "p_lreg": np.array([r[8] for r in tr_rows], dtype=float),
        "solar_mw": np.array([r[9] for r in tr_rows], dtype=float),
    }
    sa1_stats = compute_diurnal_stats(sa1_train_arr)
    sa1_sdp = solve_stationary_diurnal_sdp(
        sa1_train_arr, plant=plant, n_grid=21, n_actions=21, n_scen_per_tod=24, gamma=gamma, n_iters=100,
    )
    e_grid = sa1_sdp.e_grid
    fc_sa1 = _fit_forecaster_multiepisode(sa1_eps, val_cutoff_ts=val_cutoff_ts, random_state=42)

    X_tr_s = np.asarray([r[1] for r in tr_rows], dtype=np.float32)
    y_tr_s = np.asarray([r[2] for r in tr_rows], dtype=np.float32)
    tod_tr_s = np.asarray([r[3] for r in tr_rows], dtype=np.int32)
    X_va_s = np.asarray([r[1] for r in va_rows], dtype=np.float32)
    y_va_s = np.asarray([r[2] for r in va_rows], dtype=np.float32)
    tod_va_s = np.asarray([r[3] for r in va_rows], dtype=np.int32)

    sa1_critics = {}
    for s in (42, 43, 44):
        c_sa1, hist_s = train_neural_adp_critic(
            X_train=X_tr_s, y_slopes_train=y_tr_s, X_val=X_va_s, y_slopes_val=y_va_s,
            e_grid=e_grid, base_slopes_by_tod=sa1_sdp.slopes_by_tod,
            tod_train=tod_tr_s, tod_val=tod_va_s, seed=s, epochs=35, batch_size=256,
        )
        sa1_critics[s] = c_sa1
        print(f"    SA1 Seed {s}: best val Huber loss = {min(hist_s['val_loss']):.2f}", flush=True)

    # Evaluate on the 8 strictly unseen 2026 SA1 test weeks (same activation seeds & term_mark 76.72!)
    sa1_tasks = []
    for k_i, (eid, rel, lbl) in enumerate(SA1_UNSEEN):
        event_idx = 7 + k_i  # matches ALL_EVENTS index cleanly!
        arr_ev = load_market_arrays(pd.read_csv(ROOT / rel))
        X_ev = extract_coopt_features(arr_ev)
        h_rem_vec = np.minimum(12, len(arr_ev["tod"]) - np.arange(len(arr_ev["tod"])))
        sa1_tasks.append({
            "eid": eid, "rel_path": rel, "label": lbl, "event_idx": event_idx,
            "plant": plant, "term_mark": term_mark, "e_grid": e_grid,
            "sdp_slopes_tod": sa1_sdp.slopes_by_tod, "sa1_stats": sa1_stats,
            "fc_preds": fc_sa1.predict_episode_arrays(X_ev, horizon=12),
            "critic_slopes_seeds": {s: sa1_critics[s].predict_batch(X_ev, tod_arr=arr_ev["tod"]) for s in (42, 43, 44)},
            "critic_term_aligned_seeds": {
                s: sa1_critics[s].predict_batch_at_tod(X_ev, target_tod=(arr_ev["tod"] + h_rem_vec) % 288)
                for s in (42, 43, 44)
            },
            "beta_cvar": beta_cvar,
        })

    sa1_res_map: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as pool:
        for r in pool.map(_eval_sa1_adapted_worker, sa1_tasks):
            sa1_res_map[r["event"]] = r

    sa1_events_sub = [e for e in events if e["region"] == "sa1"]
    for eid, r in sa1_res_map.items():
        for pk, pv in r["policies"].items():
            ev_by_id[eid]["policies"][pk] = {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in pv.items() if k != "trajectory"
            }

    sa1_keys = (
        "sa1_adapted_sdp",
        "sa1_adapted_neural_adp",
        "sa1_adapted_mpc_milp",
        "sa1_adapted_learned_mpc_no_vphi",
        "sa1_adapted_learned_mpc_vphi",
    )
    exp2_summary: dict[str, Any] = {
        "train_files": len(sa1_val_paths),
        "dedup_pre2026_intervals": n_tot,
        "train_intervals": n_split,
        "val_intervals": n_tot - n_split,
        "zero_shot_sa1_8": {},
        "adapted_sa1_8": {},
        "contrasts": {},
    }
    ora_sa1_sum = sum(e["policies"]["oracle_milp"]["incremental_over_passive_aud"] for e in sa1_events_sub)
    for k in ("myopic_coopt", "stationary_sdp", "neural_adp", "mpc_milp", "learned_mpc_vphi"):
        vals = np.array([e["policies"][k]["incremental_over_passive_aud"] for e in sa1_events_sub])
        exp2_summary["zero_shot_sa1_8"][k] = {
            "mean_inc_aud": round(float(vals.mean()), 2),
            "pct_oracle_inc": round(float(100.0 * vals.sum() / ora_sa1_sum), 2),
        }
    for k in sa1_keys:
        vals = np.array([e["policies"][k]["incremental_over_passive_aud"] for e in sa1_events_sub])
        fcas_v = np.array([e["policies"][k]["fcas_rev_aud"] for e in sa1_events_sub])
        viols = int(sum(e["policies"][k]["n_violations"] for e in sa1_events_sub))
        exp2_summary["adapted_sa1_8"][k] = {
            "mean_inc_aud": round(float(vals.mean()), 2),
            "total_inc_aud": round(float(vals.sum()), 2),
            "pct_oracle_inc": round(float(100.0 * vals.sum() / ora_sa1_sum), 2),
            "mean_fcas_aud": round(float(fcas_v.mean()), 2),
            "total_violations": viols,
        }
        print(
            f"    SA1 Adapted {k:32s}: mean_inc={vals.mean():9,.1f} ({100.0*vals.sum()/ora_sa1_sum:5.1f}% Ora) | viol={viols}",
            flush=True,
        )

    zs_lmpc = np.array([e["policies"]["learned_mpc_vphi"]["incremental_over_passive_aud"] for e in sa1_events_sub])
    ad_lmpc = np.array([e["policies"]["sa1_adapted_learned_mpc_vphi"]["incremental_over_passive_aud"] for e in sa1_events_sub])
    zs_nadp = np.array([e["policies"]["neural_adp"]["incremental_over_passive_aud"] for e in sa1_events_sub])
    ad_nadp = np.array([e["policies"]["sa1_adapted_neural_adp"]["incremental_over_passive_aud"] for e in sa1_events_sub])
    base_mpc = np.array([e["policies"]["mpc_milp"]["incremental_over_passive_aud"] for e in sa1_events_sub])
    ad_sdp = np.array([e["policies"]["sa1_adapted_sdp"]["incremental_over_passive_aud"] for e in sa1_events_sub])

    for cname, arr_d in (
        ("sa1_adapted_lmpc_vs_zero_shot_lmpc", ad_lmpc - zs_lmpc),
        ("sa1_adapted_nadp_vs_zero_shot_nadp", ad_nadp - zs_nadp),
        ("sa1_adapted_lmpc_vs_rolling_mpc", ad_lmpc - base_mpc),
        ("sa1_adapted_nadp_vs_adapted_sdp", ad_nadp - ad_sdp),
    ):
        exp2_summary["contrasts"][cname] = {
            "mean_diff_aud": round(float(arr_d.mean()), 2),
            "wins": int((arr_d > 0).sum()),
            "n": int(len(arr_d)),
            "ci95": paired_bootstrap_ci(arr_d),
        }
        print(f"    Contrast {cname:35s}: {arr_d.mean():+8,.1f} ({int((arr_d>0).sum())}/{len(arr_d)} wins) CI={paired_bootstrap_ci(arr_d)}", flush=True)

    ablations = {
        "schema": 1,
        "release": "V50.1",
        "forecast_vs_vphi": exp1_summary,
        "sa1_regional_adaptation": exp2_summary,
    }
    (OUT_DIR / "v50_ablations.json").write_text(json.dumps(ablations, indent=2) + "\n")

    summary_data["release"] = "V50.1"
    summary_data["ablations"] = ablations
    summary_path.write_text(json.dumps(summary_data, indent=2))

    site_data = json.loads(SITE_DATA.read_text())
    site_data["release"] = "V50.1"
    site_data["events"] = events
    site_data["ablations"] = ablations
    SITE_DATA.write_text(json.dumps(site_data))

    verif = json.loads(VERIF_JSON.read_text())
    verif["release"] = "V50.1"
    verif["ablations"] = ablations
    VERIF_JSON.write_text(json.dumps(verif, indent=2) + "\n")
    print(f"All V50.1 ablations completed in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
