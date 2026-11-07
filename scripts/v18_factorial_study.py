"""V18 controlled 2x2x2 factorial: decision gradient, co-state cap, backbone.

The V17 three-way comparison changed several mechanisms at once.  This study
holds the training data, continuation target, optimizer, epochs, and seeds
fixed, and independently toggles:

  D: differentiable decision gradient (on/off)
  C: hand-designed co-state cap in the continuation surrogate (on/off)
  B: detached backbone for the scalar level calibration (on/off)

The scalar TD target is fixed to the full target-critic continuation in every
cell, so the cap only affects the decision gradient, as the audit requests.
Cells with D=off and C=on/off are implementation-equivalent and serve as a
determinism check.
"""

from __future__ import annotations

import itertools
import json
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from solar_bidding.dab_net import extract_causal_features
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.differentiable_hypograph_lp import (
    DifferentiableHypographLPLayer,
    get_kkt_failure_count,
)
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import DEFAULT_P_C_GRID, DEFAULT_P_D_GRID

from train_differentiable_hypograph_critic import (
    compute_24h_diurnal_costate_at_E,
    compute_24h_diurnal_costate_knots,
    forward_detached_backbone,
    load_training_data,
)
from v18_evaluation_core import ROOT, V17_TWO_WEEK_REGIMES, evaluate_jobs

OUT = ROOT / "reports/v18_validation/factorial"
SEEDS = [42, 43, 44, 45, 46]
CELLS = list(itertools.product([0, 1], [0, 1], [0, 1]))  # D, C, B


def cell_name(decision: int, cap: int, backbone: int) -> str:
    return f"D{decision}_C{cap}_B{backbone}"


def train_cell(
    *,
    train_frame: pd.DataFrame,
    all_feats: np.ndarray,
    all_prices: np.ndarray,
    battery: Battery,
    device: torch.device,
    decision_gradient: bool,
    capped_continuation: bool,
    detached_backbone: bool,
    costate_supervision: bool,
    seed: int,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    num_scenarios: int = 32,
) -> Tuple[ConcaveValueCritic, Dict[str, torch.Tensor], pd.DataFrame, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
    initial_state = {k: v.detach().clone() for k, v in critic.state_dict().items()}

    target_critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
    target_critic.load_state_dict(critic.state_dict())
    for parameter in target_critic.parameters():
        parameter.requires_grad = False

    optimizer = optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    layer = DifferentiableHypographLPLayer(
        candidate_prices_d=tuple(DEFAULT_P_D_GRID),
        candidate_prices_c=tuple(DEFAULT_P_C_GRID),
        capacity_mwh=battery.capacity_mwh,
        dt_hours=5.0 / 60.0,
        eta_d=battery.eta_discharge,
        eta_c=battery.eta_charge,
        degradation_cost=battery.degradation_aud_mwh,
        cvar_beta=0.05,
        cvar_alpha=0.20,
        reg_eps=1e-3,
        reg_dollar=1e-8,
        kkt_delta=1e-10,
        enforce_slice_limits=False,
        qp_solver="auto",
        kkt_tol=1e-6,
        on_kkt_failure="error",
    )

    knots_fractions = [0.05, 0.25, 0.50, 0.75, 0.95]
    u_knots = np.array(knots_fractions, dtype=np.float32)
    E_knots = torch.tensor(
        [fraction * battery.capacity_mwh for fraction in knots_fractions],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(-1)
    K = len(E_knots)

    valid_range = np.arange(48, len(train_frame) - 2)
    gamma = 0.995
    dt_hours = 5.0 / 60.0
    eta_d = battery.eta_discharge
    eta_c = battery.eta_charge
    deg = battery.degradation_aud_mwh
    history = []
    t_start = time.time()
    kkt_failures_before = get_kkt_failure_count()

    for epoch in range(1, epochs + 1):
        critic.train()
        batch_indices = np.random.choice(valid_range, size=batch_size, replace=False)
        totals = dict(
            loss=0.0,
            decision=0.0,
            level=0.0,
            costate=0.0,
            grad_norm=0.0,
            active_cuts=0.0,
            decision_grad_norm=0.0,
            level_grad_norm=0.0,
            rank_deficiency=0.0,
        )
        optimizer.zero_grad()

        for idx in batch_indices:
            feat_t = torch.tensor(
                all_feats[idx, 1:], dtype=torch.float32, device=device
            ).unsqueeze(0)
            feat_next = torch.tensor(
                all_feats[idx + 1, 1:], dtype=torch.float32, device=device
            ).unsqueeze(0)
            actual_p = float(all_prices[idx])
            scenarios = torch.tensor(
                all_prices[idx - num_scenarios : idx], dtype=torch.float32, device=device
            )
            E_init_val = float(np.random.uniform(5.5, battery.capacity_mwh - 2.5))
            E_init = torch.tensor(
                [E_init_val], dtype=torch.float32, device=device, requires_grad=True
            )
            P_avail_d = torch.tensor([battery.power_mw], dtype=torch.float32, device=device)
            P_avail_c = torch.tensor([battery.power_mw], dtype=torch.float32, device=device)

            ctx_rep = feat_t.repeat(K, 1)
            V_k, lam_k = critic(ctx_rep, E_knots)
            slopes = lam_k.squeeze(-1)
            intercepts = (V_k - lam_k * E_knots).squeeze(-1)

            qd_opt, qc_opt, z_opt = layer(
                slopes,
                intercepts,
                E_init,
                P_avail_d,
                scenarios,
                p_avail_c=P_avail_c,
            )

            d_cleared = qd_opt.sum() * 0.0
            for band_index, price_band in enumerate(layer.candidate_prices_d):
                if actual_p >= float(price_band.item()):
                    d_cleared = d_cleared + qd_opt[band_index]
            c_cleared = qc_opt.sum() * 0.0
            for band_index, price_band in enumerate(layer.candidate_prices_c):
                if actual_p <= float(price_band.item()):
                    c_cleared = c_cleared + qc_opt[band_index]

            cash_flow = (
                (actual_p - deg) * d_cleared + (-actual_p - deg) * c_cleared
            ) * dt_hours
            delta_e = (eta_c * c_cleared - d_cleared / eta_d) * dt_hours
            E_next = torch.clamp(E_init + delta_e, min=0.0, max=battery.capacity_mwh)

            V_next, lam_next = target_critic(feat_next, E_next.unsqueeze(-1))
            # Fixed full-continuation target for every cell.
            td_target = (cash_flow + gamma * V_next.squeeze(-1)).detach()

            if decision_gradient:
                if capped_continuation:
                    lam_bell_e = compute_24h_diurnal_costate_at_E(
                        all_prices,
                        int(idx),
                        float(E_next.item()),
                        battery.capacity_mwh,
                        eta_d,
                        eta_c,
                        deg,
                    )
                    lam_cont_eff = min(float(lam_next.item()), lam_bell_e + 10.0)
                    V_cont = V_next.squeeze(-1).detach() + lam_cont_eff * (
                        E_next - E_init.detach()
                    )
                else:
                    V_cont = V_next.squeeze(-1)
                loss_decision = -(cash_flow + gamma * V_cont) / 100.0
            else:
                loss_decision = (-(cash_flow + gamma * V_next.squeeze(-1)) / 100.0).detach()

            if detached_backbone:
                v_det, _, v_base_det = forward_detached_backbone(
                    critic, feat_t, E_init.unsqueeze(-1)
                )
                v_level_pred = v_base_det + (v_det - v_base_det).detach()
            else:
                V_curr, _ = critic(feat_t, E_init.unsqueeze(-1))
                v_base_curr = critic.v_base_head(critic.backbone(feat_t)) * 100.0
                v_level_pred = v_base_curr + (V_curr - v_base_curr).detach()
            loss_level = 0.5 * ((v_level_pred.squeeze(-1) - td_target) / 1000.0) ** 2

            loss_costate = torch.zeros((), dtype=torch.float32, device=device)
            if costate_supervision:
                with torch.no_grad():
                    _, lam_next_k = target_critic(feat_next.repeat(K, 1), E_knots)
                lam_env = compute_24h_diurnal_costate_knots(
                    all_prices, int(idx), u_knots, eta_d, eta_c, deg, device
                )
                lam_bell_target = 0.65 * lam_env + 0.35 * (gamma * lam_next_k.squeeze(-1))
                loss_costate = 0.5 * torch.mean(((slopes - lam_bell_target) / 100.0) ** 2)

            loss_sample = (loss_decision + loss_level + 0.5 * loss_costate) / float(batch_size)
            loss_sample.backward()

            totals["loss"] += float(loss_sample.item() * batch_size)
            totals["decision"] += float(loss_decision.item())
            totals["level"] += float(loss_level.item())
            totals["costate"] += float(loss_costate.item())
            totals["active_cuts"] += float(layer.last_active_cuts_frac)
            totals["rank_deficiency"] += float(
                layer.last_diagnostics.get("rank_deficiency", 0)
            )

        gnorm = float(nn.utils.clip_grad_norm_(critic.parameters(), 5.0).item())
        optimizer.step()
        scheduler.step()
        tau = 0.1
        with torch.no_grad():
            for parameter, target_parameter in zip(
                critic.parameters(), target_critic.parameters()
            ):
                target_parameter.data.mul_(1.0 - tau).add_(parameter.data, alpha=tau)

        history.append(
            dict(
                epoch=epoch,
                loss=totals["loss"] / batch_size,
                decision_loss=totals["decision"] / batch_size,
                level_loss=totals["level"] / batch_size,
                costate_loss=totals["costate"] / batch_size,
                active_cuts_frac=totals["active_cuts"] / batch_size,
                mean_rank_deficiency=totals["rank_deficiency"] / batch_size,
                grad_norm=gnorm,
                elapsed_s=time.time() - t_start,
            )
        )

    kkt_failures = get_kkt_failure_count() - kkt_failures_before
    return critic, initial_state, pd.DataFrame(history), kkt_failures


def paired_effect(frame: pd.DataFrame, a: str, b: str, metric: str = "combined_incremental_aud") -> dict:
    left = frame[frame.cell == a].sort_values("seed")[metric].to_numpy()
    right = frame[frame.cell == b].sort_values("seed")[metric].to_numpy()
    diff = left - right
    n = len(diff)
    mean = float(np.mean(diff))
    std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        se = std / np.sqrt(n)
        # two-sided 95% t critical for n-1 degrees of freedom
        from scipy import stats

        crit = float(stats.t.ppf(0.975, n - 1))
    else:
        se = 0.0
        crit = 0.0
    return dict(
        contrast=f"{a} - {b}",
        n=n,
        mean=mean,
        std=std,
        ci95_low=mean - crit * se,
        ci95_high=mean + crit * se,
        positive_seeds=int((diff > 0).sum()),
        per_seed=diff.tolist(),
    )


def average_contrasts(wide: pd.DataFrame, contrasts: list[tuple[str, str]]) -> dict:
    """Paired-seed average of several cell contrasts."""
    per_seed = []
    for a, b in contrasts:
        left = wide[wide.cell == a].sort_values("seed")["combined_incremental_aud"].to_numpy()
        right = wide[wide.cell == b].sort_values("seed")["combined_incremental_aud"].to_numpy()
        per_seed.append(left - right)
    diff = np.mean(np.vstack(per_seed), axis=0)
    n = len(diff)
    mean = float(np.mean(diff))
    std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        from scipy import stats

        crit = float(stats.t.ppf(0.975, n - 1))
        se = std / np.sqrt(n)
    else:
        crit, se = 0.0, 0.0
    return dict(
        contrasts=[f"{a} - {b}" for a, b in contrasts],
        n=n,
        mean=mean,
        std=std,
        ci95_low=mean - crit * se,
        ci95_high=mean + crit * se,
        positive_seeds=int((diff > 0).sum()),
        per_seed=diff.tolist(),
    )


def main(workers: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    torch.set_num_threads(1)
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    train_frame = load_training_data()
    all_feats = np.stack(
        [extract_causal_features(train_frame, t) for t in range(len(train_frame))]
    )
    all_prices = train_frame.RRP.to_numpy(dtype=np.float32)

    checkpoint_dir = OUT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    curves = []
    jobs = []
    run_records = []

    for decision, cap, backbone in CELLS:
        cell = cell_name(decision, cap, backbone)
        for seed in SEEDS:
            checkpoint = checkpoint_dir / f"{cell}_seed_{seed}.pt"
            if checkpoint.exists():
                critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
                critic.load_state_dict(
                    torch.load(checkpoint, map_location=device, weights_only=False)
                )
                initial_state = None
                history = pd.DataFrame()
                kkt_failures = 0
            else:
                critic, initial_state, history, kkt_failures = train_cell(
                    train_frame=train_frame,
                    all_feats=all_feats,
                    all_prices=all_prices,
                    battery=battery,
                    device=device,
                    decision_gradient=bool(decision),
                    capped_continuation=bool(cap),
                    detached_backbone=bool(backbone),
                    costate_supervision=False,
                    seed=seed,
                )
                torch.save(critic.state_dict(), checkpoint)
            # The canonical initial checkpoints live in
            # reports/v18_validation/initialization/initial_checkpoints.
            # They are identical across cells for a given seed.
            if len(history):
                history["cell"] = cell
                history["decision_gradient"] = decision
                history["capped_continuation"] = cap
                history["detached_backbone"] = backbone
                history["seed"] = seed
                curves.append(history)
            run_records.append(
                dict(
                    cell=cell,
                    decision_gradient=decision,
                    capped_continuation=cap,
                    detached_backbone=backbone,
                    seed=seed,
                    kkt_failures=kkt_failures,
                )
            )
            for regime in V17_TWO_WEEK_REGIMES:
                jobs.append(
                    dict(
                        model="checkpoint",
                        path=str(checkpoint),
                        regime=regime,
                        cell=cell,
                        seed=seed,
                        decision_gradient=decision,
                        capped_continuation=cap,
                        detached_backbone=backbone,
                    )
                )
            print(f"trained/loaded {cell} seed {seed}", flush=True)

    pd.DataFrame(run_records).to_csv(OUT / "factorial_runs.csv", index=False)
    if curves:
        pd.concat(curves, ignore_index=True).to_csv(
            OUT / "factorial_training_curves.csv", index=False
        )

    frame = evaluate_jobs(jobs, workers=workers)
    frame["combined_incremental_aud"] = frame["incremental_battery_aud"]
    # Combine the two evaluated weeks per model/seed.
    wide = frame.pivot_table(
        index=["cell", "seed", "decision_gradient", "capped_continuation", "detached_backbone"],
        columns="regime",
        values=["net_val_aud", "incremental_battery_aud", "cycles_efc"],
        aggfunc="sum",
    )
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    wide["combined_incremental_aud"] = (
        wide["incremental_battery_aud_dec_2025"] + wide["incremental_battery_aud_jul_2025"]
    )
    wide["combined_net_aud"] = wide["net_val_aud_dec_2025"] + wide["net_val_aud_jul_2025"]
    wide["combined_cycles"] = wide["cycles_efc_dec_2025"] + wide["cycles_efc_jul_2025"]
    wide.to_csv(OUT / "factorial_benchmark.csv", index=False)
    frame.to_csv(OUT / "factorial_regime_rows.csv", index=False)

    cell_means = (
        wide.groupby(["cell", "decision_gradient", "capped_continuation", "detached_backbone"])
        .agg(
            mean_combined_incremental_aud=("combined_incremental_aud", "mean"),
            std_combined_incremental_aud=("combined_incremental_aud", "std"),
            mean_cycles=("combined_cycles", "mean"),
        )
        .reset_index()
    )
    cell_means.to_csv(OUT / "factorial_cell_means.csv", index=False)

    effects = {}
    effects["decision_main"] = average_contrasts(
        wide,
        [
            ("D1_C0_B0", "D0_C0_B0"),
            ("D1_C1_B0", "D0_C1_B0"),
            ("D1_C0_B1", "D0_C0_B1"),
            ("D1_C1_B1", "D0_C1_B1"),
        ],
    )
    effects["cap_main_at_D1"] = average_contrasts(
        wide, [("D1_C1_B0", "D1_C0_B0"), ("D1_C1_B1", "D1_C0_B1")]
    )
    effects["backbone_main_at_D1"] = average_contrasts(
        wide, [("D1_C0_B1", "D1_C0_B0"), ("D1_C1_B1", "D1_C1_B0")]
    )
    effects["backbone_at_D0"] = average_contrasts(
        wide, [("D0_C0_B1", "D0_C0_B0"), ("D0_C1_B1", "D0_C1_B0")]
    )
    effects["cap_at_D1_B0"] = paired_effect(wide, "D1_C1_B0", "D1_C0_B0")
    effects["cap_at_D1_B1"] = paired_effect(wide, "D1_C1_B1", "D1_C0_B1")
    effects["backbone_at_D1_C0"] = paired_effect(wide, "D1_C0_B1", "D1_C0_B0")
    effects["backbone_at_D1_C1"] = paired_effect(wide, "D1_C1_B1", "D1_C1_B0")
    effects["determinism_check"] = paired_effect(wide, "D0_C1_B0", "D0_C0_B0")
    effects["v17_C_minus_B"] = dict(note="See V17 report; different target protocol")

    summary = dict(
        cells=[cell_name(*cell) for cell in CELLS],
        seeds=SEEDS,
        n_models=len(run_records),
        total_kkt_failures=int(sum(r["kkt_failures"] for r in run_records)),
        cell_means=cell_means.to_dict("records"),
        effects=effects,
        protocol=dict(
            fixed_td_target="full target-critic continuation, detached",
            training_data="January + April 2025",
            evaluation="December 2025 + July 2025 V17 weeks",
            cap="min(target slope, 24h trailing price costate at E_next + 10)",
            costate_supervision=False,
        ),
    )
    (OUT / "factorial_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(workers=args.workers)
