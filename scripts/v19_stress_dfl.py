"""V19 stress-aware decision-focused training.

V18 showed that adding synthetic spike days to the training set is not enough:
the policy still enters the real October 2026 event with an empty battery.  The
single-step decision loss has no gradient at the energy boundary and does not
represent the opportunity cost of being empty when a spike arrives.

V19 adds two transparent stress signals:

1. a tail-weighted decision loss, which emphasizes cash flows in intervals
   above a spike threshold;
2. a soft pre-spike SOC reserve penalty, which penalizes ending an interval
   below a target SOC when a spike occurs in the next ``reserve_horizon``
   intervals.

Both are training-only.  Evaluation uses the exact market clearing and the
same QP policy as V18.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Tuple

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
from solar_bidding.stress import StressGenerator, stress_summary

from train_differentiable_hypograph_critic import (
    compute_24h_diurnal_costate_at_E,
    forward_detached_backbone,
    load_training_data,
)
from v18_evaluation_core import ROOT
from v19_evaluation import evaluate_stress_regime

OUT = ROOT / "reports/v19_stress_dfl"


def train_v19(
    train_frame: pd.DataFrame,
    all_feats: np.ndarray,
    all_prices: np.ndarray,
    battery: Battery,
    device: torch.device,
    *,
    seed: int,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    num_scenarios: int = 32,
    spike_weight: float = 0.0,
    spike_threshold: float = 1000.0,
    reserve_weight: float = 0.0,
    reserve_target_mwh: float = 6.0,
    reserve_horizon: int = 36,
    reserve_qp_mwh: float = 0.0,
    reserve_price_threshold: float = 5000.0,
    p_d_grid: tuple[float, ...] | None = None,
    level_loss: str = "mse",
    quantile_tau: float = 0.05,
    valid_range: np.ndarray | None = None,
) -> Tuple[ConcaveValueCritic, pd.DataFrame, int]:
    """V18 C1_B0 protocol with optional tail weighting and reserve penalty."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
    target = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(device)
    target.load_state_dict(critic.state_dict())
    for parameter in target.parameters():
        parameter.requires_grad = False

    optimizer = optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    layer = DifferentiableHypographLPLayer(
        candidate_prices_d=tuple(p_d_grid) if p_d_grid is not None else tuple(DEFAULT_P_D_GRID),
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
        reserve_mwh=reserve_qp_mwh,
        reserve_price_threshold=reserve_price_threshold,
    )

    knots = [0.05, 0.25, 0.50, 0.75, 0.95]
    E_knots = torch.tensor(
        [fraction * battery.capacity_mwh for fraction in knots],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(-1)
    K = len(E_knots)

    if valid_range is None:
        valid_range = np.arange(48, len(train_frame) - 2)
    gamma = 0.995
    dt_hours = 5.0 / 60.0
    eta_d = battery.eta_discharge
    eta_c = battery.eta_charge
    deg = battery.degradation_aud_mwh
    kkt_before = get_kkt_failure_count()
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        critic.train()
        batch_indices = np.random.choice(valid_range, size=batch_size, replace=False)
        totals = dict(
            loss=0.0,
            decision=0.0,
            level=0.0,
            reserve=0.0,
            tail_weight=0.0,
            pre_spike_fraction=0.0,
            grad_norm=0.0,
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
                all_prices[idx - num_scenarios : idx],
                dtype=torch.float32,
                device=device,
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
                slopes, intercepts, E_init, P_avail_d, scenarios, p_avail_c=P_avail_c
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

            V_next, lam_next = target(feat_next, E_next.unsqueeze(-1))
            td_target = (cash_flow + gamma * V_next.squeeze(-1)).detach()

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

            tail_weight = 1.0 + spike_weight * float(actual_p >= spike_threshold)
            loss_decision = -tail_weight * (cash_flow + gamma * V_cont) / 100.0

            v_det, _, v_base_det = forward_detached_backbone(
                critic, feat_t, E_init.unsqueeze(-1)
            )
            v_level_pred = v_base_det + (v_det - v_base_det).detach()
            error = (td_target - v_level_pred.squeeze(-1)) / 1000.0
            if level_loss == "pinball":
                loss_level = torch.where(
                    error >= 0,
                    quantile_tau * error,
                    (quantile_tau - 1.0) * error,
                ).mean()
            elif level_loss == "mse":
                loss_level = 0.5 * error**2
            else:
                raise ValueError(f"unknown level_loss: {level_loss}")

            future = all_prices[idx + 1 : min(len(all_prices), idx + 1 + reserve_horizon)]
            pre_spike = bool(len(future) and float(np.max(future)) >= spike_threshold)
            if pre_spike:
                shortfall = torch.relu(
                    torch.tensor(reserve_target_mwh, device=device) - E_next.squeeze(-1)
                )
                loss_reserve = (shortfall / battery.capacity_mwh) ** 2
            else:
                loss_reserve = torch.zeros((), device=device)

            loss_sample = (
                loss_decision + loss_level + reserve_weight * loss_reserve
            ) / float(batch_size)
            loss_sample.backward()

            totals["loss"] += float(loss_sample.item() * batch_size)
            totals["decision"] += float(loss_decision.item())
            totals["level"] += float(loss_level.item())
            totals["reserve"] += float(loss_reserve.item())
            totals["tail_weight"] += tail_weight
            totals["pre_spike_fraction"] += float(pre_spike)

        gnorm = float(nn.utils.clip_grad_norm_(critic.parameters(), 5.0).item())
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for parameter, target_parameter in zip(critic.parameters(), target.parameters()):
                target_parameter.data.mul_(1.0 - 0.1).add_(parameter.data, alpha=0.1)
        history.append(
            dict(
                epoch=epoch,
                loss=totals["loss"] / batch_size,
                decision_loss=totals["decision"] / batch_size,
                level_loss=totals["level"] / batch_size,
                reserve_loss=totals["reserve"] / batch_size,
                mean_tail_weight=totals["tail_weight"] / batch_size,
                pre_spike_fraction=totals["pre_spike_fraction"] / batch_size,
                grad_norm=gnorm,
                elapsed_s=time.time() - start_time,
            )
        )
    return critic, pd.DataFrame(history), get_kkt_failure_count() - kkt_before


V19_GRID = (85.0, 150.0, 350.0, 1500.0, 5000.0, 15000.0)

VARIANTS = {
    "stress_base": dict(
        spike_weight=0.0,
        reserve_weight=0.0,
        reserve_target_mwh=6.0,
        reserve_qp_mwh=0.0,
        p_d_grid=None,
    ),
    "qp_grid6": dict(
        spike_weight=0.0,
        reserve_weight=0.0,
        reserve_target_mwh=6.0,
        reserve_qp_mwh=0.0,
        p_d_grid=V19_GRID,
    ),
    "qp_reserve4": dict(
        spike_weight=0.0,
        reserve_weight=0.0,
        reserve_target_mwh=6.0,
        reserve_qp_mwh=4.0,
        p_d_grid=V19_GRID,
    ),
    "qp_reserve6": dict(
        spike_weight=0.0,
        reserve_weight=0.0,
        reserve_target_mwh=6.0,
        reserve_qp_mwh=6.0,
        p_d_grid=V19_GRID,
    ),
    "qp_reserve4_tail5": dict(
        spike_weight=5.0,
        reserve_weight=0.0,
        reserve_target_mwh=6.0,
        reserve_qp_mwh=4.0,
        p_d_grid=V19_GRID,
    ),
}


def main(seed: int = 42, epochs: int = 30, workers: int = 1) -> None:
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
    historical = load_training_data()
    generator = StressGenerator(historical)
    stress = generator.generate(
        56, seed=20261107, spike_probability=0.35, magnitude_scale=1.2
    )
    combined = pd.concat([historical, stress], ignore_index=True)
    feats = np.stack(
        [extract_causal_features(combined, t) for t in range(len(combined))]
    )
    prices = combined.RRP.to_numpy(dtype=np.float32)
    (OUT / "stress_data_summary.json").write_text(
        json.dumps(
            dict(
                historical=stress_summary(historical, "historical"),
                synthetic=stress_summary(stress, "synthetic"),
                generator=dict(
                    tail_threshold=generator.tail.threshold,
                    tail_shape=generator.tail.shape,
                    tail_scale=generator.tail.scale,
                    n_exceedances=generator.tail.n_exceedances,
                ),
            ),
            indent=2,
        )
        + "\n"
    )

    rows = []
    for name, config in VARIANTS.items():
        checkpoint = OUT / "checkpoints" / f"{name}_seed_{seed}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        critic, history, kkt = train_v19(
            combined,
            feats,
            prices,
            battery,
            device,
            seed=seed,
            epochs=epochs,
            **config,
        )
        torch.save(critic.state_dict(), checkpoint)
        history.to_csv(OUT / f"training_curve_{name}_seed_{seed}.csv", index=False)
        metrics = evaluate_stress_regime(
            critic,
            "oct_stress_2026",
            device,
            threshold=5000.0,
            reserve_mwh=float(config.get("reserve_qp_mwh", 0.0)),
            p_d_grid=config.get("p_d_grid"),
        )
        rows.append(
            dict(
                variant=name,
                seed=seed,
                kkt_failures=kkt,
                **{k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            )
        )
        print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, indent=2), flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"stress_variant_screen_seed_{seed}.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    main(seed=args.seed, epochs=args.epochs)
