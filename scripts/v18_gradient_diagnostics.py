"""V18 gradient diagnostics for the hypograph QP layer.

The V17 report inferred sparse decision gradients from the fraction of active
hypograph cuts.  With K cuts per scenario, roughly one cut determines the
minimum by construction, so ~1/K active is not evidence about q.

This script measures three distinct objects on identical states:

1. ``|| d q* / d a_k ||`` and ``|| d q* / d b_k ||`` from the implicit KKT
   system.  These are the direct cut-to-bid sensitivities.
2. The layer VJP for a fixed synthetic upstream loss, which measures whether
   the cut parameters can update the critic at all.
3. The exact target-critic continuation gradient versus the capped surrogate,
   both on a controlled all-discharge state and on states where the realized
   price actually clears a band.

Keeping these separate prevents conflating active cuts, bid sensitivity, and
market-clearing sparsity.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from solar_bidding.dab_net import extract_causal_features
from solar_bidding.dab_net_v2 import ConcaveValueCritic
from solar_bidding.differentiable_hypograph_lp import (
    DifferentiableHypographLPLayer,
    build_hypograph_qp,
    solve_qp_certified,
)
from solar_bidding.model import Battery
from solar_bidding.scenario_lp import DEFAULT_P_C_GRID, DEFAULT_P_D_GRID

from train_differentiable_hypograph_critic import (
    compute_24h_diurnal_costate_at_E,
    load_training_data,
)
from v18_evaluation_core import ROOT

OUT = ROOT / "reports/v18_validation/gradient_diagnostics"
DEVICE = torch.device("cpu")


def cut_jacobian(problem, x_star, mu_star, active, kkt_delta=1e-10):
    """Return per-cut ||dq/da_k|| and ||dq/db_k|| from the KKT system."""
    A = problem.A
    A_act = A[active]
    M_act = len(A_act)
    KKT = np.block(
        [
            [np.diag(problem.reg_vec), A_act.T],
            [A_act, -kkt_delta * np.eye(M_act)],
        ]
    )
    n = problem.N
    S, K = problem.S, problem.K
    Bd, Bc = problem.Bd, problem.Bc
    active_rows = np.flatnonzero(active)
    E0 = float(problem.b[problem.idx_feas_d])
    columns = []
    labels = []
    for k in range(K):
        rhs = np.zeros((n + M_act, 1))
        for s in range(S):
            row = problem.idx_cuts_start + s * K + k
            if not active[row]:
                continue
            pos = int(np.flatnonzero(active_rows == row)[0])
            dA = np.zeros(n)
            dA[:Bd] = (problem.dt_hours / problem.eta_d) * problem.D[s, :]
            if Bc > 0:
                dA[Bd : Bd + Bc] = -(problem.eta_c * problem.dt_hours) * problem.C[s, :]
            rhs[:n, 0] -= mu_star[row] * dA
            dq_dtheta = (
                (problem.dt_hours / problem.eta_d) * (problem.D[s, :] @ x_star[:Bd])
                - problem.eta_c
                * problem.dt_hours
                * (problem.C[s, :] @ x_star[Bd : Bd + Bc] if Bc else 0.0)
            )
            rhs[n + pos, 0] = E0 - dq_dtheta
        columns.append(rhs)
        labels.append(("a", k))
    for k in range(K):
        rhs = np.zeros((n + M_act, 1))
        for s in range(S):
            row = problem.idx_cuts_start + s * K + k
            if not active[row]:
                continue
            pos = int(np.flatnonzero(active_rows == row)[0])
            rhs[n + pos, 0] = 1.0
        columns.append(rhs)
        labels.append(("b", k))
    RHS = np.hstack(columns)
    DX = np.linalg.lstsq(KKT, RHS, rcond=None)[0][:n]
    dq = DX[: Bd + Bc, :]
    norms_a = np.array(
        [np.linalg.norm(dq[:, i]) for i, (kind, _) in enumerate(labels) if kind == "a"]
    )
    norms_b = np.array(
        [np.linalg.norm(dq[:, i]) for i, (kind, _) in enumerate(labels) if kind == "b"]
    )
    return norms_a, norms_b


def _norm(grads) -> float:
    return float(
        sum(0.0 if g is None else torch.sum(g**2).item() for g in grads) ** 0.5
    )


def _flat(grads) -> np.ndarray:
    values = []
    for g in grads:
        if g is not None:
            values.extend(g.detach().cpu().numpy().ravel().tolist())
    return np.asarray(values, dtype=float)


def _cosine(a, b) -> float:
    return float(a @ b / max(1e-30, np.linalg.norm(a) * np.linalg.norm(b)))


def main(
    samples: int = 48,
    checkpoint: str = "reports/v17_training_study/critic_combined_seed_42.pt",
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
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
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4).to(DEVICE)
    critic.load_state_dict(
        torch.load(ROOT / checkpoint, map_location=DEVICE, weights_only=False)
    )
    critic.eval()

    knots = [0.05, 0.25, 0.50, 0.75, 0.95]
    E_knots = torch.tensor(
        [f * battery.capacity_mwh for f in knots], dtype=torch.float32, device=DEVICE
    ).unsqueeze(-1)
    K = len(E_knots)
    p_d = torch.tensor(DEFAULT_P_D_GRID, dtype=torch.float32, device=DEVICE)
    p_c = torch.tensor(DEFAULT_P_C_GRID, dtype=torch.float32, device=DEVICE)

    rng = np.random.default_rng(20261107)
    indices = rng.choice(np.arange(48, len(train_frame) - 2), size=samples, replace=False)
    rows = []
    for idx in indices:
        E0 = float(rng.uniform(5.5, battery.capacity_mwh - 2.5))
        feat = torch.tensor(all_feats[idx, 1:], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        feat_next = torch.tensor(
            all_feats[idx + 1, 1:], dtype=torch.float32, device=DEVICE
        ).unsqueeze(0)
        ctx = feat.repeat(K, 1)
        V, lam = critic(ctx, E_knots)
        slopes_np = lam.squeeze(-1).detach().numpy()
        intercepts_np = (V - lam * E_knots).squeeze(-1).detach().numpy()
        scenarios = torch.tensor(
            all_prices[idx - 32 : idx], dtype=torch.float32, device=DEVICE
        )
        problem = build_hypograph_qp(
            slopes_np,
            intercepts_np,
            E0,
            battery.power_mw,
            scenarios.detach().numpy(),
            p_d.detach().numpy(),
            p_avail_c=battery.power_mw,
            candidate_prices_c=p_c.detach().numpy(),
            capacity_mwh=battery.capacity_mwh,
            dt_hours=5.0 / 60.0,
            eta_d=battery.eta_discharge,
            eta_c=battery.eta_charge,
            degradation_cost=battery.degradation_aud_mwh,
            cvar_beta=0.05,
            cvar_alpha=0.20,
            reg_eps=1e-3,
            reg_dollar=1e-8,
        )
        x_star, mu_star, active, diag = solve_qp_certified(
            problem.reg_vec, problem.c, problem.A, problem.b, qp_solver="auto", kkt_tol=1e-6
        )
        norms_a, norms_b = cut_jacobian(problem, x_star, mu_star, active)
        slack = problem.b - problem.A @ x_star
        A_act = problem.A[active]
        M_act = len(A_act)
        rank_A = int(np.linalg.matrix_rank(A_act, tol=1e-8))
        rank_deficiency = int(M_act - rank_A)
        KKT_full = np.block(
            [
                [np.diag(problem.reg_vec), A_act.T],
                [A_act, -1e-10 * np.eye(M_act)],
            ]
        )
        rank_kkt = int(np.linalg.matrix_rank(KKT_full, tol=1e-8))
        cond_kkt = (
            float(np.linalg.cond(KKT_full))
            if rank_kkt == KKT_full.shape[0]
            else float("inf")
        )
        n_positive_mu = int((mu_star[active] > 1e-8).sum())
        legacy_active = float(
            np.mean(
                np.abs(slack[problem.idx_cuts_start : problem.idx_cuts_end]) < 1e-6
            )
        )

        # Public layer, with differentiable cut tensors.
        slopes_t = torch.tensor(slopes_np, dtype=torch.float32, device=DEVICE).requires_grad_(True)
        intercepts_t = torch.tensor(intercepts_np, dtype=torch.float32, device=DEVICE).requires_grad_(True)
        E_init = torch.tensor([E0], dtype=torch.float32, device=DEVICE, requires_grad=True)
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
            qp_solver="auto",
        )
        qd, qc, z = layer(
            slopes_t,
            intercepts_t,
            E_init,
            torch.tensor([battery.power_mw], device=DEVICE),
            scenarios,
            p_avail_c=torch.tensor([battery.power_mw], device=DEVICE),
        )

        actual_p = float(all_prices[idx])
        d_cleared = qd.sum() * 0.0
        for i, band in enumerate(layer.candidate_prices_d):
            if actual_p >= float(band.item()):
                d_cleared = d_cleared + qd[i]
        c_cleared = qc.sum() * 0.0
        for i, band in enumerate(layer.candidate_prices_c):
            if actual_p <= float(band.item()):
                c_cleared = c_cleared + qc[i]

        # 1) Separate output VJPs: total q_d, total q_c, cleared q_d/q_c, z.
        g_qd = torch.autograd.grad(
            qd.sum(), [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
        )
        g_qc = torch.autograd.grad(
            qc.sum(), [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
        )
        g_qd_cleared = torch.autograd.grad(
            d_cleared, [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
        )
        g_qc_cleared = torch.autograd.grad(
            c_cleared, [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
        )
        g_z = torch.autograd.grad(
            z, [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
        )
        qd_vjp_norm = _norm(g_qd)
        qc_vjp_norm = _norm(g_qc)
        qd_cleared_vjp_norm = _norm(g_qd_cleared)
        qc_cleared_vjp_norm = _norm(g_qc_cleared)
        z_vjp_norm = _norm(g_z)
        layer_norm = float(np.sqrt(qd_vjp_norm**2 + qc_vjp_norm**2 + z_vjp_norm**2))

        # 2) Controlled all-discharge cap comparison.
        d_syn = qd.sum()
        E_next_syn = torch.clamp(
            E_init - d_syn * (5.0 / 60.0) / battery.eta_discharge,
            min=0.0,
            max=battery.capacity_mwh,
        )
        V_syn, lam_syn = critic(feat_next, E_next_syn.unsqueeze(-1))
        lam_bell_syn = compute_24h_diurnal_costate_at_E(
            all_prices,
            int(idx),
            float(E_next_syn.item()),
            battery.capacity_mwh,
            battery.eta_discharge,
            battery.eta_charge,
            battery.degradation_aud_mwh,
        )
        lam_cap_syn = min(float(lam_syn.item()), lam_bell_syn + 10.0)
        loss_full_syn = 0.995 * V_syn.squeeze(-1)
        loss_cap_syn = 0.995 * (
            V_syn.squeeze(-1).detach()
            + lam_cap_syn * (E_next_syn - E_init.detach())
        )
        g_full_syn = torch.autograd.grad(
            loss_full_syn, [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
        )
        g_cap_syn = torch.autograd.grad(
            loss_cap_syn, [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
        )

        # 3) Actual decision loss, split by whether the realized price clears.
        clears = bool(float((d_cleared + c_cleared).detach()) > 1e-8)
        actual_norm_full = np.nan
        actual_norm_cap = np.nan
        actual_cosine = np.nan
        if clears:
            cash = (
                (actual_p - battery.degradation_aud_mwh) * d_cleared
                + (-actual_p - battery.degradation_aud_mwh) * c_cleared
            ) * (5.0 / 60.0)
            E_next = torch.clamp(
                E_init
                + (
                    battery.eta_charge * c_cleared
                    - d_cleared / battery.eta_discharge
                )
                * (5.0 / 60.0),
                min=0.0,
                max=battery.capacity_mwh,
            )
            V_next, lam_next = critic(feat_next, E_next.unsqueeze(-1))
            lam_bell = compute_24h_diurnal_costate_at_E(
                all_prices,
                int(idx),
                float(E_next.item()),
                battery.capacity_mwh,
                battery.eta_discharge,
                battery.eta_charge,
                battery.degradation_aud_mwh,
            )
            lam_cap = min(float(lam_next.item()), lam_bell + 10.0)
            loss_full = -(cash + 0.995 * V_next.squeeze(-1)) / 100.0
            loss_cap = -(
                cash
                + 0.995
                * (V_next.squeeze(-1).detach() + lam_cap * (E_next - E_init.detach()))
            ) / 100.0
            g_full = torch.autograd.grad(
                loss_full, [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
            )
            g_cap = torch.autograd.grad(
                loss_cap, [slopes_t, intercepts_t], retain_graph=True, allow_unused=True
            )
            actual_norm_full = _norm(g_full)
            actual_norm_cap = _norm(g_cap)
            actual_cosine = _cosine(_flat(g_full), _flat(g_cap))

        rows.append(
            dict(
                idx=int(idx),
                E0=E0,
                actual_price=actual_p,
                certified=diag["certified"],
                legacy_active_cut_fraction=legacy_active,
                n_active=M_act,
                rank_A_active=rank_A,
                rank_deficiency=rank_deficiency,
                rank_kkt=rank_kkt,
                kkt_size=int(KKT_full.shape[0]),
                cond_kkt=cond_kkt,
                n_positive_mu=n_positive_mu,
                mean_norm_dq_da=float(np.mean(norms_a)),
                mean_norm_dq_db=float(np.mean(norms_b)),
                max_norm_dq_da=float(np.max(norms_a)),
                max_norm_dq_db=float(np.max(norms_b)),
                nonzero_dq_da_fraction=float(np.mean(norms_a > 1e-10)),
                nonzero_dq_db_fraction=float(np.mean(norms_b > 1e-10)),
                any_nonzero_dq_da=float(np.any(norms_a > 1e-10)),
                any_nonzero_dq_db=float(np.any(norms_b > 1e-10)),
                qd_vjp_norm=qd_vjp_norm,
                qc_vjp_norm=qc_vjp_norm,
                qd_cleared_vjp_norm=qd_cleared_vjp_norm,
                qc_cleared_vjp_norm=qc_cleared_vjp_norm,
                z_vjp_norm=z_vjp_norm,
                layer_vjp_norm=layer_norm,
                layer_vjp_zero=bool(layer_norm < 1e-12),
                synthetic_full_norm=_norm(g_full_syn),
                synthetic_capped_norm=_norm(g_cap_syn),
                synthetic_cosine=_cosine(_flat(g_full_syn), _flat(g_cap_syn)),
                lam_synthetic=float(lam_syn.item()),
                lam_cap_synthetic=lam_cap_syn,
                cap_binds_synthetic=float(abs(lam_cap_syn - float(lam_syn.item())) > 1e-8),
                actual_clears=float(clears),
                actual_full_norm=actual_norm_full,
                actual_capped_norm=actual_norm_cap,
                actual_cosine=actual_cosine,
            )
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "gradient_diagnostics.csv", index=False)

    def cond_mean(column, mask):
        sub = frame.loc[mask, column]
        return float(sub.mean()) if len(sub) else float("nan")

    layer_nonzero = frame.layer_vjp_norm > 1e-10
    actual_mask = frame.actual_clears > 0
    summary = dict(
        checkpoint=checkpoint,
        samples=int(samples),
        certified_fraction=float(frame.certified.mean()),
        legacy_active_cut_fraction=dict(
            mean=float(frame.legacy_active_cut_fraction.mean()),
            std=float(frame.legacy_active_cut_fraction.std(ddof=1)),
            note="1/K by construction; not evidence about q",
        ),
        kkt_degeneracy=dict(
            mean_n_active=float(frame.n_active.mean()),
            mean_rank_deficiency=float(frame.rank_deficiency.mean()),
            fraction_rank_deficient=float((frame.rank_deficiency > 0).mean()),
            mean_condition_number=float(frame.cond_kkt.replace([np.inf], np.nan).mean()),
            infinite_condition_fraction=float(np.isinf(frame.cond_kkt).mean()),
            mean_positive_mu=float(frame.n_positive_mu.mean()),
        ),
        dq_da=dict(
            mean_norm=float(frame.mean_norm_dq_da.mean()),
            median_norm=float(frame.mean_norm_dq_da.median()),
            max_norm=float(frame.max_norm_dq_da.max()),
            nonzero_parameter_fraction=float(frame.nonzero_dq_da_fraction.mean()),
            samples_with_any_nonzero=float(frame.any_nonzero_dq_da.mean()),
        ),
        dq_db=dict(
            mean_norm=float(frame.mean_norm_dq_db.mean()),
            median_norm=float(frame.mean_norm_dq_db.median()),
            max_norm=float(frame.max_norm_dq_db.max()),
            nonzero_parameter_fraction=float(frame.nonzero_dq_db_fraction.mean()),
            samples_with_any_nonzero=float(frame.any_nonzero_dq_db.mean()),
        ),
        layer_vjp=dict(
            combined=dict(
                zero_fraction=float(frame.layer_vjp_zero.mean()),
                mean_norm=float(frame.layer_vjp_norm.mean()),
                median_norm=float(frame.layer_vjp_norm.median()),
                conditional_mean_norm=cond_mean("layer_vjp_norm", layer_nonzero),
            ),
            qd=dict(
                zero_fraction=float((frame.qd_vjp_norm < 1e-10).mean()),
                mean_norm=float(frame.qd_vjp_norm.mean()),
                median_norm=float(frame.qd_vjp_norm.median()),
                nonzero_samples=int((frame.qd_vjp_norm > 1e-10).sum()),
                cleared_nonzero_samples=int((frame.qd_cleared_vjp_norm > 1e-10).sum()),
                cleared_mean_norm=float(frame.qd_cleared_vjp_norm.mean()),
            ),
            qc=dict(
                zero_fraction=float((frame.qc_vjp_norm < 1e-10).mean()),
                mean_norm=float(frame.qc_vjp_norm.mean()),
                median_norm=float(frame.qc_vjp_norm.median()),
                nonzero_samples=int((frame.qc_vjp_norm > 1e-10).sum()),
                cleared_nonzero_samples=int((frame.qc_cleared_vjp_norm > 1e-10).sum()),
                cleared_mean_norm=float(frame.qc_cleared_vjp_norm.mean()),
            ),
            z=dict(
                zero_fraction=float((frame.z_vjp_norm < 1e-10).mean()),
                mean_norm=float(frame.z_vjp_norm.mean()),
                median_norm=float(frame.z_vjp_norm.median()),
                nonzero_samples=int((frame.z_vjp_norm > 1e-10).sum()),
            ),
        ),
        market_clearing_sparsity=dict(
            actual_clears_fraction=float(actual_mask.mean()),
            n_clearing=int(actual_mask.sum()),
            conditional_actual_full_norm=cond_mean("actual_full_norm", actual_mask),
            conditional_actual_capped_norm=cond_mean("actual_capped_norm", actual_mask),
            conditional_actual_cosine=cond_mean("actual_cosine", actual_mask),
            conditional_on_clearing_and_qd_vjp=dict(
                n=int((actual_mask & (frame.qd_vjp_norm > 1e-10)).sum()),
                mean_full_norm=cond_mean(
                    "actual_full_norm", actual_mask & (frame.qd_vjp_norm > 1e-10)
                ),
                mean_capped_norm=cond_mean(
                    "actual_capped_norm", actual_mask & (frame.qd_vjp_norm > 1e-10)
                ),
                mean_cosine=cond_mean(
                    "actual_cosine", actual_mask & (frame.qd_vjp_norm > 1e-10)
                ),
            ),
        ),
        controlled_cap_comparison=dict(
            cap_binding_fraction=float(frame.cap_binds_synthetic.mean()),
            mean_synthetic_full_norm=float(frame.synthetic_full_norm.mean()),
            mean_synthetic_capped_norm=float(frame.synthetic_capped_norm.mean()),
            mean_synthetic_cosine=float(frame.synthetic_cosine.mean()),
            conditional_on_qd_vjp_nonzero=dict(
                n=int((frame.qd_vjp_norm > 1e-10).sum()),
                mean_full_norm=cond_mean(
                    "synthetic_full_norm", frame.qd_vjp_norm > 1e-10
                ),
                mean_capped_norm=cond_mean(
                    "synthetic_capped_norm", frame.qd_vjp_norm > 1e-10
                ),
                mean_cosine=cond_mean(
                    "synthetic_cosine", frame.qd_vjp_norm > 1e-10
                ),
            ),
        ),
        interpretation=[
            "the 20% active-cut fraction is exactly 1/K and is not a gradient diagnostic",
            "dq/da and dq/db measure cut-to-bid sensitivity directly",
            "the layer VJP measures whether cut parameters can update the critic",
            "market-clearing sparsity is separate from layer differentiability",
            "full vs capped continuation gradients are compared on identical states",
        ],
    )
    (OUT / "gradient_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument(
        "--checkpoint",
        default="reports/v17_training_study/critic_combined_seed_42.pt",
    )
    args = parser.parse_args()
    main(samples=args.samples, checkpoint=args.checkpoint)
