"""Generate the V21 dynamics and dynamic-programming figures.

Four figures:
1. system boundary, state, action, transition and reward diagram;
2. October phase portrait at R=0 and R=6;
3. learned continuation-value and shadow-price slices;
4. a stylized infinite-horizon battery DP lab with value iteration.

The DP lab is deliberately small and stylized.  It is a Bellman-operator sanity
check, not a replacement for the market simulator.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from solar_bidding.dab_net import extract_causal_features
from solar_bidding.dab_net_v2 import ConcaveValueCritic

from v18_evaluation_core import REGIMES, load_frame

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v21_dynamics"
WEB = ROOT / "website/assets/v21_dynamics"
CHECKPOINT = ROOT / "reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt"
CAPACITY = 20.0
CONTEXT_LABELS = {
    "oct_stress_2026": "Oct 2026, 1 h before spike",
    "jun_stress_2025": "Jun 2025, 1 h before spike",
    "dec_2025": "Dec 2025, calm midday",
    "jul_2025": "Jul 2025, negative-price trough",
    "fresh_nov_2026": "Nov 2026, fresh holdout",
}


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.15,
            "grid.linestyle": ":",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "figure.dpi": 120,
            "mathtext.fontset": "dejavusans",
        }
    )


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(WEB / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, title, body, color):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=1.2,
        edgecolor=color,
        facecolor="#fffdf7",
    )
    ax.add_patch(patch)
    ax.text(x + 0.14, y + h - 0.22, title, fontsize=11, weight="bold", color=color)
    ax.text(x + 0.14, y + h - 0.48, body, fontsize=8.5, va="top", linespacing=1.35)


def arrow(ax, start, end, color="#53666c"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.2,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


def fig_system():
    fig, ax = plt.subplots(figsize=(12.5, 4.9), constrained_layout=True)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.9)
    ax.axis("off")
    ax.set_title(
        "Decision model: boundary, state, action channel, dynamics and reward",
        fontsize=13,
        loc="left",
    )
    box(
        ax,
        0.15,
        2.9,
        2.55,
        1.55,
        "External inputs",
        "disturbances: prices $p_t$,\nreserve price $q_t$, solar $s_t$,\nactivation $a_t$",
        "#687b80",
    )
    box(
        ax,
        3.0,
        2.9,
        2.35,
        1.55,
        "State / information",
        "$E_t$ stored energy\n$x_t$ causal market context\n(prices and solar up to $t-1$)",
        "#226b91",
    )
    box(
        ax,
        5.75,
        2.9,
        2.55,
        1.55,
        "Action: six-band bid",
        "consumption $q_{c,b}$\ngeneration $q_{d,b}$\nprice bands $p_b$",
        "#b96a19",
    )
    box(
        ax,
        8.65,
        2.9,
        2.35,
        1.55,
        "Clearing / execution",
        "$c_t$ charge, $d_t$ discharge\n$r_t$ enabled reserve\nphysical constraints",
        "#267a62",
    )
    box(
        ax,
        5.75,
        0.35,
        2.55,
        1.55,
        "Battery dynamics",
        "$E_{t+1}=E_t+\\eta_c c_t\\Delta t$\n$-d_t\\Delta t/\\eta_d$\n$-a_t r_t\\Delta t/\\eta_d$",
        "#8a4f7d",
    )
    box(
        ax,
        8.65,
        0.35,
        3.5,
        1.55,
        "Reward / objective",
        "$r_t=p_t(s_t-\\mathrm{curt}_t+d_t-c_t)\\Delta t$\n$+q_t r_t\\Delta t-\\mathrm{wear}_t$\n$\\max_\\pi\\;\\mathbb{E}[\\sum_t r_t]$",
        "#ae4937",
    )
    box(
        ax,
        3.0,
        0.35,
        2.35,
        1.55,
        "Hard constraints",
        "$0\\leq E_t\\leq20$ MWh\n$c_t,d_t+r_t\\leq5$ MW\n$|\\mathrm{export}|\\leq5$ MW\nordinary-band reserve row",
        "#53666c",
    )
    arrow(ax, (2.7, 3.67), (3.0, 3.67))
    arrow(ax, (5.35, 3.67), (5.75, 3.67))
    arrow(ax, (8.3, 3.67), (8.65, 3.67))
    arrow(ax, (9.8, 2.9), (7.7, 1.9), "#8a4f7d")
    arrow(ax, (8.3, 1.12), (8.65, 1.12), "#ae4937")
    # Constraints act on the transition; the feasible-set boxes make the
    # action and state limits explicit.
    arrow(ax, (5.35, 1.12), (5.75, 1.12), "#53666c")
    ax.text(
        6.0,
        2.52,
        "information pattern: bid at $t$ uses only causal context up to $t-1$",
        fontsize=8.5,
        color="#53666c",
        ha="center",
    )
    save(fig, "fig_dynamics_system")


def fig_phase():
    payload = json.loads((ROOT / "website/reserve_data.json").read_text())
    trajectories = {float(item["reserve_mwh"]): item["trajectory"] for item in payload["reserves"]}
    fig, ax = plt.subplots(figsize=(7.6, 4.3), constrained_layout=True)
    for level, color, label in ((0.0, "#226b91", "R=0"), (6.0, "#267a62", "R=6")):
        rows = trajectories[level]
        price = np.array([float(row["p"]) for row in rows])
        energy = np.array([float(row["e"]) for row in rows])
        ax.scatter(
            price,
            energy,
            s=7,
            alpha=0.32,
            color=color,
            label=label,
            linewidths=0,
        )
    ax.axhline(0.0, color="#687b80", linewidth=0.8)
    ax.axhline(6.0, color="#267a62", linewidth=1.0, linestyle="--")
    ax.axvline(5000.0, color="#ae4937", linewidth=0.9, linestyle="--")
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlabel("Energy price (AUD/MWh, symlog scale)")
    ax.set_ylabel("Stored energy before dispatch (MWh)")
    ax.set_title("October 2026 phase portrait: the reserve changes the state-space occupancy", fontsize=10)
    ax.set_ylim(-0.5, 20.5)
    ax.text(5200, 6.6, "spike threshold", color="#ae4937", fontsize=8)
    ax.text(5300, 4.9, "R=6 floor", color="#267a62", fontsize=8)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    save(fig, "fig_dynamics_phase")


def select_contexts():
    contexts = {}
    for regime in ("oct_stress_2026", "jun_stress_2025"):
        frame = load_frame(regime)
        entry = REGIMES[regime]
        start = entry["start"]
        window = frame.iloc[start : start + entry["steps"]]
        spikes = np.flatnonzero(window.RRP.to_numpy(float) >= 5000.0)
        t = start + (int(spikes[0]) - 12 if len(spikes) and spikes[0] > 12 else 100)
        contexts[regime] = (frame, t)
    for regime in ("dec_2025", "jul_2025", "fresh_nov_2026"):
        frame = load_frame(regime)
        entry = REGIMES[regime]
        if regime == "jul_2025":
            window = frame.iloc[entry["start"] : entry["start"] + entry["steps"]]
            t = entry["start"] + int(np.argmin(window.RRP.to_numpy(float)))
        else:
            t = entry["start"] + 144
        contexts[regime] = (frame, t)
    return contexts


def fig_value_slices():
    critic = ConcaveValueCritic(obs_dim=9, hidden_dim=64, K=4)
    critic.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False))
    critic.eval()
    contexts = select_contexts()
    labels = CONTEXT_LABELS
    colors = ["#ae4937", "#b96a19", "#226b91", "#687b80", "#267a62"]
    E = np.linspace(0.0, CAPACITY, 401)
    values = {}
    shadow = {}
    for (regime, (frame, t)), color in zip(contexts.items(), colors):
        feat = extract_causal_features(frame, t)[1:]
        obs = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
        e_t = torch.tensor(E, dtype=torch.float32).unsqueeze(-1)
        with torch.no_grad():
            V, lam = critic(obs.repeat(len(E), 1), e_t)
        values[regime] = V.squeeze(-1).numpy()
        shadow[regime] = lam.squeeze(-1).numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), constrained_layout=True)
    for (regime, (frame, t)), color in zip(contexts.items(), colors):
        axes[0].plot(E, values[regime], color=color, linewidth=1.8, label=labels[regime])
        axes[1].plot(E, shadow[regime], color=color, linewidth=1.8, label=labels[regime])
    for ax in axes:
        ax.axvline(6.0, color="#53666c", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Stored energy E (MWh)")
    axes[0].set_ylabel("Continuation value V(E) (AUD)")
    axes[0].set_title("(a) Learned inventory value", fontsize=9)
    axes[1].set_ylabel("Shadow price dV/dE (AUD/MWh)")
    axes[1].set_title("(b) Marginal value of one more MWh", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, "fig_dynamics_value")
    return contexts, values, shadow


def dp_lab():
    prices = np.array([50.0, 200.0, 1000.0])
    transition = np.array(
        [
            [0.80, 0.18, 0.02],
            [0.10, 0.80, 0.10],
            [0.05, 0.35, 0.60],
        ]
    )
    E = np.arange(0.0, CAPACITY + 0.5, 0.5)
    actions = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    eta_c = 0.95
    eta_d = 0.95
    deg = 2.0
    gamma = 0.95
    dt = 1.0

    V = np.zeros((len(prices), len(E)))
    residuals = []
    policy = np.zeros((len(prices), len(E)), dtype=int)
    e = E[None, :]
    u = actions[:, None]
    e_next = e + eta_c * np.maximum(u, 0.0) * dt - np.maximum(-u, 0.0) * dt / eta_d
    feasible = (e_next >= -1e-9) & (e_next <= CAPACITY + 1e-9)
    e_next = np.clip(e_next, 0.0, CAPACITY)
    for _ in range(500):
        V_new = np.zeros_like(V)
        Q_all = np.zeros((len(prices), len(actions), len(E)))
        for i, price in enumerate(prices):
            reward_i = -price * u * dt - deg * np.abs(u) * dt
            for j in range(len(prices)):
                V_next = np.interp(e_next, E, V[j])
                Q_all[i] += transition[i, j] * (reward_i + gamma * V_next)
            Q_all[i] = np.where(feasible, Q_all[i], -np.inf)
            V_new[i] = Q_all[i].max(axis=0)
            policy[i] = Q_all[i].argmax(axis=0)
        residual = float(np.max(np.abs(V_new - V)))
        residuals.append(residual)
        V = V_new
        if residual < 1e-7:
            break
    return E, prices, actions, V, policy, residuals


def fig_dp_lab():
    E, prices, actions, V, policy, residuals = dp_lab()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), constrained_layout=True)
    colors = ["#687b80", "#226b91", "#ae4937"]
    for i, (price, color) in enumerate(zip(prices, colors)):
        axes[0].plot(E, V[i], color=color, linewidth=1.8, label=f"price state {price:,.0f}")
    axes[0].set_xlabel("Stored energy E (MWh)")
    axes[0].set_ylabel("Optimal value V(E, p) (AUD)")
    axes[0].set_title("(a) Value function", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7)

    cmap = plt.get_cmap("RdYlGn")
    im = axes[1].imshow(
        policy,
        aspect="auto",
        origin="lower",
        extent=[E[0], E[-1], -0.5, len(prices) - 0.5],
        cmap=cmap,
        vmin=0,
        vmax=len(actions) - 1,
    )
    axes[1].set_yticks(range(len(prices)), [f"{price:,.0f}" for price in prices])
    axes[1].set_xlabel("Stored energy E (MWh)")
    axes[1].set_ylabel("Price state (AUD/MWh)")
    axes[1].set_title("(b) Greedy action map", fontsize=9)
    cb = fig.colorbar(im, ax=axes[1], ticks=range(len(actions)))
    cb.ax.set_yticklabels([f"{action:+.1f} MW" for action in actions])

    axes[2].semilogy(residuals, color="#162c36", linewidth=1.8)
    axes[2].set_xlabel("Bellman iteration")
    axes[2].set_ylabel(r"$\|V_{k+1}-V_k\|_\infty$")
    axes[2].set_title("(c) Contraction residual", fontsize=9)
    save(fig, "fig_dynamics_dp")
    return E, prices, actions, V, policy, residuals


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    fig_system()
    fig_phase()
    contexts, values, shadow = fig_value_slices()
    E, prices, actions, V, policy, residuals = fig_dp_lab()
    energy = np.linspace(0.0, CAPACITY, 401)
    web_payload = {
        "capacity_mwh": CAPACITY,
        "E": [round(float(value), 4) for value in energy],
        "contexts": [],
        "dp_defaults": {"gamma": 0.95, "wear": 2.0, "high_price": 1000.0},
    }
    summary = {
        "value_slices": {},
        "dp_lab": {
            "iterations": len(residuals),
            "final_residual": float(residuals[-1]),
            "prices": prices.tolist(),
            "actions": actions.tolist(),
        },
    }
    for regime, (frame, t) in contexts.items():
        idx6 = int(np.argmin(np.abs(energy - 6.0)))
        price = float(frame.RRP.iloc[t - 1] if t > 0 else frame.RRP.iloc[t])
        summary["value_slices"][regime] = {
            "price_aud_mwh": price,
            "V_at_0": float(values[regime][0]),
            "V_at_6": float(values[regime][idx6]),
            "V_at_20": float(values[regime][-1]),
            "lambda_at_6": float(shadow[regime][idx6]),
        }
        web_payload["contexts"].append(
            {
                "key": regime,
                "label": CONTEXT_LABELS[regime],
                "price_aud_mwh": round(price, 2),
                "V": [round(float(value), 4) for value in values[regime]],
                "lambda": [round(float(value), 4) for value in shadow[regime]],
            }
        )
    idx6 = int(np.argmin(np.abs(E - 6.0)))
    summary["dp_lab"]["value_at_6"] = [float(V[i, idx6]) for i in range(len(prices))]
    summary["dp_lab"]["policy_at_6"] = [float(actions[policy[i, idx6]]) for i in range(len(prices))]
    (OUT / "v21_dynamics_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (ROOT / "website/dynamics_data.json").write_text(
        json.dumps(web_payload, separators=(",", ":")) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
