"""Build the reserve–learning substitution figure and summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v24_substitution"
WEB = ROOT / "website/assets/v24_substitution"
DATA = ROOT / "website/dynamics_data.json"
ETA = 0.94868
DEG = 10.0
RESERVE = 6.0
COLORS = {
    "oct_stress_2026": "#ae4937",
    "jun_stress_2025": "#b96a19",
    "dec_2025": "#226b91",
    "jul_2025": "#687b80",
    "fresh_nov_2026": "#267a62",
}
LABELS = {
    "oct_stress_2026": "Oct 2026, 1 h before spike",
    "jun_stress_2025": "Jun 2025, 1 h before spike",
    "dec_2025": "Dec 2025, calm midday",
    "jul_2025": "Jul 2025, negative trough",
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
        }
    )


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(WEB / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    payload = json.loads(DATA.read_text())
    E = np.asarray(payload["E"], dtype=float)
    contexts = payload["contexts"]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.7), constrained_layout=True)
    for context in contexts:
        key = context["key"]
        price = float(context["price_aud_mwh"])
        lam = np.asarray(context["lambda"], dtype=float)
        A = ETA * (price - DEG)
        idx = int(np.argmin(np.abs(E - RESERVE)))
        lambda_r = float(lam[idx])
        pi_r = max(0.0, A - lambda_r)
        rows.append(
            dict(
                context=key,
                label=LABELS[key],
                price_aud_mwh=price,
                A_aud_mwh=A,
                lambda_at_R=lambda_r,
                reserve_shadow_price=pi_r,
                binding=bool(pi_r > 0.0),
            )
        )
        color = COLORS[key]
        axes[0].plot(E, lam, color=color, linewidth=1.8, label=LABELS[key])
        axes[0].axhline(A, color=color, linewidth=0.9, linestyle="--", alpha=0.75)
        pi = np.maximum(0.0, A - lam)
        axes[1].plot(E, pi, color=color, linewidth=1.8)
    axes[0].axvline(RESERVE, color="#162c36", linewidth=0.9, linestyle=":")
    axes[0].text(RESERVE + 0.25, axes[0].get_ylim()[1] * 0.92, "R = 6 MWh", fontsize=8, color="#162c36")
    axes[0].set_xlabel("Stored energy E (MWh)")
    axes[0].set_ylabel("Learned marginal value λ(E) (AUD/MWh)")
    axes[0].set_title("(a) Learned shadow price and market opportunity", fontsize=9)
    axes[0].legend(frameon=False, fontsize=6, loc="upper right")
    axes[1].axvline(RESERVE, color="#162c36", linewidth=0.9, linestyle=":")
    axes[1].set_xlabel("Protected inventory R (MWh)")
    axes[1].set_ylabel("Reserve shadow price π(R) (AUD/MWh)")
    axes[1].set_title("(b) Positive part (A − λ(R))₊", fontsize=9)
    save(fig, "fig_substitution")
    (OUT / "v24_substitution_summary.json").write_text(
        json.dumps(dict(reserve_mwh=RESERVE, eta=ETA, degradation_aud_mwh=DEG, rows=rows), indent=2)
        + "\n"
    )
    print(json.dumps(dict(rows=rows), indent=2))


if __name__ == "__main__":
    main()
