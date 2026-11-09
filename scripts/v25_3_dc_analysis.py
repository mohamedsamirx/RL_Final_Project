"""Analyze the V25.3 DC-PCIS update diagnostics and draw a timeline."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V253_OUT = Path(__file__).resolve().parents[1] / "reports/v25_3"
FIG = V253_OUT / "figures"
WEB = Path(__file__).resolve().parents[1] / "website/assets/v25_3"


def style() -> None:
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


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(WEB / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    style()
    intervals = pd.read_csv(V253_OUT / "v25_3_test_duals.csv.gz")
    dc_tuning = json.loads((V253_OUT / "v25_3_dc_tuning.json").read_text())
    names = ["dc_static", "dc_pcis", "dc_dual_only", "dc_price_only"]
    payload = {}
    for name in names:
        group = intervals[intervals.controller == name].copy()
        if group.empty:
            continue
        group = group.sort_values(["event", "t"])
        reserve_columns = ["dc_r1", "dc_r2", "dc_r3", "dc_r4"]
        deltas = group.groupby("event")[reserve_columns].diff()
        delta_size = deltas.abs().sum(axis=1)
        updated = group.dc_updated.fillna(False).astype(bool)
        update_rows = updated & delta_size.notna()
        effective_rows = update_rows & (delta_size > 1e-9)
        mode = "static" if name == "dc_static" else (
            "risk_only" if name in {"dc_pcis", "dc_dual_only"} else "mean"
        )
        kappa = 0.0 if name == "dc_static" else (
            dc_tuning["full"]["kappa"] if name == "dc_pcis" else
            dc_tuning["dual_only"]["kappa"] if name == "dc_dual_only" else
            dc_tuning["price_only"]["kappa"]
        )
        reference = group.dc_reference_mean
        risk_premium = kappa * group.dc_std_mean
        if mode == "mean":
            value = group.dc_mean_mean + risk_premium
            gap = value - reference
        elif mode == "risk_only":
            gap = risk_premium - reference
        else:
            gap = pd.Series(np.nan, index=group.index)
        payload[name] = dict(
            intervals=int(len(group)),
            updated_intervals=int(updated.sum()),
            update_fraction=float(updated.mean()),
            effective_updates=int(effective_rows.sum()),
            effective_update_fraction=float(
                effective_rows.sum() / max(1, update_rows.sum())
            ),
            effective_interval_fraction=float(effective_rows.mean()),
            mean_abs_update=float(delta_size[effective_rows].mean())
            if effective_rows.any()
            else 0.0,
            tighten_fraction=float((deltas.sum(axis=1)[update_rows] > 1e-9).mean())
            if update_rows.any()
            else 0.0,
            relax_fraction=float((deltas.sum(axis=1)[update_rows] < -1e-9).mean())
            if update_rows.any()
            else 0.0,
            mean_reference=float(reference[update_rows].mean())
            if update_rows.any()
            else float("nan"),
            mean_risk_premium=float(risk_premium[update_rows].mean())
            if update_rows.any()
            else float("nan"),
            positive_gap_fraction=float((gap[update_rows] > 0).mean())
            if update_rows.any()
            else float("nan"),
            final_reserves=[float(group[column].dropna().iloc[-1]) for column in reserve_columns]
            if group[reserve_columns].notna().any().all()
            else [],
        )
    sanitized = {
        name: {
            key: (
                None
                if isinstance(value, float) and not np.isfinite(value)
                else value
            )
            for key, value in item.items()
        }
        for name, item in payload.items()
    }
    (V253_OUT / "v25_3_dc_diagnostics.json").write_text(
        json.dumps(sanitized, indent=2) + "\n"
    )

    # Timeline for the full DC-PCIS in a stress window with effective updates.
    group = intervals[
        (intervals.controller == "dc_pcis") & (intervals.event == "dec_2025_stress")
    ].copy()
    if not group.empty:
        group["timestamp"] = pd.to_datetime(group.timestamp)
        group = group.sort_values("t")
        fig, axes = plt.subplots(
            3, 1, figsize=(10.0, 6.4), sharex=True, constrained_layout=True
        )
        axes[0].plot(group.timestamp, group.price, color="#162c36", linewidth=0.8)
        axes[0].set_yscale("symlog", linthresh=100)
        axes[0].set_ylabel("Price\n(AUD/MWh)")
        axes[0].set_title("V25.3 DC-PCIS timeline: Dec 2025 stress")
        axes[1].plot(
            group.timestamp, group.energy_before_mwh, color="#226b91", linewidth=0.9
        )
        for column, color in zip(
            ["dc_r1", "dc_r2", "dc_r3", "dc_r4"],
            ["#b96a19", "#267a62", "#7b5aa6", "#ae4937"],
        ):
            axes[1].plot(
                group.timestamp, group[column], color=color, linewidth=0.8,
                label=column.replace("dc_", ""),
            )
        axes[1].set_ylabel("Energy / reserve\n(MWh)")
        axes[1].legend(frameon=False, fontsize=7, ncol=4)
        reserve_columns = ["dc_r1", "dc_r2", "dc_r3", "dc_r4"]
        delta = group[reserve_columns].diff().abs().sum(axis=1)
        effective = group.dc_updated.fillna(False).astype(bool) & (delta > 1e-9)
        axes[2].vlines(
            group.timestamp[effective],
            0.0,
            1.0,
            color="#ae4937",
            linewidth=1.0,
        )
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].set_ylabel("Effective\nupdate")
        axes[2].set_xlabel("Timestamp")
        save(fig, "fig_v25_3_dc_timeline")

    # Update-direction bar chart.
    labels = [name for name in names if name in payload]
    if labels:
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        x = np.arange(len(labels))
        width = 0.36
        ax.bar(
            x - width / 2,
            [payload[name]["tighten_fraction"] for name in labels],
            width,
            label="tighten",
            color="#ae4937",
        )
        ax.bar(
            x + width / 2,
            [payload[name]["relax_fraction"] for name in labels],
            width,
            label="relax",
            color="#226b91",
        )
        ax.set_xticks(x, labels, rotation=15)
        ax.set_ylabel("Fraction of updates")
        ax.set_title("DC-PCIS update direction")
        ax.legend(frameon=False, fontsize=7)
        save(fig, "fig_v25_3_dc_direction")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
