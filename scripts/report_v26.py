"""Build the V26 figures and tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v25_common import EVENTS
from v26_common import BASELINE, OUT, SHIELD, TEST, TRAIN

FIG = OUT / "figures"
WEB = Path(__file__).resolve().parents[1] / "website/assets/v26"

DISPLAY = {
    "scalar": "Tuned scalar",
    "discrete": "Discrete ladder",
    "continuous": "Continuous ladder",
    "quantile": "Relative quantile",
    "fixed_threshold": "Fixed threshold",
    "learned_ensemble": "Learned ensemble",
    "dc_static": "Static ensemble shield",
    "dc_pcis": "DC-PCIS full",
    "dc_dual_only": "DC-PCIS dual-only",
    "dc_price_only": "DC-PCIS price-only",
    "prior_v24_curve": "Prior V24 curve",
    "prior_critic_prior_curve": "Prior critic + curve",
    "no_shield": "No shield",
    "no_shield_risk": "No shield, risk-aware",
    "loo_febapr": "LOO: Feb+Apr",
    "loo_feboct": "LOO: Feb+Oct",
    "loo_aprioct": "LOO: Apr+Oct",
}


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


def protocol_figure() -> None:
    roles = {}
    for name in TRAIN:
        roles[name] = "train"
    for name in BASELINE:
        roles[name] = "baseline"
    for name in SHIELD:
        roles[name] = "shield"
    for name in TEST:
        roles[name] = "test"
    colors = {
        "train": "#226b91",
        "baseline": "#b96a19",
        "shield": "#ae4937",
        "test": "#267a62",
    }
    rows = []
    for name, spec in EVENTS.items():
        role = roles.get(name)
        if role is None:
            continue
        start = pd.Timestamp(spec["start"], tz="Etc/GMT-10")
        end = start + pd.Timedelta(minutes=5 * int(spec["steps"]))
        rows.append(dict(event=name, label=spec["label"], role=role, start=start, end=end))
    frame = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    panel_start = pd.Timestamp("2024-09-01", tz="Etc/GMT-10")
    panel_end = pd.Timestamp("2025-02-01", tz="Etc/GMT-10")
    ax.axvspan(panel_start, panel_end, color="#226b91", alpha=0.08)
    ax.text(
        panel_start,
        len(frame) - 0.3,
        "critic panel: Sep 2024 - Jan 2025",
        fontsize=7,
        color="#226b91",
        va="top",
    )
    for index, row in frame.iterrows():
        ax.barh(
            index,
            (row.end - row.start).total_seconds() / 86400.0,
            left=row.start,
            height=0.55,
            color=colors[row.role],
            alpha=0.85,
        )
        ax.text(row.start, index + 0.34, row.label, fontsize=6.8, va="bottom")
    cutoff = pd.Timestamp("2025-11-01", tz="Etc/GMT-10")
    ax.axvline(cutoff, color="#ae4937", linewidth=1.2, linestyle="--")
    ax.text(cutoff, len(frame) - 0.4, "cutoff", color="#ae4937", fontsize=7, rotation=90)
    ax.set_yticks(range(len(frame)), frame.event)
    ax.set_xlabel("Date")
    ax.set_title("V26 protocol: strict critic train, three-event shield validation")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[role]) for role in colors]
    ax.legend(handles, ["Train", "Baseline", "Shield", "Test"], frameon=False, loc="lower right")
    save(fig, "fig_v26_protocol")


def information_figure() -> None:
    path = OUT / "v26_information_sweep_summary.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), constrained_layout=True)
    axes[0].plot(frame.reserve_mwh, frame.spread, marker="o", color="#ae4937")
    axes[0].plot(frame.reserve_mwh, frame.hand_spread, marker="s", color="#226b91")
    axes[0].set_xlabel("Scalar reserve R (MWh)")
    axes[0].set_ylabel("Spread across value models (AUD)")
    axes[0].set_title("(a) Value-function spread vs protection")
    axes[0].legend(["All models", "Hand models"], frameon=False, fontsize=7)
    for column, color in (
        ("mean_zero", "#687b80"),
        ("mean_hand110", "#226b91"),
        ("mean_learned_mean", "#ae4937"),
    ):
        if column in frame:
            axes[1].plot(frame.reserve_mwh, frame[column], marker="o", color=color, label=column.replace("mean_", ""))
    axes[1].set_xlabel("Scalar reserve R (MWh)")
    axes[1].set_ylabel("Event mean (AUD)")
    axes[1].set_title("(b) Value models across protection")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "fig_v26_information")
    fig2, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(frame.reserve_mwh, frame.learned_vs_hand, marker="o", color="#7b5aa6")
    ax.axhline(0, color="#162c36", linewidth=0.7)
    ax.set_xlabel("Scalar reserve R (MWh)")
    ax.set_ylabel("Learned minus hand (AUD)")
    ax.set_title("Critic value over the hand value vs protection depth")
    save(fig2, "fig_v26_learned_gap")


def invariance_figure() -> None:
    path = OUT / "v26_bid_invariance_summary.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(frame.reserve_mwh, frame.identical_fraction, marker="o", color="#267a62", label="identical bid")
    ax.plot(frame.reserve_mwh, frame.binding_fraction, marker="s", color="#b96a19", label="reserve binds")
    ax.plot(frame.reserve_mwh, frame.positive_dual_fraction, marker="^", color="#ae4937", label="positive dual")
    ax.set_xlabel("Scalar reserve R (MWh)")
    ax.set_ylabel("Fraction of intervals")
    ax.set_ylim(0, 1.02)
    ax.set_title("The critic-sensitive set shrinks with protection")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v26_invariance")


def frontier_figure(events: pd.DataFrame) -> None:
    names = [
        "scalar",
        "discrete",
        "continuous",
        "quantile",
        "learned_ensemble",
        "dc_static",
        "dc_pcis",
        "dc_price_only",
        "loo_febapr",
        "loo_feboct",
        "prior_v24_curve",
    ]
    names = [name for name in names if name in events.controller.unique()]
    summary = (
        events[events.controller.isin(names)]
        .groupby("controller")
        .agg(mean=("incremental_battery_aud", "mean"), worst=("incremental_battery_aud", "min"))
        .loc[names]
        .sort_values("mean")
    )
    colors = {
        "scalar": "#226b91",
        "discrete": "#b96a19",
        "continuous": "#267a62",
        "quantile": "#ae4937",
        "learned_ensemble": "#7b5aa6",
        "dc_static": "#9c6b3f",
        "dc_pcis": "#c45a9a",
        "dc_price_only": "#c98b2e",
        "loo_febapr": "#687b80",
        "loo_feboct": "#9aa53a",
        "prior_v24_curve": "#53666c",
    }
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    positions = np.arange(len(summary))
    ax.barh(
        positions,
        summary["mean"],
        color=[colors[name] for name in summary.index],
        alpha=0.9,
    )
    ax.scatter(
        summary["worst"],
        positions,
        color="#162c36",
        marker="D",
        s=28,
        label="worst event",
        zorder=3,
    )
    ax.set_yticks(positions, [DISPLAY.get(name, name) for name in summary.index])
    ax.set_xlabel("Event revenue (AUD)")
    ax.set_title("V26 frozen test: mean event revenue and worst event")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    for position, value in zip(positions, summary["mean"]):
        ax.text(value, position, f" {value:,.0f}", va="center", fontsize=7)
    save(fig, "fig_v26_frontier")


def factorial_figure() -> None:
    path = OUT / "v26_factorial.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    positions = np.arange(len(frame))
    ax.bar(positions, frame.test_mean, color="#226b91", alpha=0.9)
    ax.axhline(
        13105.0,
        color="#267a62",
        linestyle="--",
        linewidth=1.1,
        label="hand 6/4/2/0 (13,105)",
    )
    for position, value in zip(positions, frame.test_mean):
        ax.text(position, value + 120, f"{value:,.0f}", ha="center", fontsize=7)
    ax.set_xticks(positions, frame.tag, rotation=15)
    ax.set_ylim(0, 14000)
    ax.set_ylabel("Test event mean (AUD)")
    ax.set_title("Every learned arm selects 2/2/1/0")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "fig_v26_factorial")


def md_table(frame: pd.DataFrame, columns: list[str]) -> str:
    view = frame[columns].copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: f"{value:,.3f}" if "p" in column or "rate" in column else f"{value:,.1f}")
    return view.to_markdown(index=False)


def write_tables() -> None:
    lines = ["# V26 generated tables\n"]
    for name, title in (
        ("v26_event_summary.csv", "Event summary"),
        ("v26_daily_summary.csv", "Daily summary"),
        ("v26_paired_daily.csv", "Paired differences vs tuned scalar"),
        ("v26_ablation_paired.csv", "Predeclared ablation contrasts"),
        ("v26_seed_test_summary.csv", "Multi-seed learned shield"),
        ("v26_loo.csv", "Leave-one-shield-event-out selection"),
        ("v26_information_sweep_summary.csv", "Information-protection sweep"),
        ("v26_bid_invariance_summary.csv", "Bid-level critic sensitivity"),
        ("v26_factorial.csv", "Objective factorial"),
        ("v26_selection_bound.csv", "Selection bound"),
    ):
        path = OUT / name
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        lines.append(f"\n## {title}\n")
        lines.append(md_table(frame, list(frame.columns)))
    (OUT / "v26_tables.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    style()
    protocol_figure()
    information_figure()
    invariance_figure()
    factorial_figure()
    events_path = OUT / "v26_test_events.csv"
    if events_path.exists():
        frontier_figure(pd.read_csv(events_path))
    write_tables()
    print("wrote V26 figures and tables")


if __name__ == "__main__":
    main()
