"""Build V25 figures and markdown tables from the frozen chronological test."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v25_common import EVENT_EXPOSURE, EVENT_REGIME, EVENTS, OUT, TEST_EVENTS

FIG = OUT / "figures"
WEB = Path(__file__).resolve().parents[1] / "website/assets/v25_chronological"
TABLES = OUT / "v25_tables.md"

DISPLAY = {
    "scalar": "Tuned scalar",
    "discrete": "Tuned discrete ladder",
    "continuous": "Continuous-param ladder",
    "no_shield": "No shield (mean-CVaR)",
    "no_shield_risk": "No shield (risk 0.20)",
    "learned_shield": "Learned critic + shield",
    "learned_no_shield": "Learned critic, no shield",
    "learned_shield_prior": "Prior critic + prior curve",
    "prior_grid4": "Prior grid4 (exposed)",
    "prior_audit": "Prior audit ladder (exposed)",
    "prior_v24_curve": "Prior V24 curve (exposed)",
    "quantile": "Quantile-triggered shield",
    "fixed_threshold": "Fixed-threshold rule",
}
COLORS = {
    "scalar": "#226b91",
    "discrete": "#b96a19",
    "continuous": "#267a62",
    "no_shield": "#687b80",
    "no_shield_risk": "#8a9a9e",
    "learned_shield": "#ae4937",
    "learned_no_shield": "#c98d82",
    "learned_shield_prior": "#8f3a2d",
    "prior_grid4": "#9a7b4f",
    "prior_audit": "#6f5a3a",
    "prior_v24_curve": "#c4a46a",
    "quantile": "#7b5aa6",
    "fixed_threshold": "#b3a369",
}
ORDER = [
    "scalar",
    "discrete",
    "continuous",
    "quantile",
    "learned_shield",
    "prior_grid4",
    "prior_audit",
    "prior_v24_curve",
    "learned_shield_prior",
    "no_shield",
    "no_shield_risk",
    "learned_no_shield",
    "fixed_threshold",
]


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


def write_exposure_ledger() -> None:
    rows = []
    for name, spec in EVENTS.items():
        start = pd.Timestamp(spec["start"], tz="Etc/GMT-10")
        end = start + pd.Timedelta(minutes=5 * int(spec["steps"]))
        rows.append(
            dict(
                event=name,
                label=spec["label"],
                role=spec["role"],
                regime=EVENT_REGIME.get(name, spec["role"]),
                latest=name == "nov_2026",
                start=start.isoformat(),
                end=end.isoformat(),
                intervals=int(spec["steps"]),
                source=spec["path"],
                prior_exposure=EVENT_EXPOSURE.get(name, ""),
            )
        )
    frame = pd.DataFrame(rows).sort_values("start")
    frame.to_csv(OUT / "v25_exposure_ledger.csv", index=False)
    (OUT / "v25_exposure_ledger.md").write_text(frame.to_markdown(index=False) + "\n")


def protocol_figure() -> None:
    rows = []
    for name, spec in EVENTS.items():
        start = pd.Timestamp(spec["start"], tz="Etc/GMT-10")
        end = start + pd.Timedelta(minutes=5 * int(spec["steps"]))
        rows.append(
            dict(
                event=name,
                label=spec["label"],
                role=spec["role"],
                fresh=bool(spec.get("latest", name == "nov_2026")),
                start=start,
                end=end,
            )
        )
    frame = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    role_color = {"train": "#226b91", "validation": "#b96a19", "test": "#267a62"}
    for index, row in frame.iterrows():
        ax.barh(
            index,
            mdates.date2num(row.end) - mdates.date2num(row.start),
            left=mdates.date2num(row.start),
            height=0.55,
            color=role_color[row.role],
            alpha=0.85,
        )
        marker = "★" if row.fresh else ""
        ax.text(
            mdates.date2num(row.start),
            index + 0.34,
            f"{row.label} {marker}",
            fontsize=6.8,
            va="bottom",
            color="#162c36",
        )
    cutoff = pd.Timestamp("2025-11-01", tz="Etc/GMT-10")
    ax.axvline(mdates.date2num(cutoff), color="#ae4937", linewidth=1.2, linestyle="--")
    ax.text(
        mdates.date2num(cutoff) + 5,
        len(frame) - 0.5,
        "cutoff 2025-11-01",
        color="#ae4937",
        fontsize=7,
        rotation=90,
        va="top",
    )
    ax.set_yticks(range(len(frame)), frame.event)
    ax.set_xlabel("Date")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_title("V25 chronological protocol: tuning ends before the test panel")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=role_color[role], alpha=0.85)
        for role in ("train", "validation", "test")
    ]
    ax.legend(handles, ["Train", "Validation", "Test"], frameon=False, loc="lower right")
    save(fig, "fig_v25_protocol")


def frontier_figure(events: pd.DataFrame) -> None:
    highlight = [
        "scalar",
        "continuous",
        "quantile",
        "fixed_threshold",
        "learned_shield",
        "prior_v24_curve",
    ]
    names = [name for name in highlight if name in events.controller.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), constrained_layout=True)
    for name in names:
        group = events[events.controller == name]
        stress = group[group.regime == "stress"].incremental_battery_aud.sum()
        calm = group[group.regime == "calm"].incremental_battery_aud.sum()
        axes[0].scatter(
            group.incremental_battery_aud.mean(),
            group.incremental_battery_aud.min(),
            s=80,
            color=COLORS.get(name, "#162c36"),
            label=DISPLAY.get(name, name),
        )
        axes[1].scatter(
            stress,
            calm,
            s=80,
            color=COLORS.get(name, "#162c36"),
            label=DISPLAY.get(name, name),
        )
    axes[0].set_xlabel("Mean event revenue (AUD)")
    axes[0].set_ylabel("Worst event revenue (AUD)")
    axes[0].set_title("(a) Event mean versus worst event")
    axes[1].set_xlabel("Stress-event total (AUD)")
    axes[1].set_ylabel("Calm-event total (AUD)")
    axes[1].set_title("(b) Stress versus calm revenue")
    for ax in axes:
        ax.axhline(0, color="#162c36", linewidth=0.6, alpha=0.5)
    axes[1].legend(frameon=False, fontsize=7, loc="best")
    save(fig, "fig_v25_frontier")


def daily_figure(daily: pd.DataFrame) -> None:
    names = [name for name in ORDER if name in daily.controller.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), constrained_layout=True)
    data = [daily[daily.controller == name].operating_aud.to_numpy(float) for name in names]
    axes[0].boxplot(data, tick_labels=[DISPLAY.get(name, name) for name in names], showfliers=False)
    axes[0].set_ylabel("Daily operating margin (AUD)")
    axes[0].set_title("(a) Daily distribution")
    axes[0].tick_params(axis="x", rotation=28, labelsize=7)
    axes[0].axhline(0, color="#162c36", linewidth=0.6, alpha=0.5)

    scalar = daily[daily.controller == "scalar"].set_index(["event", "date"]).operating_aud
    for name in names:
        if name == "scalar":
            continue
        group = daily[daily.controller == name].set_index(["event", "date"]).operating_aud
        diff = (group - scalar).dropna()
        axes[1].scatter(
            np.full(len(diff), names.index(name)) + np.random.default_rng(1).normal(0, 0.05, len(diff)),
            diff,
            s=7,
            alpha=0.45,
            color=COLORS.get(name, "#162c36"),
        )
    axes[1].axhline(0, color="#162c36", linewidth=0.7)
    axes[1].set_xticks(range(len(names)), [DISPLAY.get(name, name) for name in names], rotation=28, fontsize=7)
    axes[1].set_yscale("symlog", linthresh=1000)
    axes[1].set_ylabel("Daily difference vs tuned scalar (AUD, symlog)")
    axes[1].set_title("(b) Paired daily differences")
    save(fig, "fig_v25_daily")


def event_heatmap(events: pd.DataFrame) -> None:
    test_order = [name for name in TEST_EVENTS if name in events.event.unique()]
    controllers = [
        name
        for name in ORDER
        if name in events.controller.unique() and name != "scalar"
    ]
    pivot = events.pivot(index="controller", columns="event", values="incremental_battery_aud")
    scalar = pivot.loc["scalar"]
    diff = pivot.loc[controllers].sub(scalar, axis=1)
    diff = diff[[event for event in test_order if event in diff.columns]]
    fig, ax = plt.subplots(figsize=(10.4, 3.6))
    limit = float(np.nanmax(np.abs(diff.to_numpy(float))))
    image = ax.imshow(diff.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(diff.shape[1]), diff.columns, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(diff.shape[0]), [DISPLAY.get(name, name) for name in diff.index], fontsize=7)
    ax.set_title("Event revenue difference versus tuned scalar (AUD)")
    fig.colorbar(image, ax=ax, label="AUD")
    save(fig, "fig_v25_event_heatmap")


def tuning_figure() -> None:
    scalar = pd.read_csv(OUT / "v25_scalar_tuning.csv").sort_values("reserve_mwh")
    fig, ax1 = plt.subplots(figsize=(6.3, 3.6))
    ax1.plot(scalar.reserve_mwh, scalar["mean"], marker="o", color="#226b91", label="mean")
    ax1.plot(scalar.reserve_mwh, scalar.minimum, marker="s", color="#b96a19", label="minimum")
    ax1.set_xlabel("Scalar reserve R (MWh)")
    ax1.set_ylabel("Tuning-event revenue (AUD)")
    ax1.legend(frameon=False, fontsize=7)
    ax1.set_title("Pre-cutoff scalar-reserve tuning")
    save(fig, "fig_v25_scalar_tuning")

    rows = []
    for label, path in (
        ("discrete", OUT / "v25_discrete_validation.csv"),
        ("continuous", OUT / "v25_continuous_validation.csv"),
        ("learned", OUT / "v25_learned_validation.csv"),
    ):
        if path.exists():
            frame = pd.read_csv(path)
            for row in frame.head(3).itertuples(index=False):
                rows.append(dict(method=label, candidate=row.candidate, score=row.score))
    if rows:
        frame = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        positions = np.arange(len(frame))
        ax.bar(positions, frame.score, color=[COLORS.get(name, "#162c36") for name in frame.method])
        ax.set_xticks(positions, [f"{row.method}\n{row.candidate}" for row in frame.itertuples(index=False)], fontsize=6.5)
        ax.set_ylabel("Validation score (AUD)")
        ax.set_title("Ladder validation scores")
        save(fig, "fig_v25_ladder_validation")


def md_table(frame: pd.DataFrame, columns: list[str], rename: dict[str, str] | None = None) -> str:
    view = frame[columns].copy()
    if rename:
        view = view.rename(columns=rename)
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: f"{value:,.0f}")
    return view.to_markdown(index=False)


def write_tables(events: pd.DataFrame, daily: pd.DataFrame, paired: pd.DataFrame, tuning: dict) -> None:
    lines = []
    lines.append("# V25 generated tables\n")
    lines.append("## Frozen parameters\n")
    lines.append(
        f"- Hand value: base {tuning['hand_value']['base_value']:.1f}, scarcity "
        f"{tuning['hand_value']['scarcity_value']:.1f}.\n"
        f"- Tuned scalar reserve: {tuning['scalar']['reserve_mwh']:.1f} MWh.\n"
        f"- Discrete ladder: {tuning['discrete']['ladder']}.\n"
        f"- Continuous ladder: {tuning['continuous']['ladder']}.\n"
        f"- Learned-critic ladder: {tuning['learned_shield']['ladder']}.\n"
        f"- Quantile baseline: {tuning['quantile']}.\n"
        f"- Fixed threshold: {tuning['fixed']}.\n"
    )
    lines.append("## Event summary\n")
    columns = [
        "controller",
        "event_mean",
        "event_min",
        "event_total",
        "interval_weighted_mean",
        "stress_total",
        "calm_total",
        "spike_intervals",
        "spike_revenue_aud",
        "infeasible_intervals",
    ]
    summary = (
        events.groupby("controller")
        .apply(
            lambda group: pd.Series(
                dict(
                    event_mean=group.incremental_battery_aud.mean(),
                    event_min=group.incremental_battery_aud.min(),
                    event_total=group.incremental_battery_aud.sum(),
                    interval_weighted_mean=group.incremental_battery_aud.sum()
                    / group.steps.sum(),
                    stress_total=group[group.regime == "stress"].incremental_battery_aud.sum(),
                    calm_total=group[group.regime == "calm"].incremental_battery_aud.sum(),
                    spike_intervals=group.spike_intervals.sum(),
                    spike_revenue_aud=group.spike_revenue_aud.sum(),
                    infeasible_intervals=group.infeasible_intervals.sum(),
                )
            ),
            include_groups=False,
        )
        .reset_index()
    )
    lines.append(md_table(summary, columns))
    lines.append("\n## Daily summary\n")
    daily_summary = (
        daily.groupby("controller")
        .operating_aud.agg(["mean", "median", "min", lambda values: values.quantile(0.10), "std"])
        .reset_index()
    )
    daily_summary.columns = ["controller", "day_mean", "day_median", "day_min", "day_p10", "day_std"]
    lines.append(md_table(daily_summary, list(daily_summary.columns)))
    lines.append("\n## Paired daily differences versus tuned scalar\n")
    lines.append(md_table(paired, list(paired.columns)))
    TABLES.write_text("\n".join(lines) + "\n")


def main() -> None:
    style()
    tuning = json.loads((OUT / "v25_tuning.json").read_text())
    events = pd.read_csv(OUT / "v25_test_events.csv")
    daily = pd.read_csv(OUT / "v25_test_daily.csv")
    paired = pd.read_csv(OUT / "v25_paired_daily.csv")
    write_exposure_ledger()
    protocol_figure()
    frontier_figure(events)
    daily_figure(daily)
    event_heatmap(events)
    tuning_figure()
    write_tables(events, daily, paired, tuning)
    print("wrote V25 figures and tables")


if __name__ == "__main__":
    main()
