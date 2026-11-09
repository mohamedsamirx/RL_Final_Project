"""Build V25.3 figures and tables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v25_common import EVENT_REGIME, EVENTS, TEST_EVENTS
from report_v25 import DISPLAY, style

V253_OUT = Path(__file__).resolve().parents[1] / "reports/v25_3"
FIG = V253_OUT / "figures"
WEB = Path(__file__).resolve().parents[1] / "website/assets/v25_3"
TABLES = V253_OUT / "v25_3_tables.md"

V253_DISPLAY = {
    **DISPLAY,
    "learned_ensemble": "Learned ensemble + shield",
    "dc_static": "Static ensemble shield",
    "dc_pcis": "DC-PCIS (full)",
    "dc_dual_only": "DC-PCIS (dual only)",
    "dc_price_only": "DC-PCIS (price only)",
    "learned_seed_42": "Learned seed 42",
    "learned_seed_43": "Learned seed 43",
    "learned_seed_44": "Learned seed 44",
    "learned_seed_45": "Learned seed 45",
    "learned_seed_46": "Learned seed 46",
    "prior_v24_curve": "Prior V24 curve (exposed)",
    "prior_critic_prior_curve": "Prior critic + prior curve (exposed)",
}
V253_ORDER = [
    "scalar",
    "discrete",
    "continuous",
    "quantile",
    "fixed_threshold",
    "learned_ensemble",
    "learned_seed_42",
    "learned_seed_43",
    "learned_seed_44",
    "learned_seed_45",
    "learned_seed_46",
    "dc_static",
    "dc_pcis",
    "dc_dual_only",
    "dc_price_only",
    "prior_v24_curve",
    "prior_critic_prior_curve",
    "no_shield",
    "no_shield_risk",
]


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(WEB / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def protocol_figure() -> None:
    role_color = {
        "train": "#226b91",
        "baseline_validation": "#b96a19",
        "shield_validation": "#ae4937",
        "test": "#267a62",
    }
    rows = []
    for name, spec in EVENTS.items():
        if name in ("jan_2025", "apr_2025"):
            role = "train"
        elif name in ("jun_2025", "jul_2025"):
            role = "baseline_validation"
        elif name in ("feb_2025", "oct_2025"):
            role = "shield_validation"
        elif spec["role"] == "test":
            role = "test"
        else:
            continue
        start = pd.Timestamp(spec["start"], tz="Etc/GMT-10")
        end = start + pd.Timedelta(minutes=5 * int(spec["steps"]))
        rows.append(
            dict(
                event=name,
                label=spec["label"],
                role=role,
                start=start,
                end=end,
            )
        )
    frame = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for index, row in frame.iterrows():
        ax.barh(
            index,
            mdates.date2num(row.end) - mdates.date2num(row.start),
            left=mdates.date2num(row.start),
            height=0.55,
            color=role_color[row.role],
            alpha=0.85,
        )
        marker = " ★" if row.event == "feb_2025" else ""
        ax.text(
            mdates.date2num(row.start),
            index + 0.34,
            f"{row.label}{marker}",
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
    ax.set_title("V25.3 protocol: severe February shield validation")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=role_color[role], alpha=0.85)
        for role in role_color
    ]
    ax.legend(
        handles,
        ["Train", "Baseline validation", "Shield validation", "Test"],
        frameon=False,
        loc="lower right",
    )
    save(fig, "fig_v25_3_protocol")


def frontier_figure(events: pd.DataFrame) -> None:
    names = [
        "scalar",
        "continuous",
        "discrete",
        "learned_ensemble",
        "dc_static",
        "dc_pcis",
        "dc_dual_only",
        "dc_price_only",
        "prior_v24_curve",
    ]
    names = [name for name in names if name in events.controller.unique()]
    colors = {
        "scalar": "#226b91",
        "continuous": "#267a62",
        "discrete": "#b96a19",
        "learned_ensemble": "#ae4937",
        "dc_static": "#c98b2e",
        "dc_pcis": "#7b5aa6",
        "dc_dual_only": "#5f4a86",
        "dc_price_only": "#9b8ac4",
        "prior_v24_curve": "#b3a369",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), constrained_layout=True)
    for name in names:
        group = events[events.controller == name]
        stress = group[group.regime == "stress"].incremental_battery_aud.sum()
        calm = group[group.regime == "calm"].incremental_battery_aud.sum()
        axes[0].scatter(
            group.incremental_battery_aud.mean(),
            group.incremental_battery_aud.min(),
            s=80,
            color=colors[name],
            label=V253_DISPLAY.get(name, name),
        )
        axes[1].scatter(
            stress,
            calm,
            s=80,
            color=colors[name],
            label=V253_DISPLAY.get(name, name),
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
    save(fig, "fig_v25_3_frontier")


def daily_figure(daily: pd.DataFrame) -> None:
    names = [name for name in V253_ORDER if name in daily.controller.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), constrained_layout=True)
    data = [daily[daily.controller == name].operating_aud.to_numpy(float) for name in names]
    axes[0].boxplot(
        data, tick_labels=[V253_DISPLAY.get(name, name) for name in names], showfliers=False
    )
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
            np.full(len(diff), names.index(name))
            + np.random.default_rng(1).normal(0, 0.05, len(diff)),
            diff,
            s=7,
            alpha=0.45,
            color="#53666c",
        )
    axes[1].axhline(0, color="#162c36", linewidth=0.7)
    axes[1].set_xticks(
        range(len(names)),
        [V253_DISPLAY.get(name, name) for name in names],
        rotation=28,
        fontsize=7,
    )
    axes[1].set_yscale("symlog", linthresh=1000)
    axes[1].set_ylabel("Daily difference vs tuned scalar (AUD, symlog)")
    axes[1].set_title("(b) Paired daily differences")
    save(fig, "fig_v25_3_daily")


def event_heatmap(events: pd.DataFrame) -> None:
    test_order = [name for name in TEST_EVENTS if name in events.event.unique()]
    controllers = [
        "discrete",
        "continuous",
        "learned_ensemble",
        "dc_static",
        "dc_pcis",
        "dc_dual_only",
        "dc_price_only",
        "prior_v24_curve",
    ]
    controllers = [name for name in controllers if name in events.controller.unique()]
    pivot = events.pivot(index="controller", columns="event", values="incremental_battery_aud")
    scalar = pivot.loc["scalar"]
    diff = pivot.loc[controllers].sub(scalar, axis=1)
    diff = diff[[event for event in test_order if event in diff.columns]]
    fig, ax = plt.subplots(figsize=(10.4, 3.6))
    limit = float(np.nanmax(np.abs(diff.to_numpy(float))))
    image = ax.imshow(diff.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(diff.shape[1]), diff.columns, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(
        range(diff.shape[0]), [V253_DISPLAY.get(name, name) for name in diff.index], fontsize=7
    )
    ax.set_title("V25.3 event revenue difference versus tuned scalar (AUD)")
    fig.colorbar(image, ax=ax, label="AUD")
    save(fig, "fig_v25_3_event_heatmap")


def tuning_figure() -> None:
    scalar = pd.read_csv(V253_OUT / "v25_3_scalar_tuning.csv").sort_values("reserve_mwh")
    fig, ax1 = plt.subplots(figsize=(6.3, 3.6))
    ax1.plot(scalar.reserve_mwh, scalar["mean"], marker="o", color="#226b91", label="mean")
    ax1.plot(scalar.reserve_mwh, scalar.minimum, marker="s", color="#b96a19", label="minimum")
    ax1.set_xlabel("Scalar reserve R (MWh)")
    ax1.set_ylabel("Baseline-event revenue (AUD)")
    ax1.legend(frameon=False, fontsize=7)
    ax1.set_title("V25.3 pre-cutoff scalar-reserve tuning")
    save(fig, "fig_v25_3_scalar_tuning")

    rows = []
    for label, path in (
        ("discrete", V253_OUT / "v25_3_discrete_validation.csv"),
        ("continuous", V253_OUT / "v25_3_continuous_validation.csv"),
        ("ensemble", V253_OUT / "v25_3_learned_ensemble.csv"),
    ):
        if path.exists():
            frame = pd.read_csv(path)
            for row in frame.head(3).itertuples(index=False):
                rows.append(dict(method=label, candidate=row.candidate, score=row.score))
    if rows:
        frame = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        positions = np.arange(len(frame))
        ax.bar(positions, frame.score, color="#226b91")
        ax.set_xticks(
            positions,
            [f"{row.method}\n{row.candidate}" for row in frame.itertuples(index=False)],
            fontsize=6.5,
        )
        ax.set_ylabel("Shield-validation score (AUD)")
        ax.set_title("V25.3 Feb/Oct shield validation")
        save(fig, "fig_v25_3_ladder_validation")


def write_tables(events: pd.DataFrame, daily: pd.DataFrame, paired: pd.DataFrame, tuning: dict) -> None:
    lines = ["# V25.3 generated tables\n"]
    lines.append("## Frozen parameters\n")
    lines.append(
        f"- Hand value: base {tuning['hand_value']['base_value']:.1f}, scarcity "
        f"{tuning['hand_value']['scarcity_value']:.1f}.\n"
        f"- Scalar reserve: {tuning['scalar']['reserve_mwh']:.1f} MWh.\n"
        f"- Discrete ladder: {tuning['discrete']['ladder']}.\n"
        f"- Continuous ladder: {tuning['continuous']['ladder']}.\n"
        f"- Quantile: {tuning['quantile']}.\n"
        f"- Fixed: {tuning['fixed']}.\n"
    )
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
                    infeasible_intervals=group.infeasible_intervals.sum(),
                )
            ),
            include_groups=False,
        )
        .reset_index()
    )
    columns = [
        "controller",
        "event_mean",
        "event_min",
        "event_total",
        "interval_weighted_mean",
        "stress_total",
        "calm_total",
        "spike_intervals",
        "infeasible_intervals",
    ]
    lines.append("## Event summary\n")
    lines.append(md_table_precise(summary, columns))
    lines.append("\n## Daily summary\n")
    daily_summary = (
        daily.groupby("controller")
        .operating_aud.agg(["mean", "median", "min", lambda values: values.quantile(0.10), "std"])
        .reset_index()
    )
    daily_summary.columns = ["controller", "day_mean", "day_median", "day_min", "day_p10", "day_std"]
    lines.append(md_table_precise(daily_summary, list(daily_summary.columns)))
    lines.append("\n## Paired differences versus tuned scalar\n")
    lines.append(md_table_precise(paired, list(paired.columns)))
    ablation_path = V253_OUT / "v25_3_ablation_paired.csv"
    if ablation_path.exists():
        lines.append("\n## Predeclared ablation contrasts\n")
        ablations = pd.read_csv(ablation_path)
        lines.append(md_table_precise(ablations, list(ablations.columns)))
    seed_path = V253_OUT / "v25_3_seed_test_summary.csv"
    if seed_path.exists():
        lines.append("\n## Multi-seed learned shield on the test panel\n")
        seeds = pd.read_csv(seed_path)
        lines.append(md_table_precise(seeds, list(seeds.columns)))
        lines.append(
            "\nSeed-mean event mean: {:.1f} AUD (SD {:.1f}); stress total "
            "{:.1f} (SD {:.1f}); calm total {:.1f} (SD {:.1f}).\n".format(
                seeds.event_mean.mean(),
                seeds.event_mean.std(ddof=1),
                seeds.stress_total.mean(),
                seeds.stress_total.std(ddof=1),
                seeds.calm_total.mean(),
                seeds.calm_total.std(ddof=1),
            )
        )
    dc_path = V253_OUT / "v25_3_dc_tuning.json"
    if dc_path.exists():
        dc = json.loads(dc_path.read_text())
        lines.append("\n## DC-PCIS configurations\n")
        rows = []
        for key in ("static", "full", "dual_only", "price_only"):
            item = dc[key]
            rows.append(
                dict(
                    method=key,
                    mode=item.get("mode", "static"),
                    kappa=item.get("kappa", 0.0),
                    eta=item.get("eta", 0.0),
                    cadence=item.get("cadence", 0),
                    step_cap=item.get("step_cap", 0.0),
                    gamma=item.get("gamma", 0.0),
                    max_delta=item.get("max_delta", 0.0),
                    validation_score=item.get("validation_score", float("nan")),
                )
            )
        lines.append(md_table_precise(pd.DataFrame(rows), list(rows[0].keys())))
    diag_path = V253_OUT / "v25_3_dc_diagnostics.json"
    if diag_path.exists():
        diag = json.loads(diag_path.read_text())
        lines.append("\n## DC-PCIS update diagnostics\n")
        rows = []
        for name, item in diag.items():
            rows.append(
                dict(
                    controller=name,
                    updated_fraction=item["update_fraction"],
                    effective_updates=item["effective_updates"],
                    effective_update_fraction=item["effective_update_fraction"],
                    effective_interval_fraction=item["effective_interval_fraction"],
                    mean_abs_update=item["mean_abs_update"],
                    tighten_fraction=item["tighten_fraction"],
                    relax_fraction=item["relax_fraction"],
                    mean_reference=item["mean_reference"],
                    mean_risk_premium=item["mean_risk_premium"],
                    positive_gap_fraction=item["positive_gap_fraction"],
                )
            )
        lines.append(md_table_precise(pd.DataFrame(rows), list(rows[0].keys())))
    TABLES.write_text("\n".join(lines) + "\n")


def _cell(value, column: str) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        if column in {"kappa", "eta", "step_cap", "gamma", "max_delta"}:
            return f"{float(value):g}"
        if column == "mean_abs_update":
            return f"{float(value):.4f}"
        if column in {"mean_reference", "mean_risk_premium"}:
            return f"{float(value):.2f}"
        if (
            "rate" in column
            or "fraction" in column
            or column.endswith("_p")
            or "holm" in column
        ):
            return f"{float(value):.3f}"
        return f"{float(value):,.0f}"
    return str(value)


def md_table_precise(frame: pd.DataFrame, columns: list[str]) -> str:
    view = frame[columns].copy()
    for column in view.columns:
        view[column] = view[column].map(lambda value: _cell(value, column))
    return view.to_markdown(index=False)


def write_exposure_ledger() -> None:
    from v25_common import EVENT_EXPOSURE

    roles = {
        "jan_2025": "train",
        "apr_2025": "train",
        "jun_2025": "baseline_validation",
        "jul_2025": "baseline_validation",
        "feb_2025": "shield_validation",
        "oct_2025": "shield_validation",
        "sep_2025": "retired",
    }
    rows = []
    for name, spec in EVENTS.items():
        role = roles.get(name)
        if role is None and spec["role"] == "test":
            role = "test"
        if role is None:
            continue
        exposure = EVENT_EXPOSURE.get(name, "")
        if name == "feb_2025":
            exposure = (
                "V24 train; V25.2 train/critic; V25.3 severe shield validation; "
                "excluded from V25.3 critic training and baseline tuning"
            )
        if name == "sep_2025":
            exposure = "V25.2 shield validation; retired in V25.3"
        start = pd.Timestamp(spec["start"], tz="Etc/GMT-10")
        end = start + pd.Timedelta(minutes=5 * int(spec["steps"]))
        rows.append(
            dict(
                event=name,
                label=spec["label"],
                v25_3_role=role,
                regime=role if role != "test" else EVENT_REGIME.get(name, spec["role"]),
                start=start.isoformat(),
                end=end.isoformat(),
                intervals=int(spec["steps"]),
                source=spec["path"],
                prior_exposure=exposure,
            )
        )
    frame = pd.DataFrame(rows).sort_values("start")
    frame.to_csv(V253_OUT / "v25_3_exposure_ledger.csv", index=False)
    (V253_OUT / "v25_3_exposure_ledger.md").write_text(
        frame.to_markdown(index=False) + "\n"
    )


def main() -> None:
    style()
    write_exposure_ledger()
    tuning = json.loads((V253_OUT / "v25_3_tuning.json").read_text())
    events = pd.read_csv(V253_OUT / "v25_3_test_events.csv")
    daily = pd.read_csv(V253_OUT / "v25_3_test_daily.csv")
    paired = pd.read_csv(V253_OUT / "v25_3_paired_daily.csv")
    protocol_figure()
    frontier_figure(events)
    daily_figure(daily)
    event_heatmap(events)
    tuning_figure()
    write_tables(events, daily, paired, tuning)
    print("wrote V25.3 figures and tables")


if __name__ == "__main__":
    main()
