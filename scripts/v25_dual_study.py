"""V25 full-LP dual sensitivity study.

The V24 theory used one-step illustrative shadow prices.  This script uses the
actual reserve-row duals from the scenario LP and answers four questions:

1. When is a reserve row binding, and how large is its dual?
2. How do the full-LP duals compare with the one-step diagnostic
   (A - lambda(R))_+ and with a power-limited version of that diagnostic?
3. Do positive duals forecast future scarcity, or are they only a local
   sensitivity?
4. Does a finite difference of the full LP reproduce the HiGHS dual?

The finite-difference experiment is run on the tuned scalar reserve, where a
single reserve row can be perturbed without changing the ladder's monotonicity.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from solar_bidding.baseline_bids import GRID6
from solar_bidding.model import DT
from solar_bidding.scenario_lp import (
    extract_trailing_scenarios,
    solve_hypograph_continuation_scenario_lp_bid,
)

from v25_common import (
    OUT,
    POWER_MW,
    SPIKE_THRESHOLD,
    battery,
    hand_cuts,
    hand_marginal,
    load_critic,
    load_event,
    write_json,
)

FIG = OUT / "figures"
WEB = Path(__file__).resolve().parents[1] / "website/assets/v25_chronological"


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


def _hand_lambda(level: float, tuning: dict) -> float:
    return hand_marginal(
        level,
        float(tuning["hand_value"]["base_value"]),
        float(tuning["hand_value"]["scarcity_value"]),
    )


def _scenario_onestep(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    reserve: float,
    tuning: dict,
    *,
    learned: bool,
    critic,
) -> tuple[float, float, float]:
    """Scenario-average one-step gap at the maximum-dual floor.

    This is a diagnostic, not an identity for the shared reserve row.  It asks
    what the one-step gap would be if the max-dual floor were the marginal
    constraint in every scenario.
    """
    if reserve <= 0.0:
        return 0.0, 0.0, 0.0
    scenarios = extract_trailing_scenarios(
        frame, t, num_scenarios=48, include_tail_anchors=True
    )
    if learned:
        from v25_common import critic_marginals

        lam = float(critic_marginals(critic, frame, t, [reserve])[0])
    else:
        lam = _hand_lambda(reserve, tuning)
    bindable = (energy - reserve) * 0.94868 / DT < POWER_MW
    if not bindable:
        return 0.0, 0.0, 0.0
    values = np.asarray(
        [max(0.0, 0.94868 * (float(price) - 10.0) - lam) for price in scenarios],
        dtype=float,
    )
    return float(values.mean()), float(np.quantile(values, 0.90)), float(values.max())


def enrich_intervals(intervals: pd.DataFrame, tuning: dict) -> pd.DataFrame:
    intervals = intervals.copy()
    intervals["event"] = intervals["event"].astype(str)
    intervals["controller"] = intervals["controller"].astype(str)
    critic = None
    learned_loaded = False
    rows = []
    for event, group in intervals.groupby("event", sort=False):
        frame, _, _, _, _ = load_event(event)
        for controller, subgroup in group.groupby("controller", sort=False):
            learned = controller == "learned_shield"
            if learned and not learned_loaded:
                critic = load_critic(OUT / "checkpoints/critic_v25_seed_42.pt")
                learned_loaded = True
            for row in subgroup.itertuples(index=False):
                t = int(row.t)
                price = float(row.price)
                energy = float(row.energy_before_mwh)
                reserve = float(row.max_dual_reserve_mwh)
                lam = float(row.max_dual_lambda_aud_mwh)
                dual = float(row.max_dual_aud_mwh)
                A = 0.94868 * (price - 10.0)
                raw = max(0.0, A - lam) if np.isfinite(lam) and reserve > 0 else 0.0
                reference_reserve = (
                    reserve
                    if reserve > 0.0
                    else float(row.price_band_reserve_mwh)
                )
                power_limited = bool(
                    reference_reserve > 0.0
                    and (energy - reference_reserve) * 0.94868 / DT >= POWER_MW
                )
                above_floor = bool(row.max_dual_above_floor)
                one_step_pl = raw if not power_limited else 0.0
                mean_s, q90_s, max_s = _scenario_onestep(
                    frame, t, energy, reserve, tuning, learned=learned, critic=critic
                )
                horizon_1h = frame.RRP.iloc[t + 1 : t + 1 + 12].to_numpy(float)
                horizon_6h = frame.RRP.iloc[t + 1 : t + 1 + 72].to_numpy(float)
                horizon_24h = frame.RRP.iloc[t + 1 : t + 1 + 288].to_numpy(float)
                rows.append(
                    dict(
                        controller=controller,
                        event=event,
                        t=t,
                        timestamp=row.timestamp,
                        price=price,
                        energy_before_mwh=energy,
                        max_dual_reserve_mwh=reserve,
                        reference_reserve_mwh=reference_reserve,
                        max_dual_threshold=float(row.max_dual_threshold),
                        max_dual_aud_mwh=dual,
                        binding=bool(dual > 0.0),
                        tight=bool(int(row.n_tight_rows) > 0),
                        n_binding_rows=int(row.n_binding_rows),
                        n_tight_rows=int(row.n_tight_rows),
                        power_limited=power_limited,
                        above_floor=above_floor,
                        reserve_derivative_aud_mwh=dual if above_floor else 0.0,
                        max_dual_lambda_aud_mwh=lam,
                        market_A_aud_mwh=A,
                        one_step_raw_aud_mwh=raw,
                        one_step_power_limited_aud_mwh=one_step_pl,
                        one_step_scenario_mean_aud_mwh=mean_s,
                        one_step_scenario_q90_aud_mwh=q90_s,
                        one_step_scenario_max_aud_mwh=max_s,
                        future_max_price_1h=float(horizon_1h.max()) if len(horizon_1h) else np.nan,
                        future_max_price_6h=float(horizon_6h.max()) if len(horizon_6h) else np.nan,
                        future_max_price_24h=float(horizon_24h.max()) if len(horizon_24h) else np.nan,
                        future_spike_1h=bool(len(horizon_1h) and horizon_1h.max() >= SPIKE_THRESHOLD),
                        future_spike_6h=bool(len(horizon_6h) and horizon_6h.max() >= SPIKE_THRESHOLD),
                        future_spike_24h=bool(len(horizon_24h) and horizon_24h.max() >= SPIKE_THRESHOLD),
                    )
                )
    return pd.DataFrame(rows)


def _metrics(group: pd.DataFrame) -> dict:
    result = dict(
        intervals=int(len(group)),
        positive_dual_fraction=float((group.max_dual_aud_mwh > 0).mean()),
        binding_fraction=float((group.max_dual_aud_mwh > 0).mean()),
        tight_fraction=float(group.tight.mean()),
        power_limited_fraction=float(group.power_limited.mean()),
        above_floor_fraction=float(group.above_floor.mean()),
        mean_dual=float(group.max_dual_aud_mwh.mean()),
        median_dual=float(group.max_dual_aud_mwh.median()),
        p90_dual=float(group.max_dual_aud_mwh.quantile(0.90)),
        max_dual=float(group.max_dual_aud_mwh.max()),
        mean_reserve_derivative=float(group.reserve_derivative_aud_mwh.mean()),
        mean_one_step_raw=float(group.one_step_raw_aud_mwh.mean()),
        mean_one_step_power_limited=float(group.one_step_power_limited_aud_mwh.mean()),
        mean_one_step_scenario=float(group.one_step_scenario_mean_aud_mwh.mean()),
    )
    for label, column in (
        ("raw", "one_step_raw_aud_mwh"),
        ("power_limited", "one_step_power_limited_aud_mwh"),
        ("scenario", "one_step_scenario_mean_aud_mwh"),
    ):
        mask = np.isfinite(group.max_dual_aud_mwh) & np.isfinite(group[column])
        if mask.sum() > 2 and group.loc[mask, column].std() > 0:
            result[f"pearson_dual_vs_{label}"] = float(
                pearsonr(
                    group.loc[mask, "max_dual_aud_mwh"], group.loc[mask, column]
                ).statistic
            )
            result[f"spearman_dual_vs_{label}"] = float(
                spearmanr(
                    group.loc[mask, "max_dual_aud_mwh"], group.loc[mask, column]
                ).statistic
            )
            result[f"mae_dual_vs_{label}"] = float(
                np.mean(
                    np.abs(
                        group.loc[mask, "max_dual_aud_mwh"]
                        - group.loc[mask, column]
                    )
                )
            )
        else:
            result[f"pearson_dual_vs_{label}"] = float("nan")
            result[f"spearman_dual_vs_{label}"] = float("nan")
            result[f"mae_dual_vs_{label}"] = float("nan")
    return result


def _auc(group: pd.DataFrame, score: str, target: str) -> float:
    mask = group[target].notna() & group[score].notna()
    if mask.sum() == 0:
        return float("nan")
    labels = group.loc[mask, target].astype(bool)
    if labels.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(labels, group.loc[mask, score]))


def _finite_difference(
    enriched: pd.DataFrame, tuning: dict, rng: np.random.Generator
) -> pd.DataFrame:
    scalars = enriched[enriched.controller == "scalar"].copy()
    if scalars.empty or float(tuning["scalar"]["reserve_mwh"]) <= 0:
        return pd.DataFrame()
    binding_pool = scalars[scalars.binding & scalars.above_floor]
    slack_pool = scalars[(~scalars.binding) & scalars.above_floor]
    binding = binding_pool.sample(
        n=min(12, len(binding_pool)), random_state=int(rng.integers(1e9))
    )
    slack = slack_pool.sample(
        n=min(12, len(slack_pool)),
        random_state=int(rng.integers(1e9)),
    )
    selected = pd.concat([binding, slack], ignore_index=True)
    reserve0 = float(tuning["scalar"]["reserve_mwh"])
    base = float(tuning["hand_value"]["base_value"])
    scarcity = float(tuning["hand_value"]["scarcity_value"])
    bat = battery()
    rows = []
    for row in selected.itertuples(index=False):
        frame, _, _, _, _ = load_event(row.event)
        slopes, intercepts = hand_cuts(base, scarcity)
        t = int(row.t)
        energy = float(row.energy_before_mwh)

        def profit(reserve: float) -> float:
            sink = []
            solve_hypograph_continuation_scenario_lp_bid(
                frame,
                t,
                energy,
                bat,
                23200.0,
                slopes=slopes,
                intercepts=intercepts,
                beta_cvar=0.05,
                reserve_mwh=reserve,
                reserve_price_threshold=SPIKE_THRESHOLD,
                p_d_grid=np.asarray(GRID6, dtype=float),
                diagnostics_sink=sink,
            )
            return float(sink[0].get("lp_profit_aud", np.nan))

        h = 1e-3
        p0 = profit(reserve0)
        pm = profit(reserve0 - h)
        pp = profit(reserve0 + h)
        fd = (pm - p0) / h
        rows.append(
            dict(
                event=row.event,
                t=t,
                price=float(row.price),
                energy_before_mwh=energy,
                reserve_mwh=reserve0,
                max_dual_aud_mwh=float(row.max_dual_aud_mwh),
                finite_difference_aud_mwh=float(fd),
                relative_error=float(
                    abs(fd - row.max_dual_aud_mwh)
                    / max(1.0, abs(row.max_dual_aud_mwh))
                ),
                binding=bool(row.binding),
                above_floor=bool(row.above_floor),
                profit_at_R=p0,
                profit_at_R_minus_h=pm,
                profit_at_R_plus_h=pp,
            )
        )
    return pd.DataFrame(rows)


def build_figures(enriched: pd.DataFrame, finite: pd.DataFrame) -> None:
    style()
    controllers = ["scalar", "discrete", "continuous", "learned_shield"]
    colors = {
        "scalar": "#226b91",
        "discrete": "#b96a19",
        "continuous": "#267a62",
        "learned_shield": "#ae4937",
    }

    summary = json.loads((OUT / "v25_dual_summary.json").read_text())
    metrics = summary["controllers"]
    positions = np.arange(len(controllers))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
    axes[0].bar(
        positions - width / 2,
        [metrics[name]["positive_dual_fraction"] for name in controllers],
        width,
        label="positive dual",
        color="#226b91",
    )
    axes[0].bar(
        positions + width / 2,
        [metrics[name]["power_limited_fraction"] for name in controllers],
        width,
        label="power-limited",
        color="#b96a19",
    )
    axes[0].set_xticks(positions, controllers, rotation=20, fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Fraction of intervals")
    axes[0].set_title("(a) Binding and power-limited frequency")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].bar(
        positions - width / 2,
        [metrics[name]["mean_dual"] for name in controllers],
        width,
        label="mean dual",
        color="#267a62",
    )
    axes[1].bar(
        positions + width / 2,
        [metrics[name]["p90_dual"] for name in controllers],
        width,
        label="p90 dual",
        color="#7b5aa6",
    )
    axes[1].set_xticks(positions, controllers, rotation=20, fontsize=8)
    axes[1].set_ylabel("AUD/MWh")
    axes[1].set_title("(b) Dual magnitude")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "fig_v25_dual_box")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
    axes[0].bar(
        positions - width / 2,
        [metrics[name]["pearson_dual_vs_raw"] for name in controllers],
        width,
        label="current-price one-step",
        color="#ae4937",
    )
    axes[0].bar(
        positions + width / 2,
        [metrics[name]["pearson_dual_vs_scenario"] for name in controllers],
        width,
        label="scenario-average one-step",
        color="#226b91",
    )
    axes[0].set_xticks(positions, controllers, rotation=20, fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Pearson correlation with full-LP dual")
    axes[0].set_title("(a) Correlation")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].bar(
        positions - width / 2,
        [metrics[name]["mae_dual_vs_raw"] for name in controllers],
        width,
        label="current-price one-step",
        color="#ae4937",
    )
    axes[1].bar(
        positions + width / 2,
        [metrics[name]["mae_dual_vs_scenario"] for name in controllers],
        width,
        label="scenario-average one-step",
        color="#226b91",
    )
    axes[1].set_xticks(positions, controllers, rotation=20, fontsize=8)
    axes[1].set_ylabel("Mean absolute error (AUD/MWh)")
    axes[1].set_title("(b) Error")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "fig_v25_dual_vs_onestep")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
    for name in controllers:
        group = enriched[enriched.controller == name]
        if group.empty:
            continue
        axes[0].scatter(
            group.price,
            group.max_dual_aud_mwh,
            s=3,
            alpha=0.2,
            color=colors[name],
            label=name,
        )
        axes[1].scatter(
            group.energy_before_mwh,
            group.max_dual_aud_mwh,
            s=3,
            alpha=0.2,
            color=colors[name],
            label=name,
        )
    axes[0].set_xlabel("Interval price (AUD/MWh)")
    axes[0].set_ylabel("Full-LP dual (AUD/MWh)")
    axes[0].set_xscale("symlog", linthresh=100)
    axes[0].set_title("(a) Dual versus price")
    axes[1].set_xlabel("Energy before dispatch (MWh)")
    axes[1].set_ylabel("Full-LP dual (AUD/MWh)")
    axes[1].set_title("(b) Dual versus stored energy")
    axes[0].legend(frameon=False, fontsize=7, markerscale=3)
    save(fig, "fig_v25_dual_vs_state")

    # Binding-rate heatmap by price and SOC bucket.
    group = enriched[enriched.controller == "continuous"].copy()
    if not group.empty:
        group["price_bucket"] = pd.cut(
            group.price,
            bins=[-1e9, 0, 100, 300, 1000, 5000, 1e9],
            labels=["<0", "0-100", "100-300", "300-1000", "1000-5000", ">5000"],
        )
        group["soc_bucket"] = pd.cut(
            group.energy_before_mwh,
            bins=[-0.01, 2, 4, 6, 8, 10, 12, 16, 20.01],
            labels=["0-2", "2-4", "4-6", "6-8", "8-10", "10-12", "12-16", "16-20"],
        )
        heat = (
            group.groupby(["soc_bucket", "price_bucket"], observed=True)
            .binding.mean()
            .unstack(fill_value=0.0)
        )
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        image = ax.imshow(heat.to_numpy(float), aspect="auto", cmap="YlOrBr", vmin=0, vmax=1)
        ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(heat.index)), heat.index)
        ax.set_xlabel("Price bucket (AUD/MWh)")
        ax.set_ylabel("Energy bucket (MWh)")
        ax.set_title("Continuous shield: binding frequency")
        fig.colorbar(image, ax=ax, label="Binding frequency")
        save(fig, "fig_v25_binding_heatmap")

    # Forward-looking diagnostic.
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
    for name in ("scalar", "continuous", "learned_shield"):
        group = enriched[enriched.controller == name].copy()
        if group.empty:
            continue
        group["dual_bin"] = pd.qcut(
            group.max_dual_aud_mwh.rank(method="first"),
            q=min(10, len(group)),
            duplicates="drop",
        )
        binned = group.groupby("dual_bin", observed=True).agg(
            dual=("max_dual_aud_mwh", "median"),
            spike_probability=("future_spike_6h", "mean"),
            future_max_price=("future_max_price_6h", "median"),
        )
        axes[0].plot(
            binned.dual, binned.spike_probability, marker="o", label=name, color=colors[name]
        )
        axes[1].plot(
            binned.dual, binned.future_max_price, marker="o", label=name, color=colors[name]
        )
    axes[0].set_xlabel("Median dual in bin (AUD/MWh)")
    axes[0].set_ylabel("P(spike in next 6 h)")
    axes[0].set_title("(a) Dual and future spike probability")
    axes[1].set_xlabel("Median dual in bin (AUD/MWh)")
    axes[1].set_ylabel("Median future max price, 6 h")
    axes[1].set_title("(b) Dual and future scarcity")
    for ax in axes:
        ax.set_xscale("symlog", linthresh=1)
        ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v25_dual_forward")

    if not finite.empty:
        fig, ax = plt.subplots(figsize=(5.4, 4.4))
        ax.scatter(
            finite.max_dual_aud_mwh,
            finite.finite_difference_aud_mwh,
            c=np.where(finite.binding, "#ae4937", "#226b91"),
            s=28,
        )
        limit = max(
            1.0,
            float(
                max(
                    finite.max_dual_aud_mwh.max(),
                    finite.finite_difference_aud_mwh.max(),
                )
            ),
        )
        ax.plot([0, limit], [0, limit], color="#162c36", linestyle="--", linewidth=0.9)
        ax.set_xlabel("HiGHS reserve-row dual (AUD/MWh)")
        ax.set_ylabel("Finite difference of LP profit (AUD/MWh)")
        ax.set_title("Dual extraction validation")
        save(fig, "fig_v25_dual_finite_difference")


def build_timeline(enriched: pd.DataFrame) -> None:
    name = "continuous"
    group = enriched[(enriched.controller == name) & (enriched.event == "jan_2026")]
    if group.empty:
        group = enriched[enriched.controller == name]
        if group.empty:
            return
        event = str(group.event.iloc[0])
        group = group[group.event == event]
    else:
        event = "jan_2026"
    group = group.sort_values("t").reset_index(drop=True)
    group["timestamp"] = pd.to_datetime(group["timestamp"])
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 6.2), sharex=True, constrained_layout=True)
    axes[0].plot(group.timestamp, group.price, color="#162c36", linewidth=0.8)
    axes[0].set_ylabel("Price\n(AUD/MWh)")
    axes[0].set_yscale("symlog", linthresh=100)
    axes[0].set_title(f"V25 dual timeline: {event}, continuous shield")
    axes[1].plot(group.timestamp, group.energy_before_mwh, color="#226b91", linewidth=0.9)
    axes[1].plot(
        group.timestamp,
        group.max_dual_reserve_mwh,
        color="#b96a19",
        linewidth=0.9,
        linestyle="--",
        label="active floor",
    )
    axes[1].set_ylabel("Energy\n(MWh)")
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].plot(group.timestamp, group.max_dual_aud_mwh, color="#ae4937", linewidth=0.8)
    axes[2].set_ylabel("Reserve dual\n(AUD/MWh)")
    axes[2].set_xlabel("Timestamp")
    save(fig, "fig_v25_dual_timeline")


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    tuning = json.loads((OUT / "v25_tuning.json").read_text())
    intervals = pd.read_csv(OUT / "v25_test_duals.csv.gz")
    enriched = enrich_intervals(intervals, tuning)
    enriched.to_csv(OUT / "v25_dual_intervals.csv.gz", index=False, compression="gzip")

    rng = np.random.default_rng(20261108)
    finite = _finite_difference(enriched, tuning, rng)
    finite.to_csv(OUT / "v25_dual_finite_difference.csv", index=False)

    summary = dict(
        cutoff=tuning["cutoff"],
        controllers={},
        finite_difference=dict(
            n=int(len(finite)),
            mean_relative_error=float(finite.relative_error.mean()) if len(finite) else float("nan"),
            max_relative_error=float(finite.relative_error.max()) if len(finite) else float("nan"),
            correlation=float(
                pearsonr(
                    finite.max_dual_aud_mwh, finite.finite_difference_aud_mwh
                ).statistic
            )
            if len(finite) > 2
            else float("nan"),
        ),
    )
    for name, group in enriched.groupby("controller"):
        summary["controllers"][name] = _metrics(group)
        summary["controllers"][name]["auc_dual_future_spike_6h"] = _auc(
            group, "max_dual_aud_mwh", "future_spike_6h"
        )
        summary["controllers"][name]["auc_price_future_spike_6h"] = _auc(
            group, "price", "future_spike_6h"
        )
        summary["controllers"][name]["auc_onestep_future_spike_6h"] = _auc(
            group, "one_step_power_limited_aud_mwh", "future_spike_6h"
        )
        mask = group.future_max_price_6h.notna()
        summary["controllers"][name]["spearman_dual_future_max_price_6h"] = float(
            spearmanr(
                group.loc[mask, "max_dual_aud_mwh"],
                group.loc[mask, "future_max_price_6h"],
            ).statistic
        ) if mask.sum() > 2 else float("nan")

    write_json(OUT / "v25_dual_summary.json", summary)
    build_figures(enriched, finite)
    build_timeline(enriched)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
