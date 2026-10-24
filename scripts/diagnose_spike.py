"""Exploratory October diagnosis; validation-only planner sensitivity."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from solar_bidding.experiments import ridge_cube, simulate
from solar_bidding.forecast import COLS, DirectRidge
from solar_bidding.model import Battery, DT, optimize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/diagnostics"


def economic_value(plan, prices, reserves, b, terminal):
    return float(
        DT
        * (
            prices @ plan[:, 3]
            + reserves @ plan[:, 4]
            - b.degradation_aud_mwh * (plan[:, 0] + plan[:, 1]).sum()
        )
        + terminal * plan[-1, 5]
    )


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    frame = pd.read_csv(ROOT / "data/processed/market.csv")
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    old = pd.read_csv(ROOT / "reports/archive/pilot_v1/trajectories.csv")
    old["timestamp"] = pd.to_datetime(old.timestamp)
    meta = json.loads((ROOT / "reports/archive/pilot_v1/run_metadata.json").read_text())
    b = Battery(**meta["config"]["battery"])
    train = 2304
    val = 2880
    end = 4032
    terminal = meta["terminal_aud_mwh"]
    model = DirectRidge(24, meta["selected_alpha"]).fit(frame, val)
    cube = ridge_cube(model, frame, val, end)
    event_start = pd.Timestamp("2026-10-12 13:00:00+10:00")
    event_end = pd.Timestamp("2026-10-12 17:00:00+10:00")
    event = old[
        (old.market == "solar_reserve") & old.timestamp.between(event_start, event_end)
    ].copy()
    event.to_csv(OUT / "event_trajectories.csv", index=False)
    summaries = []
    for method, group in old[old.market == "solar_reserve"].groupby("method"):
        spikes = group[group.price > 1000]
        summaries.append(
            {
                "method": method,
                "spike_intervals": len(spikes),
                "empty_at_spike": int((spikes.energy_before_mwh < 1e-5).sum()),
                "mean_energy_before_spikes_mwh": float(spikes.energy_before_mwh.mean()),
                "battery_spike_cash_aud": float(
                    ((spikes.discharge_mw - spikes.charge_mw) * spikes.price * DT).sum()
                ),
                "charge_cost_at_spikes_aud": float(
                    (spikes.charge_mw * spikes.price * DT).sum()
                ),
                "spike_total_cash_aud": float(spikes.reward_aud.sum()),
            }
        )
    pd.DataFrame(summaries).to_csv(OUT / "spike_inventory.csv", index=False)
    snapshots = []
    curves = []
    for timestamp in [
        "2026-10-12 13:40:00+10:00",
        "2026-10-12 14:20:00+10:00",
        "2026-10-12 14:30:00+10:00",
        "2026-10-12 15:35:00+10:00",
    ]:
        t = int(frame.index[frame.timestamp == pd.Timestamp(timestamp)][0])
        pred = cube[t - val]
        actual = frame[COLS].iloc[t : t + 24].to_numpy()
        for step in range(24):
            curves.append(
                {
                    "origin": timestamp,
                    "lead": step,
                    "target": str(frame.timestamp.iloc[t + step]),
                    "forecast_price": pred[step, 0],
                    "actual_price": actual[step, 0],
                }
            )
        for method in ["rule", "ridge_mpc", "persistence_mpc", "seasonal_mpc"]:
            row = old[
                (old.market == "solar_reserve")
                & (old.method == method)
                & (old.timestamp == pd.Timestamp(timestamp))
            ].iloc[0]
            snapshots.append(
                {
                    "timestamp": timestamp,
                    "method": method,
                    "actual_price": row.price,
                    "ridge_first_forecast": pred[0, 0],
                    "ridge_forecast_max": pred[:, 0].max(),
                    "energy_before_mwh": row.energy_before_mwh,
                    "charge_mw": row.charge_mw,
                    "discharge_mw": row.discharge_mw,
                }
            )
    pd.DataFrame(snapshots).to_csv(OUT / "decision_snapshots.csv", index=False)
    curves = pd.DataFrame(curves)
    curves.to_csv(OUT / "forecast_curves.csv", index=False)
    # Controlled subproblem: equal forecast value with either immediate or postponed discharge.
    t = int(
        frame.index[frame.timestamp == pd.Timestamp("2026-10-12 14:30:00+10:00")][0]
    )
    state = float(
        old[
            (old.market == "solar_reserve")
            & (old.method == "persistence_mpc")
            & (old.timestamp == frame.timestamp.iloc[t])
        ].energy_before_mwh.iloc[0]
    )
    flat = np.tile(frame[COLS].iloc[t - 1].to_numpy(), (24, 1))
    prices, reserves, solar = flat.T
    plans = {
        "original": optimize(b, state, prices, reserves, solar, terminal, True),
        "forced_first_discharge": optimize(
            b, state, prices, reserves, solar, terminal, True, first_discharge_mw=10.0
        ),
        "lexicographic": optimize(
            b, state, prices, reserves, solar, terminal, True, tie_break=True
        ),
    }
    degeneracy = {
        name: {
            "first_discharge_mw": float(plan[0, 1]),
            "first_charge_mw": float(plan[0, 0]),
            "economic_plan_value_aud": economic_value(
                plan, prices, reserves, b, terminal
            ),
        }
        for name, plan in plans.items()
    }
    (OUT / "postponement_check.json").write_text(
        json.dumps(degeneracy, indent=2) + "\n"
    )
    # Sweep only the old validation block. Evaluation inventory value is common
    # and estimated from TRAIN, not changed along with the planning multiplier.
    common = float(frame.RRP.iloc[:train].median())
    grid = []
    for horizon in [12, 24, 72]:
        fitted = DirectRidge(horizon, 100.0).fit(frame, train)
        forecasts = ridge_cube(fitted, frame, train, val)
        for multiplier in [0.5, 1.0, 1.5]:
            _, metrics = simulate(
                frame,
                train,
                val,
                b,
                horizon,
                common,
                multiplier,
                cube=forecasts,
                reserve=True,
            )
            grid.append(metrics)
            print(
                "October validation",
                horizon,
                multiplier,
                round(metrics["net_value_aud"], 2),
                flush=True,
            )
            pd.DataFrame(grid).to_csv(OUT / "validation_sensitivity.csv", index=False)
    # Original untouched decisions are preserved; the new tie rule is an exploratory
    # comparator here, and is frozen before running the new historical holdouts.
    tie_tr, tie_metrics = simulate(
        frame,
        val,
        end,
        b,
        24,
        terminal,
        kind="persistence",
        reserve=True,
        tie_break=True,
    )
    tie_tr.to_csv(OUT / "persistence_tie_trajectory.csv", index=False)
    (OUT / "persistence_tie_metrics.json").write_text(
        json.dumps(tie_metrics, indent=2) + "\n"
    )
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    source = frame[frame.timestamp.between(event_start, event_end)]
    axes[0].plot(source.timestamp, source.RRP, color="black")
    axes[0].set_ylabel("Price AUD/MWh")
    for method in ["rule", "ridge_mpc", "persistence_mpc", "perfect_foresight"]:
        group = event[event.method == method]
        axes[1].plot(group.timestamp, group.energy_before_mwh, label=method)
        axes[2].step(
            group.timestamp,
            group.discharge_mw - group.charge_mw,
            where="mid",
            label=method,
        )
        axes[3].plot(group.timestamp, group.reward_aud.cumsum(), label=method)
    axes[1].set_ylabel("Energy before (MWh)")
    axes[2].set_ylabel("Battery net MW")
    axes[3].set_ylabel("Event cash AUD")
    axes[1].legend(ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "figures/spike_audit.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (origin, group) in zip(axes.ravel(), curves.groupby("origin", sort=False)):
        ax.plot(
            group.lead * 5, group.actual_price, label="actual (unavailable at origin)"
        )
        ax.plot(group.lead * 5, group.forecast_price, label="ridge forecast")
        ax.set_title(origin[11:16] + " AEST")
        ax.set_xlabel("Lead minutes")
        ax.set_ylabel("AUD/MWh")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figures/forecasts.png", dpi=160)
    plt.close(fig)
    pivot = pd.DataFrame(grid).pivot(
        index="planning_multiplier", columns="horizon", values="net_value_aud"
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(pivot.to_numpy(), aspect="auto")
    ax.set_xticks(range(3), [1, 2, 6])
    ax.set_yticks(range(3), pivot.index)
    ax.set_xlabel("Planning horizon (hours)")
    ax.set_ylabel("Planning terminal multiplier")
    fig.colorbar(im, ax=ax, label="Validation net value AUD")
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{pivot.iloc[i, j]:,.0f}",
                ha="center",
                va="center",
                color="white",
            )
    fig.tight_layout()
    fig.savefig(OUT / "figures/validation_sensitivity.png", dpi=160)
    plt.close(fig)
    print("Diagnostics complete", flush=True)


if __name__ == "__main__":
    main()
