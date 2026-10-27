"""Summarize the explicitly post-outcome forecast-channel interventions."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.forecast import COLS, LAGS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spike_forensics"
SOURCE = ROOT / "reports/inventory_value/inventory_june_2025"


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    spec = json.loads((OUT / "spec.json").read_text())
    summary = pd.read_csv(OUT / "replay_summary.csv")
    table = summary.pivot(index="variant", columns="method", values="value_aud").loc[
        spec["variants"]
    ]
    table["joint_minus_energy_aud"] = table.joint_nominal - table.energy_only
    table.to_csv(OUT / "paired_replay_values.csv")
    g = table.joint_minus_energy_aud
    decomposition = dict(
        forecast_gap_aud=g["forecast"],
        energy_truth_change_aud=g["p_truth"] - g["forecast"],
        reserve_truth_change_aud=g["q_truth"] - g["forecast"],
        interaction_aud=g["pq_truth"] - g["p_truth"] - g["q_truth"] + g["forecast"],
        both_truth_gap_aud=g["pq_truth"],
    )
    (OUT / "factorial_decomposition.json").write_text(
        json.dumps(decomposition, indent=2) + "\n"
    )
    refs = {
        m: pd.read_csv(SOURCE / f"{m}_none_trajectory.csv")
        for m in ["energy_only", "joint_nominal"]
    }
    a, j = refs["energy_only"], refs["joint_nominal"]
    ledger = pd.DataFrame(
        dict(
            offset=np.arange(len(a)),
            timestamp=a.timestamp,
            actual_p=a.price,
            actual_q=a.reserve_price,
            energy_soc=a.energy_before_mwh,
            joint_soc=j.energy_before_mwh,
            energy_discharge=a.discharge_mw,
            joint_discharge=j.discharge_mw,
            joint_reserve=j.enabled_reserve_mw,
            joint_minus_energy_cash_aud=j.reward_aud - a.reward_aud,
        )
    )
    ledger.to_csv(OUT / "full_week_interval_ledger.csv", index=False)
    ledger.nsmallest(12, "joint_minus_energy_cash_aud").to_csv(
        OUT / "largest_loss_intervals.csv", index=False
    )
    probes = pd.read_csv(OUT / "probes.csv")
    probes[
        (probes.offset.isin([1064, 1084, 1085, 1088]))
        & (probes.reference_state == "joint_nominal")
    ].to_csv(OUT / "key_matched_actions.csv", index=False)
    c = json.loads((ROOT / "configs/inventory_value.json").read_text())
    frame = pd.read_csv(ROOT / "data/expanded/inventory_june_2025/market.csv")
    frame.timestamp = pd.to_datetime(frame.timestamp)
    model = JointForecaster(frame, c)
    with np.load(SOURCE / "value_model.npz") as saved:
        np.testing.assert_allclose(
            model.initial_weights,
            saved["price_initial_weights"],
            atol=1e-10,
            rtol=1e-12,
        )
    names = [f"{col}_lag{lag}" for lag in LAGS for col in COLS] + [
        "clock_sin",
        "clock_cos",
        "weekday",
        "intercept",
    ]
    contributions = []
    for offset in spec["probe_offsets"]:
        x = model.design(frame, np.array([6048 + offset]))[0]
        for lead in [0, 12, 36, 71]:
            terms = x * model.weights[:, lead, 1]
            raw = float(terms.sum())
            for name, value in zip(names, terms, strict=True):
                contributions.append(
                    dict(
                        offset=offset,
                        lead=lead,
                        feature=name,
                        contribution_aud=value,
                        raw_reserve_prediction_aud=raw,
                        clipped_reserve_prediction_aud=float(np.clip(raw, 0, 20300)),
                    )
                )
    pd.DataFrame(contributions).to_csv(
        OUT / "reserve_forecast_linear_contributions.csv", index=False
    )
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(4, 1, figsize=(9, 8), sharex=True, layout="constrained")
    sl = slice(1050, 1101)
    xx = np.arange(1050, 1101)
    points = np.load(SOURCE / "value_model.npz")["points"]
    axs[0].plot(xx, a.price.iloc[sl], color="black", label="Actual energy")
    axs[0].plot(xx, points[sl, 0, 0], color="#0072B2", label="Issued current energy")
    axs[0].set_ylabel("Energy\nAUD/MWh")
    axs[0].legend(ncol=2, fontsize=8)
    axs[1].plot(xx, a.reserve_price.iloc[sl], color="black", label="Actual reserve")
    axs[1].plot(xx, points[sl, 0, 1], color="#D55E00", label="Issued current reserve")
    axs[1].set_ylabel("R6 capacity price\nAUD/(MW h)")
    axs[1].legend(ncol=2, fontsize=8)
    for m, color, label in [
        ("energy_only", "#0072B2", "Energy only"),
        ("joint_nominal", "#D55E00", "Joint nominal"),
    ]:
        axs[2].step(
            xx, refs[m].discharge_mw.iloc[sl], where="mid", color=color, label=label
        )
        axs[3].plot(xx, refs[m].energy_before_mwh.iloc[sl], color=color, label=label)
    axs[2].step(
        xx,
        j.enabled_reserve_mw.iloc[sl],
        where="mid",
        color="#009E73",
        linestyle=":",
        label="Joint reserve",
    )
    axs[2].set_ylabel("Power (MW)")
    axs[2].legend(ncol=3, fontsize=8)
    axs[3].set_ylabel("SOC (MWh)")
    ticks = [1056, 1068, 1080, 1092]
    axs[3].set_xticks(ticks, [a.timestamp.iloc[t][11:16] for t in ticks])
    axs[3].set_xlabel("26 June 2025, interval end in NEM time (UTC+10)")
    fig.suptitle("Post-outcome diagnosis: reserve allocation during the June spike")
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"event_trace.{ext}", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    labels = ["Issued p, q", "Actual p; issued q", "Issued p; actual q", "Actual p, q"]
    values = table.joint_minus_energy_aud.to_numpy()
    ax.barh(labels, values, color=["#777777", "#0072B2", "#009E73", "#CC79A7"])
    ax.axvline(0, color="black", lw=0.7)
    for i, v in enumerate(values):
        ax.annotate(
            f"{v:+,.0f}",
            (v, i),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
        )
    ax.set_xlim(min(values) - 1600, max(values) + 1600)
    ax.set_xlabel("Joint minus energy-only marked value (AUD)")
    ax.set_title(
        "Hindsight price-channel interventions; common 1,945 intervals\nSolar forecasts fixed; diagnostic oracles, not deployable methods",
        fontsize=10,
    )
    ax.invert_yaxis()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"channel_interventions.{ext}", dpi=300)
    plt.close(fig)
    print(table.to_string())
    print(decomposition)


if __name__ == "__main__":
    main()
