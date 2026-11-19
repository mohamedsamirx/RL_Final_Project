"""Generate the three vector plots used in the A1 review poster."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final/figures"


def main():
    data = json.loads((ROOT / "website/v49_data.json").read_text())
    events = np.genfromtxt(ROOT / "website/downloads/v49_events14.csv",
                           delimiter=",", names=True, dtype=None, encoding="utf-8")
    navy, teal, rust = "#183d59", "#007b73", "#a2412a"
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "v49-poster",
                         "axes.labelcolor": navy, "text.color": navy})

    def plot():
        return plt.subplots(figsize=(8.6, 3.25), layout="constrained")

    def save(fig, name):
        path = OUT / f"poster_review_{name}.svg"
        fig.savefig(path, metadata={"Date": None})
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        plt.close(fig)

    delta = data["battery"]["delta_mwh"]
    energy = np.linspace(15.86, 16.55, 800)
    fig, ax = plot()
    ax.axvspan(16, 16 + delta, color="#dff2ed")
    for reserve, label, color, style in [
        (16, "Fixed 16 MWh", navy, "-"),
        (16 - 4 * np.maximum(energy - 16, 0), "State-dependent", teal, "--"),
    ]:
        ax.plot(energy, np.minimum(delta, np.maximum(energy - reserve, 0)),
                lw=2.8, color=color, ls=style, label=label)
    ax.set(xlabel="Stored energy (MWh)", ylabel="Effective allowance (MWh)")
    ax.text(16.22, .065, "0.4392 MWh layer", ha="center", color=teal, weight="bold")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "boundary")

    fig, ax = plot()
    offsets = np.linspace(-.14, .14, len(events))
    for y, field, name, color in [
        (1, "rule_minus_scalar_aud", "Fixed 16 MWh", navy),
        (0, "rule_minus_constant_aud", "Tuned 15.80 MWh", teal),
    ]:
        values = events[field]
        order = np.argsort(values)
        ax.scatter(values[order], y + offsets, s=43, color=color, alpha=.64, label=name)
        ax.scatter(values.mean(), y, marker="D", s=96, color=color, edgecolors="white",
                   linewidths=1.4, zorder=3)
    ax.axvline(0, color="#798b98", lw=1)
    ax.set(yticks=[0, 1], yticklabels=["Tuned 15.80", "Fixed 16"],
           ylim=(-.45, 1.45), xlabel="State-dependent rule minus baseline (AUD/event)")
    ax.grid(axis="x", alpha=.2)
    save(fig, "events")

    fig, ax = plot()
    for key, label, color in [("t443", "Step 443", rust), ("t516", "Step 516", teal)]:
        case = data["counterfactuals"][key]
        intervention, reference = case["intervention"], case["reference"]
        value = (np.asarray(intervention["cumulative"]) - np.asarray(reference["cumulative"])
                 + case["terminal_mark_aud"] *
                 (np.asarray(intervention["energy"]) - np.asarray(reference["energy"])))
        hours = np.arange(1, len(value) + 1) / 12
        ax.plot(hours, value, lw=2.1, color=color, label=label)
        ax.scatter(hours[-1], value[-1], color=color, s=42, zorder=3)
    ax.axhline(0, color="#798b98", lw=1)
    ax.set(xlabel="Hours after changing the bid", ylabel="Value difference (AUD)")
    ax.legend(loc="center right", frameon=False)
    save(fig, "counterfactual")


if __name__ == "__main__":
    main()
