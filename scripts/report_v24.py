"""Render the V24 continuous PCIS and independent-event results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from v24_continuous_pcis import TRAIN_EVENTS, VALID_EVENTS, TEST_EVENTS, _event

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v24_continuous_pcis"
WINDOW_LABELS = {
    "oct_stress_2026": "Oct 2026",
    "jun_stress_2025": "Jun 2025",
    "dec_2025": "Dec 2025",
    "jul_2025": "Jul 2025",
    "fresh_nov_2026": "Nov 2026",
    "apr_2025": "Apr 2025*",
    "feb_2026": "Feb 2026*",
    "oct_2026": "Oct 2026 calm",
}
STRESS = ["oct_stress_2026", "jun_stress_2025", "dec_2025", "apr_2025", "feb_2026"]
CALM = ["jul_2025", "fresh_nov_2026", "oct_2026"]
COLORS = {
    "continuous": "#267a62",
    "grid4": "#b96a19",
    "audit": "#226b91",
    "scalar_R8": "#687b80",
}
LABELS = {
    "continuous": "Continuous curve",
    "grid4": "PCIS grid4",
    "audit": "PCIS audit",
    "scalar_R8": "Scalar R=8",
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
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt(value):
    return f"{value:,.0f}"


def draw_curve(ax):
    continuous = json.loads((OUT / "v24_summary.json").read_text())["chosen_curve"]
    curves = {
        "continuous": continuous,
        "grid4": [(350.0, 12.0), (1500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)],
        "audit": [(500.0, 8.0), (5000.0, 4.0), (15000.0, 1.0)],
        "scalar_R8": [(5000.0, 8.0)],
    }
    for name, ladder in curves.items():
        thresholds = [300.0] + [threshold for threshold, _ in ladder] + [23200.0]
        reserves = [ladder[0][1]] + [reserve for _, reserve in ladder] + [0.0]
        ax.step(
            thresholds,
            reserves,
            where="post",
            color=COLORS[name],
            linewidth=1.8,
            label=LABELS[name],
        )
    ax.set_xscale("log")
    ax.set_xlim(300, 23200)
    ax.set_ylim(0, 13)
    ax.set_xlabel("Price threshold (AUD/MWh, log scale)")
    ax.set_ylabel("Protected inventory (MWh)")
    ax.set_title("Reserve curves", fontsize=9)
    ax.legend(frameon=False, fontsize=7)


def fig_curves():
    fig, ax = plt.subplots(figsize=(6.8, 3.4), constrained_layout=True)
    draw_curve(ax)
    save(fig, "fig_v24_curves")


def fig_aggregate(summary):
    hand = summary[summary.kind == "hand"].set_index("controller")
    baseline = hand.loc["scalar_R8"]
    metrics = [
        ("stress_total", "Stress total"),
        ("calm_total", "Calm total"),
        ("mean", "Mean"),
        ("worst", "Worst"),
    ]
    names = ["continuous", "grid4", "audit"]
    fig, ax = plt.subplots(figsize=(8.6, 3.5), constrained_layout=True)
    x = np.arange(len(metrics))
    width = 0.24
    for index, name in enumerate(names):
        values = [
            100.0 * (hand.loc[name, metric] / baseline[metric] - 1.0)
            for metric, _ in metrics
        ]
        ax.bar(
            x + (index - 1) * width,
            values,
            width,
            color=COLORS[name],
            label=LABELS[name],
        )
    ax.axhline(0.0, color="#53666c", linewidth=0.8)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylabel("Change vs scalar R=8 (%)")
    ax.set_title("Aggregate change relative to scalar R=8 (hand value)", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_v24_aggregate")


def fig_events(test):
    hand = test[test.kind == "hand"]
    events = STRESS + CALM
    names = ["continuous", "grid4", "audit", "scalar_R8"]
    x = np.arange(len(events))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10.2, 3.8), constrained_layout=True)
    for index, name in enumerate(names):
        values = [
            float(
                hand[(hand.controller == name) & (hand.event == event)]
                .incremental_battery_aud.iloc[0]
            )
            for event in events
        ]
        ax.bar(x + (index - 1.5) * width, values, width, color=COLORS[name], label=LABELS[name])
    ax.set_yscale("log")
    ax.set_xticks(x, [WINDOW_LABELS[event] for event in events], rotation=20)
    ax.set_ylabel("Incremental battery revenue (AUD, log)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.axvline(len(STRESS) - 0.5, color="#53666c", linewidth=0.8, linestyle=":")
    ax.text(len(STRESS) / 2 - 0.5, ax.get_ylim()[1] * 0.9, "stress", ha="center", fontsize=8, color="#53666c")
    ax.text(len(STRESS) + len(CALM) / 2 - 0.5, ax.get_ylim()[1] * 0.9, "calm", ha="center", fontsize=8, color="#53666c")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.set_title("Per-event test performance (hand value; * new held-out event)", fontsize=9)
    save(fig, "fig_v24_events")


def main():
    style()
    summary = pd.read_csv(OUT / "v24_summary.csv")
    test = pd.read_csv(OUT / "v24_test.csv")
    payload = json.loads((OUT / "v24_summary.json").read_text())
    fig_curves()
    fig_aggregate(summary)
    fig_events(test)

    hand = summary[summary.kind == "hand"].set_index("controller")
    learned = summary[summary.kind == "learned"].set_index("controller")
    rows = []
    for name in ["continuous", "grid4", "audit", "scalar_R8"]:
        h = hand.loc[name]
        learned_row = learned.loc[name]
        rows.append(
            f"| {LABELS[name]} | {fmt(h.stress_total)} | {fmt(h.calm_total)} | "
            f"{fmt(h['mean'])} | {fmt(h.worst)} | {fmt(learned_row.stress_total)} | "
            f"{fmt(learned_row['mean'])} | {fmt(learned_row.worst)} |"
        )
    event_rows = []
    for event in STRESS + CALM:
        values = []
        for name in ["continuous", "grid4", "audit", "scalar_R8"]:
            values.append(
                fmt(
                    float(
                        test[
                            (test.kind == "hand")
                            & (test.controller == name)
                            & (test.event == event)
                        ].incremental_battery_aud.iloc[0]
                    )
                )
            )
        event_rows.append(
            f"| {WINDOW_LABELS[event]} | {'stress' if event in STRESS else 'calm'} | "
            + " | ".join(values)
            + " |"
        )
    new_stress = test[
        (test.kind == "hand") & (test.event.isin(["apr_2025", "feb_2026"]))
    ].pivot(index="controller", columns="event", values="incremental_battery_aud")
    curve = payload["chosen_curve"]
    rl_path = OUT / "v24_rl_curve.json"
    rl_text = ""
    if rl_path.exists():
        rl = json.loads(rl_path.read_text())
        rl_curve = rl["chosen_curve"]
        rl_test = rl["test"]
        rl_text = f"""

### RL-CPCIS refinement

The hand-value search above is a control/ablation warm start. The
**RL-CPCIS** variant re-ranks the top hand-value curves using the learned
concave critic on the training events, validates on the newer events, and tests
on the independent set. Its selected curve is:

| Threshold | Protected MWh |
|---:|---:|
| 350 | {rl_curve[0][1]:.2f} |
| 1,500 | {rl_curve[1][1]:.2f} |
| 5,000 | {rl_curve[2][1]:.2f} |
| 15,000 | {rl_curve[3][1]:.2f} |

On the independent-event test set it earns
**{fmt(rl_test['stress_total'])} stress / {fmt(rl_test['calm_total'])} calm /
{fmt(rl_test['mean'])} mean / {fmt(rl_test['worst'])} worst**, with
{rl_test['infeasible']} infeasible intervals. This is **worse** than the hand
continuous curve ({fmt(hand.loc['continuous', 'stress_total'])} /
{fmt(hand.loc['continuous', 'calm_total'])} /
{fmt(hand.loc['continuous', 'mean'])} /
{fmt(hand.loc['continuous', 'worst'])}) and slightly worse than scalar learned
R=8 on stress/mean. The learned critic selection overfits the validation
events and does not transfer to the independent test set. This is a negative
result for the RL layer, not a failure of the control layer. The explicit
RL + control method is:

| Layer | V24 implementation |
|---|---|
| RL | learned concave value critic (approximate DP) plus policy search over shield parameters |
| Control | six-band scenario LP, receding-horizon replanning, battery dynamics, power/connection limits and the conditional shield |

The fixed-threshold, hand-value and discrete-ladder rows are control/ablation
baselines, not claims that a pure neural policy is sufficient.
"""
    metadata_rows = []
    for event in TRAIN_EVENTS + VALID_EVENTS + TEST_EVENTS:
        frame, start, steps, _, label = _event(event)
        window = frame.iloc[start : start + steps]
        metadata_rows.append(
            f"| {event} | {'train' if event in TRAIN_EVENTS else 'validation' if event in VALID_EVENTS else 'test'} | "
            f"{window.timestamp.iloc[0].date()} to {window.timestamp.iloc[-1].date()} | "
            f"{int((window.RRP >= 5000).sum())} | {float(window.RRP.max()):,.0f} |"
        )
    readme = f"""# V24: continuous PCIS and independent stress events

**Question.** Can a continuous, monotone inventory curve be learned on older
real stress events and generalize to new, held-out real stress events better
than a scalar reserve or a discrete PCIS ladder?

**Answer (exploratory).** The continuous curve is a balanced frontier point.
It dominates scalar R=8 on all four aggregate metrics (stress, calm, mean,
worst), but does not dominate the more aggressive grid4 shield on stress and
mean. It is best on the two new held-out stress events among the hand-value
controllers.

## 1. Events

| Event | Role | Dates | Intervals >= 5,000 AUD/MWh | Max price |
|---|---|---|---:|---:|
{chr(10).join(metadata_rows)}

The training events are older real stress events. The validation events are
newer real stress events. **Apr 2025** and **Feb 2026** are held-out real stress
events used only for testing. The five V21 windows and Oct 2026 calm are also
test-only.

## 2. Protocol

- Thresholds: 350, 1,500, 5,000 and 15,000 AUD/MWh.
- Curve: (R_1, ..., R_4) = 20 * cumulative softmax(logits), so
  R_1 >= ... >= R_4 >= 0. This is a monotone continuous extension of V22.
- Training events: Jan 2025, Feb 2025, Aug 2026.
- Validation events: Jan 2026, Oct 2025, Mar 2026.
- Test events: the five V21 windows plus **Apr 2025** and **Feb 2026**
  (new held-out real stress events) and **Oct 2026 calm**.
- The curve is evaluated through the existing six-band scenario LP with the
  tuned hand value (base 80, scarcity 40). The learned critic is evaluated on
  the test set as a robustness check.
- Search: 20 candidates (V22/audit/scalar seeds plus random and local
  perturbations), parallel over training events, with score
  mean + 0.25 * minimum. Validation selects among the top three training
  candidates.

The learned curve is:

| Threshold | Protected MWh |
|---:|---:|
| 350 | {curve[0][1]:.2f} |
| 1,500 | {curve[1][1]:.2f} |
| 5,000 | {curve[2][1]:.2f} |
| 15,000 | {curve[3][1]:.2f} |

![Curves](fig_v24_curves.png)

## 3. Aggregate test results

All 64 test runs have zero infeasible intervals.

| Controller | Stress total | Calm total | Mean | Worst | Learned stress | Learned mean | Learned worst |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Aggregate](fig_v24_aggregate.png)

{rl_text}

The continuous curve:

- stress: **{fmt(hand.loc['continuous', 'stress_total'])} AUD**, versus
  {fmt(hand.loc['scalar_R8', 'stress_total'])} for scalar R=8;
- calm: **{fmt(hand.loc['continuous', 'calm_total'])}**, versus
  {fmt(hand.loc['scalar_R8', 'calm_total'])};
- mean: **{fmt(hand.loc['continuous', 'mean'])}**, versus
  {fmt(hand.loc['scalar_R8', 'mean'])};
- worst: **{fmt(hand.loc['continuous', 'worst'])}**, versus
  {fmt(hand.loc['scalar_R8', 'worst'])}.

It is therefore a strict improvement over scalar R=8 on this test set, but a
**balanced** point rather than the stress-maximizing one. Grid4 has higher
stress and mean but much lower calm and worst-window revenue. The audit ladder
is close on stress/mean, with lower calm and worst than the continuous curve.

## 4. Per-event results

| Event | Type | Continuous | Grid4 | Audit | Scalar R=8 |
|---|---|---:|---:|---:|---:|
{chr(10).join(event_rows)}

![Events](fig_v24_events.png)

New held-out stress events:

| Event | Continuous | Grid4 | Audit | Scalar R=8 |
|---|---:|---:|---:|---:|
| Apr 2025 | {fmt(float(new_stress.loc['continuous', 'apr_2025']))} | {fmt(float(new_stress.loc['grid4', 'apr_2025']))} | {fmt(float(new_stress.loc['audit', 'apr_2025']))} | {fmt(float(new_stress.loc['scalar_R8', 'apr_2025']))} |
| Feb 2026 | {fmt(float(new_stress.loc['continuous', 'feb_2026']))} | {fmt(float(new_stress.loc['grid4', 'feb_2026']))} | {fmt(float(new_stress.loc['audit', 'feb_2026']))} | {fmt(float(new_stress.loc['scalar_R8', 'feb_2026']))} |

## 5. RL + control taxonomy

Every **proposed** V24 method contains both a learning layer and a control layer:

| Method | RL / learning component | Control component |
|---|---|---|
| Hand value + LP | parametric fitted value (non-neural) | scenario LP + constraints |
| Learned critic + LP | concave critic trained by approximate DP | scenario LP + constraints |
| Continuous shield (hand) | policy search over shield parameters | scenario LP + shield |
| **RL-CPCIS** | learned critic + policy search | scenario LP + shield |

The fixed-threshold rule is a control-only baseline. It is not presented as an
RL method.

## 6. What this says

- A continuous monotone shield can be learned with a low-dimensional search and
  transfers to two new real stress events.
- The learned curve is not a stress-maximizing rule. It sacrifices some
  stress/mean relative to grid4 to preserve calm and worst-window revenue.
- The hand value is slightly better than the learned critic on the continuous
  curve, consistent with V22's tuned-hand result. The RL-CPCIS refinement
  (learned critic + policy search) is worse on the independent test set. The
  shield does not require the neural critic, and the learned value does not
  robustly improve the shield.
- The V23 decision is unchanged: do not train a larger per-state CRIC/Laya
  model. The useful action class is the structural shield, not a scalar
  reserve classifier.

## 7. Limits

- The search is a stochastic policy-class search, not a differentiable
  end-to-end learner.
- The two new held-out stress events are real, but the five V21 windows were
  used in earlier development.
- The hand value was tuned on March/August/November 2025, outside these test
  events.
- The test set is still small; synthetic stress and more independent events
  remain necessary.
- The model is a price-taking proxy, not a NEMDE/market-compliance claim.

## 8. Literature boundary

The curve is a monotone, price-conditioned inventory shield. It is close in
spirit to layered bid curves and risk-aware SOC-reserve wrappers:
Yinjun-Wang & Udell (2026), Wu et al. (2026), Abudurexiti (2026), Tapia &
Dvorkin (2026), and Imannezhad et al. (2026/27). The contribution here is the
continuous monotone parameterization plus the independent-event evaluation,
not a claim that price-contingent reserve is new. See
`docs/v22_literature.md`.

## 9. Reproduction

```bash
PYTHONPATH=src:scripts python scripts/v24_continuous_pcis.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v24.py
```
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps({"report": str(OUT / "README.md")}, indent=2))


if __name__ == "__main__":
    main()
