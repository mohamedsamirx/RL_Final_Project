"""Post-outcome trace explanations for the material fixed-policy ranking reversals."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/policy_tail"


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    if (OUT / "case_probe_spec.json").exists():
        raise RuntimeError("Preserve completed case probe; refusing overwrite")
    config = json.loads((ROOT / "configs/expert_selector.json").read_text())
    market_path = ROOT / config["validation"]["market"]
    sources = [
        market_path,
        Path(__file__),
        OUT / "state_tail_scores.csv",
        OUT / "branch_outcomes.csv",
        OUT / "tail_steps.csv",
        OUT / "candidate_comparison.csv",
        ROOT / "configs/expert_selector.json",
    ]
    spec = dict(
        role="Post-outcome descriptive trace explanation, no new simulations or model fitting",
        selection="All distinct offsets with mark-best-set tail shortfall > AUD1; minimum forest seed and activation seed per offset",
        source_hashes={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
    )
    (OUT / "case_probe_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    s = pd.read_csv(OUT / "state_tail_scores.csv", float_precision="round_trip")
    b = pd.read_csv(OUT / "branch_outcomes.csv", float_precision="round_trip")
    nodes = pd.read_csv(OUT / "tail_steps.csv", float_precision="round_trip").set_index(
        "tail_id"
    )
    c = pd.read_csv(OUT / "candidate_comparison.csv", float_precision="round_trip")
    terminal = float(pd.read_csv(market_path).RRP.iloc[:4032].median())
    selected = (
        s[s.materially_costly_mark_miss24]
        .sort_values(["offset", "trajectory_seed", "activation_seed"])
        .drop_duplicates("offset")
    )
    traces = []
    for _, state in selected.iterrows():
        for _, branch in b[b.sample_id == state.sample_id].iterrows():
            cash = float(branch.first_cash_aud)
            energy = float(branch.first_next_soc_mwh)
            common = dict(
                sample_id=state.sample_id,
                offset=int(state.offset),
                expert=branch.expert,
                branch=branch.branch,
                branch_weight=float(branch.branch_probability_weight),
                initial_soc_mwh=float(branch.starting_soc_mwh),
            )
            traces.append(
                dict(
                    **common,
                    interval_number=1,
                    energy_mwh=energy,
                    cumulative_cash_aud=cash,
                    cumulative_marked_aud=cash
                    + terminal * (energy - branch.starting_soc_mwh),
                )
            )
            key = int(branch.tail_id)
            for step in range(2, 25):
                node = nodes.loc[key]
                cash += float(node.cash_aud)
                child = int(node.child_tail_id)
                energy = (
                    float(nodes.loc[child].energy_before_mwh)
                    if child >= 0
                    else float(node.endpoint_soc_mwh)
                )
                traces.append(
                    dict(
                        **common,
                        interval_number=step,
                        energy_mwh=energy,
                        cumulative_cash_aud=cash,
                        cumulative_marked_aud=cash
                        + terminal * (energy - branch.starting_soc_mwh),
                    )
                )
                key = child
            assert key == -1
    traces = pd.DataFrame(traces)
    traces.to_csv(OUT / "case_branch_prefixes.csv", index=False)
    expected = []
    for (sid, off, expert, step), part in traces.groupby(
        ["sample_id", "offset", "expert", "interval_number"]
    ):
        expected.append(
            dict(
                sample_id=sid,
                offset=int(off),
                expert=expert,
                interval_number=int(step),
                marked_aud=float(
                    np.dot(part.branch_weight, part.cumulative_marked_aud)
                ),
                soc_mwh=float(np.dot(part.branch_weight, part.energy_mwh)),
            )
        )
    expected = pd.DataFrame(expected)
    expected.to_csv(OUT / "case_expected_prefixes.csv", index=False)
    for _, row in expected[expected.interval_number.isin([1, 12, 24])].iterrows():
        cand = c[(c.sample_id == row.sample_id) & (c.expert == row.expert)].iloc[0]
        field = {
            1: "M1_expected_aud",
            12: "Q12_prefix_expected_aud",
            24: "Q24_expected_aud",
        }[row.interval_number]
        np.testing.assert_allclose(row.marked_aud, cand[field], atol=1e-8, rtol=1e-12)
    c[c.sample_id.isin(selected.sample_id)].to_csv(
        OUT / "case_candidate_scores.csv", index=False
    )
    fig, axs = plt.subplots(
        len(selected),
        2,
        figsize=(9.5, 3.0 * len(selected)),
        squeeze=False,
        constrained_layout=True,
    )
    for i, (_, state) in enumerate(selected.iterrows()):
        part = expected[expected.sample_id == state.sample_id]
        energy = part[part.expert == "energy_only"].sort_values("interval_number")
        joint = part[part.expert == "joint_nominal"].sort_values("interval_number")
        x = joint.interval_number.to_numpy() * 5
        axs[i, 0].plot(
            x,
            joint.marked_aud.to_numpy() - energy.marked_aud.to_numpy(),
            color="#0072B2",
        )
        axs[i, 0].axhline(0, color="gray", lw=0.8)
        axs[i, 0].set_ylabel(
            "Joint-first minus energy-first\ncurrent-branch-averaged marked score (AUD)"
        )
        for expert, label, color in [
            ("energy_only", "Energy-only first", "#D55E00"),
            ("joint_nominal", "Joint first", "#0072B2"),
        ]:
            q = part[part.expert == expert].sort_values("interval_number")
            axs[i, 1].plot(q.interval_number * 5, q.soc_mwh, label=label, color=color)
        axs[i, 1].set_ylabel("Current-branch-averaged inventory (MWh)")
        axs[i, 1].legend(fontsize=8)
        for ax in axs[i]:
            ax.set_xlabel(
                "Minutes including first action; common joint-MPC continuation"
            )
            ax.axvline(60, color="gray", ls=":", lw=0.8)
            ax.grid(alpha=0.15)
            ax.set_title(str(state.timestamp) + " (NSW market time)", fontsize=9)
    fig.suptitle(
        "Post-outcome representative cases: same continuation policy, different first action"
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"material_case_traces.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    result = dict(
        status="passed",
        role=spec["role"],
        representative_origins=len(selected),
        material_occurrences=int(s.materially_costly_mark_miss24.sum()),
        branch_prefix_rows=len(traces),
        expected_prefix_rows=len(expected),
        endpoint_scores_checked="All four experts at intervals1,12,24",
        terminal_mark_aud_mwh=terminal,
    )
    (OUT / "case_probe_verification.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
