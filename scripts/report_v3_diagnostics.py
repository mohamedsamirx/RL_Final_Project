"""Summarize clean replay and validation-only optimization probe without test tuning."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solar_bidding.fcas_learning import JointForecaster
from run_fcas import load

ROOT = Path(__file__).resolve().parents[1]


def report_repro():
    repro = ROOT / "reports/v3_reproducibility"
    r = json.loads((repro / "verification.json").read_text())
    assert r["status"] == "passed"
    (repro / "README.md").write_text(f"""# V3 clean computational reproduction

A separate source snapshot of commit `15ae127` and an isolated venv reran all
training, validation selection and 24 controller/block/case evaluations. No saved
weights, selection files, training logs or controller outcomes were copied.
Historical processed observations were copied, and cached raw archives were used
for checksum auditing. This is computational reproduction with the same data,
not independent data acquisition or an independent scientific replication.

Status: **passed**. The frozen snapshot's 55 tests passed. All selected settings
match. Checkpoint comparisons pass atol 1e-8/rtol 1e-9. All {r["controller_intervals"]:,}
physical/cash/inventory trajectory rows pass atol 2e-5/rtol 1e-9, with maximum
absolute field difference **{r["max_trajectory_absolute_difference"]:.6g}**. Timing
and relative MIP-gap fields are not required to match; the original independent
physics/accounting audit and solver-flag diagnosis reran successfully.

See [verification](verification.json), [all trajectory comparisons](trajectory_comparison.json),
[installed packages](installed_packages.txt), [unit-test log](command_0.log),
[full run log](command_1.log), [solver diagnostic log](command_2.log), and
[audit log](command_3.log). Logs record actual execution rather than a resumed
cache replay. Direct dependency pins are in
[repro_requirements.txt](../../configs/repro_requirements.txt).

```bash
uv venv --python python /tmp/solar-v3-repro/venv
uv pip install --python /tmp/solar-v3-repro/venv/bin/python -r configs/repro_requirements.txt
python scripts/reproduce_fcas_clean.py --directory /tmp/solar-v3-repro/replay --python /tmp/solar-v3-repro/venv/bin/python
```

Use a new empty replay directory; the harness deliberately refuses to overwrite
an earlier reproduction. The large replay checkout remains temporary; the
verification, logs and comparison artifacts are retained in the repository.
""")


def report_probe():
    probe = ROOT / "reports/spo_optimization"
    assert json.loads((probe / "verification.json").read_text())["status"] == "passed"
    config = json.loads((ROOT / "configs/fcas.json").read_text())
    p = json.loads((ROOT / "configs/spo_optimization_probe.json").read_text())
    w = next(w for w in config["windows"] if w["name"] == p["window"])
    frame = load(w)
    start = (config["train_days"] + config["calibration_days"]) * 288
    end = start + config["validation_days"] * 288
    frame = frame.iloc[:end].copy()
    origins = np.arange(start, end - config["horizon"] + 1, 12)
    actual = frame[["RRP", "RAISE6SECRRP"]].to_numpy()[
        origins[:, None] + np.arange(config["horizon"])
    ]
    forecast_rows = []
    for seed in p["seeds"]:
        with np.load(probe / f"seed_{seed}/checkpoints.npz") as checkpoints:
            for key in checkpoints.files:
                model = JointForecaster(
                    frame, dict(config, seed=seed), checkpoints[key]
                )
                raw = model.raw_cube(frame, origins)[:, :, :2]
                clipped = np.clip(
                    raw, [config["price_floor"], 0.0], config["price_cap"]
                )
                mse = np.square(clipped - actual).mean(axis=(0, 1))
                forecast_rows.append(
                    dict(
                        seed=seed,
                        checkpoint=key,
                        energy_price_mse=mse[0],
                        reserve_price_mse=mse[1],
                        energy_clip_fraction=float(
                            (
                                (raw[:, :, 0] < config["price_floor"])
                                | (raw[:, :, 0] > config["price_cap"])
                            ).mean()
                        ),
                        reserve_clip_fraction=float(
                            (
                                (raw[:, :, 1] < 0)
                                | (raw[:, :, 1] > config["price_cap"])
                            ).mean()
                        ),
                    )
                )
    pd.DataFrame(forecast_rows).to_csv(
        probe / "validation_forecast_diagnostics.csv", index=False
    )
    f = pd.read_csv(probe / "validation_results.csv")
    pivot = f.pivot(
        index="checkpoint", columns="seed", values="mean_validation_value_aud"
    )
    pivot["median"] = pivot.median(axis=1)
    order = ["init"] + [
        f"lr{lr:g}_epoch{epoch}"
        for lr in p["learning_rates"]
        for epoch in p["checkpoint_epochs"]
        if epoch
    ]
    pivot = pivot.reindex(order)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    pivot[p["seeds"]].div(1000).plot.bar(ax=ax)
    ax.axhline(
        pivot.loc["init", "median"] / 1000,
        color="black",
        linestyle="--",
        label="Initialization",
    )
    ax.set_ylabel("Validation value (thousand AUD)\nMean over activation cases")
    ax.set_xlabel("Checkpoint")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Training seed / reference", fontsize=8)
    fig.savefig(probe / "validation_by_seed.png", dpi=180)
    plt.close(fig)
    selected = json.loads((probe / "selection.json").read_text())
    lines = [
        "# V3: does more SPO+ optimization repair the negative result?",
        "",
        f"Selected checkpoint: **`{selected['selected_checkpoint']}`**, using the predeclared median validation value across seeds 42/43/44. All 21 seed/candidate pairs are retained; seed-invariant initialization validation is reused explicitly. No controller test period was evaluated by this diagnostic.",
        "",
        "The linear model, data, nominal zero-activation surrogate, solar forecasts, constraints and learning-rate candidates stay fixed. Checkpoints at epochs 1, 3 and 12 test training budget and permutation seed. Validation averages the same none/synthetic-stress cases equally; this is not a learned or estimated contingency probability. All test rows were removed before fitting/scoring.",
        "",
        "| Checkpoint | Seed 42 | Seed 43 | Seed 44 | Median |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, row in pivot.iterrows():
        lines.append(
            f"| {key} | {row[42]:,.2f} | {row[43]:,.2f} | {row[44]:,.2f} | {row['median']:,.2f} |"
        )
    if selected["selected_checkpoint"] == "init":
        lines += [
            "",
            "The unchanged ridge initialization still wins the aggregate validation criterion. Increasing the budget from three to twelve epochs and changing training order did not rescue this configured pipeline on this validation week. That narrows the simple insufficient-epochs explanation, but does not establish convergence, invalidate SPO+, or isolate data scarcity, model capacity, clipping, solar-context error or surrogate/closed-loop mismatch.",
        ]
    else:
        lines += [
            "",
            "A trained candidate improves the aggregate validation criterion. This is a validation result only; it does not establish test generalization or retroactively improve the original studies. The locked confirmatory evaluation is still required.",
        ]
    lines += [
        "",
        "![Validation value across seeds and budgets](validation_by_seed.png)",
        "",
        "## Scope of the evidence",
        "",
        "The initialization and all trained checkpoints are reported, not just the strongest seed. Online epoch-average training losses are not fixed-checkpoint population losses. Longer training can alter validation value adversely; this is evidence about this finite optimization procedure, not a universal DFL conclusion. One validation week and two learning rates leave substantial optimizer/model/data uncertainty.",
        "",
        "[Validation forecast diagnostics](validation_forecast_diagnostics.csv) report price MSE and clipping fractions as descriptive diagnostics. They were computed after selection and were not used to retune models. Correlation with these diagnostics is not causal proof. In this study, mean reserve-price clipping across seeds increases from about 6.85% at initialization to 62.99% at the low-rate twelve-epoch checkpoint; energy-price clipping remains zero. This motivates a future learning-rate/channel-scaling/clipping ablation, not a conclusion that clipping caused the loss.",
        "",
        "The original FCAS ablation continues to use the original selected C. New probe settings do not overwrite or retune any saved controller test. The [confirmatory lock](../../configs/confirmatory_lock.json) specifies controller-untouched December/March test dates and evaluates fixed seeds without selecting by test performance. Those tests are locked, not executed in this milestone.",
        "",
        "## Reproduce",
        "",
        "```bash\nPYTHONPATH=src python scripts/probe_spo_optimization.py\npython scripts/verify_spo_probe.py\nPYTHONPATH=src python scripts/report_v3_diagnostics.py\n```",
        "",
        "[Audit](verification.json) · [Protocol](../../docs/v3_protocol.md) · [Matched FCAS intervention](../fcas_ablation/README.md) · [Clean reproduction](../v3_reproducibility/README.md)",
    ]
    (probe / "README.md").write_text("\n".join(lines) + "\n")
    print(pivot.round(2).to_string())


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "probe", "repro"], default="all")
    args = parser.parse_args()
    if args.only in ["all", "repro"]:
        report_repro()
    if args.only in ["all", "probe"]:
        report_probe()


if __name__ == "__main__":
    main()
