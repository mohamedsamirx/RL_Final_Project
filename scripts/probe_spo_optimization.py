"""Three-seed/budget diagnostic confined to frozen training/validation data."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from run_fcas import load, simulate
from solar_bidding.model import Battery
from solar_bidding.fcas_learning import JointForecaster, train_joint_spo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spo_optimization"


def main():
    OUT.mkdir(exist_ok=True)
    probe_path = ROOT / "configs/spo_optimization_probe.json"
    p = json.loads(probe_path.read_text())
    c = json.loads((ROOT / p["base_config"]).read_text())
    c.update(
        learning_rates=p["learning_rates"],
        training_epochs=p["training_epochs"],
        checkpoint_epochs=p["checkpoint_epochs"],
    )
    w = next(w for w in c["windows"] if w["name"] == p["window"])
    frame = load(w)
    train_end = c["train_days"] * 288
    start = (c["train_days"] + c["calibration_days"]) * 288
    end = start + c["validation_days"] * 288
    # Drop all test rows before passing any data to the training or scoring code.
    frame = frame.iloc[:end].copy()
    files = [
        Path(__file__),
        probe_path,
        ROOT / p["base_config"],
        ROOT / "scripts/run_fcas.py",
        *sorted((ROOT / "src/solar_bidding").glob("*.py")),
    ]
    spec = dict(
        protocol=p,
        source_hashes={
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        },
        max_available_row=end - 1,
        training_last_allowed_target=train_end - 1,
        validation_end_exclusive=end,
    )
    path = OUT / "run_spec.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec, "Source drift"
    else:
        path.write_text(json.dumps(spec, indent=2) + "\n")
    rows = []
    for seed in p["seeds"]:
        cfg = dict(c, seed=seed)
        folder = OUT / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        path = folder / "checkpoints.npz"
        if not path.exists():
            checkpoints, logs, meta = train_joint_spo(
                frame,
                cfg,
                Battery(**cfg["battery"]),
                lambda lr, epoch, loss: print(seed, lr, epoch, loss, flush=True),
            )
            np.savez_compressed(path, **checkpoints)
            pd.DataFrame(logs).to_csv(folder / "training_log.csv", index=False)
            (folder / "training_metadata.json").write_text(
                json.dumps(meta, indent=2) + "\n"
            )
        with np.load(path) as stored:
            checkpoints = {k: stored[k] for k in stored.files}
        for key, weights in checkpoints.items():
            cached = folder / f"{key}_validation.json"
            if cached.exists():
                row = json.loads(cached.read_text())
            else:
                # Initialization is seed invariant: retain an explicit reuse record.
                init_cache = OUT / "initialization_validation.json"
                if key == "init" and init_cache.exists():
                    values = json.loads(init_cache.read_text())
                else:
                    model = JointForecaster(frame, cfg, weights)
                    values = {
                        case: simulate(
                            frame, cfg, model, start, end, "C_joint_spo", case
                        )[2]["net_value_aud"]
                        for case in p["activation_cases"]
                    }
                    if key == "init":
                        init_cache.write_text(json.dumps(values, indent=2) + "\n")
                row = dict(
                    seed=seed,
                    checkpoint=key,
                    mean_validation_value_aud=float(np.mean(list(values.values()))),
                    values=values,
                    test_rows_available=False,
                )
                cached.write_text(json.dumps(row, indent=2) + "\n")
            rows.append(row)
            pd.DataFrame(rows).drop(columns="values").to_csv(
                OUT / "validation_results.csv", index=False
            )
            print("VALIDATION", seed, key, row["mean_validation_value_aud"], flush=True)
    f = pd.DataFrame(rows)
    summary = f.groupby("checkpoint").mean_validation_value_aud.agg(
        ["median", "min", "max", "mean", "std"]
    )
    summary.to_csv(OUT / "seed_budget_summary.csv")
    chosen = summary["median"].idxmax()
    result = dict(
        status="complete",
        selected_checkpoint=chosen,
        selection_criterion="median validation value over fixed three seeds",
        test_evaluations=0,
        seeds=p["seeds"],
        test_rows_removed=True,
    )
    (OUT / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
