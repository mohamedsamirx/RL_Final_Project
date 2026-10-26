"""Training-only checkpoint gradient diagnostics; no fitting or model selection."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from run_fcas import load
from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.fcas import joint_spo_gradient
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spo_conditioning"


def adam_first_update(gradient, scale=1.0, rate=.1, epsilon=1e-8):
    """Bias-corrected Adam at step 1; exposes cancellation of scalar scaling."""
    g = np.asarray(gradient) * scale
    return -rate * g / (np.abs(g) + epsilon)


def main():
    OUT.mkdir(exist_ok=True)
    probe = json.loads((ROOT / "configs/spo_optimization_probe.json").read_text())
    config = json.loads((ROOT / probe["base_config"]).read_text())
    window = next(w for w in config["windows"] if w["name"] == probe["window"])
    end = config["train_days"] * 288
    frame = load(window).iloc[:end].copy()
    origins = np.arange(288, end - config["horizon"] + 1, config["training_origin_stride"])
    origins = origins[np.linspace(0, len(origins) - 1, 8, dtype=int)]
    keys = ["init", "lr0.1_epoch1", "lr0.1_epoch12"]
    sources = [Path(__file__), ROOT / probe["base_config"], ROOT / "configs/spo_optimization_probe.json",
               ROOT / "src/solar_bidding/fcas.py", ROOT / "src/solar_bidding/fcas_learning.py",
               ROOT / "data/expanded" / window["name"] / "market.csv"]
    sources += [ROOT / "reports/spo_optimization" / f"seed_{s}" / "checkpoints.npz" for s in probe["seeds"]]
    spec = dict(role="Descriptive checkpoint diagnosis; no gradient updates, no selection or validation/test labels",
                checkpoints=keys, seeds=probe["seeds"], origins=origins.tolist(), energy_contexts_mwh=[2, 10, 18],
                max_available_row=end - 1, max_probe_target=int(origins.max() + config["horizon"] - 1),
                hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    path = OUT / "run_spec.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec
    else:
        path.write_text(json.dumps(spec, indent=2) + "\n")
    rows, teachers = [], {}
    for seed in probe["seeds"]:
        cfg = dict(config, seed=seed)
        base = JointForecaster(frame, cfg)
        x = base.design(frame, origins)
        solar = base.raw_cube(frame, origins)[:, :, 2]
        truth = frame[["RRP", "RAISE6SECRRP"]].to_numpy()[origins[:, None] + np.arange(config["horizon"])]
        terminal = float(frame.RRP.median())
        with np.load(ROOT / "reports/spo_optimization" / f"seed_{seed}" / "checkpoints.npz") as saved:
            for key in keys:
                weights = saved[key]
                for i, origin in enumerate(origins):
                    raw = np.einsum("f,fhc->hc", x[i], weights)
                    lower = np.array([cfg["price_floor"], 0.0])
                    predicted = np.clip(raw, lower, cfg["price_cap"])
                    mask = (raw > lower) & (raw < cfg["price_cap"])
                    for energy in [2, 10, 18]:
                        teacher_key = (i, energy)
                        loss, gradient, teacher = joint_spo_gradient(predicted, truth[i], solar[i], Battery(**cfg["battery"]),
                                                                   energy, terminal, cfg["reserve_limit_mw"], teachers.get(teacher_key))
                        teachers[teacher_key] = teacher
                        for channel, name in enumerate(["energy_price", "reserve_price"]):
                            before = gradient[:, channel]
                            after = before * mask[:, channel]
                            rows.append(dict(seed=seed, checkpoint=key, origin=int(origin), last_target=int(origin + cfg["horizon"] - 1),
                                             energy_context_mwh=energy, channel=name, spo_plus_loss_aud=loss,
                                             raw_min=float(raw[:, channel].min()), raw_max=float(raw[:, channel].max()),
                                             lower_clipped_fraction=float((raw[:, channel] <= lower[channel]).mean()),
                                             upper_clipped_fraction=float((raw[:, channel] >= cfg["price_cap"]).mean()),
                                             gradient_norm_before_mask=float(np.linalg.norm(before)),
                                             gradient_norm_after_mask=float(np.linalg.norm(after)),
                                             masked_nonzero_gradient_fraction=float(((before != 0) & ~mask[:, channel]).mean())))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "checkpoint_gradients.csv", index=False)
    result.groupby(["checkpoint", "channel"]).mean(numeric_only=True).to_csv(OUT / "summary.csv")
    g = np.array([-2., -.05, .05, 2.])
    demonstration = dict(gradient=g.tolist(), scale=.01, unscaled_update=adam_first_update(g).tolist(),
                         scaled_update=adam_first_update(g, .01).tolist(),
                         max_absolute_update_difference=float(np.abs(adam_first_update(g) - adam_first_update(g, .01)).max()),
                         scope="Adam first step only; epsilon creates a small difference. Time-varying clipping, history and anchoring can matter.")
    (OUT / "adam_scaling_example.json").write_text(json.dumps(demonstration, indent=2) + "\n")
    assert result.last_target.max() < end
    for p, h in spec["hashes"].items():
        assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h
    (OUT / "verification.json").write_text(json.dumps(dict(status="passed", gradient_oracle_contexts=len(rows) // 2,
        channel_rows=len(rows), max_target=int(result.last_target.max()), training_end_exclusive=end,
        gradient_updates=0, validation_rows_available=False, test_rows_available=False, source_hashes_unchanged=True), indent=2) + "\n")
    print(result.groupby(["checkpoint", "channel"])[["lower_clipped_fraction", "gradient_norm_before_mask", "gradient_norm_after_mask"]].mean())


if __name__ == "__main__":
    main()
