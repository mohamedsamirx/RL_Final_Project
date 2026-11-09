"""Train V26 critics with a strict pre-validation split.

Default: January 2025 only, mean-squared level loss, no synthetic data.
Factorial options:
- ``--objective pinball``: train the level head as a lower quantile;
- ``--spike-weight``: tail-weight the realized decision loss;
- ``--augment``: prepend synthetic scarcity days from the V19 stress generator.

Every arm uses the same architecture, 30 epochs, and the same seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.dab_net import extract_causal_features
from solar_bidding.model import Battery
from solar_bidding.stress import StressGenerator, stress_summary

from v19_stress_dfl import V19_GRID, train_v19
from v26_common import CHECKPOINT_DIR, ROOT, TRAIN, assert_chronology

TRAIN_FILE = "data/expanded/reserve_validation_2025_01/market.csv"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_frame(augment: bool, seed: int) -> tuple[pd.DataFrame, dict]:
    historical = pd.read_csv(ROOT / TRAIN_FILE)
    historical["timestamp"] = pd.to_datetime(historical["timestamp"])
    if not augment:
        return historical, dict(
            rows=len(historical),
            synthetic_days=0,
            valid_start=48,
            train_file=dict(
                path=TRAIN_FILE,
                rows=len(historical),
                sha256=_sha256(ROOT / TRAIN_FILE),
            ),
        )
    generator = StressGenerator(
        historical, start_timestamp="2024-10-01 00:05", tail_quantile=0.90
    )
    synthetic = generator.generate(
        28, seed=seed + 5000, spike_probability=0.45, magnitude_scale=1.4
    )
    combined = pd.concat([synthetic, historical], ignore_index=True)
    return combined, dict(
        rows=len(combined),
        synthetic_days=28,
        valid_start=len(synthetic) + 288,
        historical=stress_summary(historical, "historical"),
        synthetic=stress_summary(synthetic, "synthetic"),
        generator=dict(
            tail_threshold=generator.tail.threshold,
            tail_shape=generator.tail.shape,
            tail_scale=generator.tail.scale,
            n_exceedances=generator.tail.n_exceedances,
        ),
        train_file=dict(
            path=TRAIN_FILE,
            rows=len(historical),
            sha256=_sha256(ROOT / TRAIN_FILE),
        ),
    )


def main(
    *,
    tag: str,
    seeds: list[int],
    epochs: int,
    objective: str,
    spike_weight: float,
    augment: bool,
    quantile_tau: float,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    assert_chronology()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        commit = "unknown"

    for seed in seeds:
        combined, data_info = _load_frame(augment, seed)
        feats = np.stack(
            [extract_causal_features(combined, t) for t in range(len(combined))]
        )
        prices = combined.RRP.to_numpy(dtype=np.float32)
        valid_range = np.arange(data_info["valid_start"], len(combined) - 2)
        critic, history, kkt_failures = train_v19(
            combined,
            feats,
            prices,
            battery,
            device,
            seed=int(seed),
            epochs=epochs,
            num_scenarios=32,
            spike_weight=float(spike_weight),
            reserve_weight=0.0,
            reserve_qp_mwh=0.0,
            p_d_grid=V19_GRID,
            level_loss=objective,
            quantile_tau=float(quantile_tau),
            valid_range=valid_range,
        )
        checkpoint = CHECKPOINT_DIR / f"{tag}_seed_{seed}.pt"
        torch.save(critic.state_dict(), checkpoint)
        history.to_csv(CHECKPOINT_DIR / f"{tag}_seed_{seed}_history.csv", index=False)
        metadata = dict(
            checkpoint=str(checkpoint.relative_to(ROOT)),
            tag=tag,
            seed=int(seed),
            epochs=epochs,
            objective=objective,
            quantile_tau=float(quantile_tau),
            spike_weight=float(spike_weight),
            augment=bool(augment),
            train_events=list(TRAIN),
            validation_events=["feb_2025", "apr_2025", "oct_2025"],
            rows=int(len(combined)),
            valid_rows=int(len(valid_range)),
            valid_start=int(data_info["valid_start"]),
            synthetic_days=int(data_info["synthetic_days"]),
            data=data_info,
            timestamp_min=str(combined.timestamp.min()),
            timestamp_max=str(combined.timestamp.max()),
            kkt_failures=int(kkt_failures),
            code_commit=commit,
            code_state="V26 working tree",
            note=(
                "Strict V26 critic: January 2025 only (plus optional synthetic "
                "pre-history); February/April/October 2025 are validation and "
                "never enter training."
            ),
        )
        (CHECKPOINT_DIR / f"{tag}_seed_{seed}_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="mean")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--objective", choices=["mse", "pinball"], default="mse")
    parser.add_argument("--quantile-tau", type=float, default=0.05)
    parser.add_argument("--spike-weight", type=float, default=0.0)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    main(
        tag=args.tag,
        seeds=args.seeds,
        epochs=args.epochs,
        objective=args.objective,
        spike_weight=args.spike_weight,
        augment=args.augment,
        quantile_tau=args.quantile_tau,
    )
