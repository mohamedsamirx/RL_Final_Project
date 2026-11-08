"""Train a fresh pre-cutoff critic for the V25 learned-critic controller.

The V19 checkpoint was selected using post-cutoff stress events and is
therefore an exposed prior baseline, not a clean V25 model.  This script
trains a new concave critic on real January, February and April 2025 data only,
with no synthetic stress days and no post-cutoff rows.  It saves the checkpoint
and a provenance record (file hashes, row counts, seed, epochs, git commit).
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

from v19_stress_dfl import V19_GRID, train_v19
from v25_common import OUT, ROOT

TRAIN_FILES = [
    "data/expanded/reserve_validation_2025_01/market.csv",
    "data/expanded/inventory_february_2025/market.csv",
    "data/expanded/reserve_validation_2025_04/market.csv",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_training_frame() -> pd.DataFrame:
    frames = []
    for relative in TRAIN_FILES:
        frame = pd.read_csv(ROOT / relative)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    return combined


def main(seed: int = 42, epochs: int = 30) -> None:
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
    combined = load_training_frame()
    feats = np.stack(
        [extract_causal_features(combined, t) for t in range(len(combined))]
    )
    prices = combined.RRP.to_numpy(dtype=np.float32)
    critic, history, kkt_failures = train_v19(
        combined,
        feats,
        prices,
        battery,
        device,
        seed=seed,
        epochs=epochs,
        num_scenarios=32,
        spike_weight=0.0,
        reserve_weight=0.0,
        reserve_qp_mwh=0.0,
        p_d_grid=V19_GRID,
    )
    checkpoint = OUT / "checkpoints" / f"critic_v25_seed_{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(critic.state_dict(), checkpoint)
    history.to_csv(
        OUT / "checkpoints" / f"critic_v25_seed_{seed}_history.csv", index=False
    )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    metadata = dict(
        checkpoint=str(checkpoint.relative_to(ROOT)),
        seed=seed,
        epochs=epochs,
        rows=len(combined),
        train_files=[
            dict(
                path=relative,
                rows=int(
                    pd.read_csv(ROOT / relative, usecols=["timestamp"]).shape[0]
                ),
                sha256=_sha256(ROOT / relative),
            )
            for relative in TRAIN_FILES
        ],
        timestamp_min=str(combined.timestamp.min()),
        timestamp_max=str(combined.timestamp.max()),
        synthetic_stress_days=0,
        kkt_failures=int(kkt_failures),
        code_commit=commit,
        code_state="V25 working tree; checkpoint trained before the V25 commit",
        note=(
            "Fresh V25 pre-cutoff critic. No post-2025-04-28 row and no "
            "synthetic stress day was used."
        ),
    )
    (OUT / "checkpoints" / f"critic_v25_seed_{seed}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    main(seed=args.seed, epochs=args.epochs)
