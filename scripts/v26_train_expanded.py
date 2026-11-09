"""Train V26 critics on the expanded strictly-pre-February panel.

Panel: September 2024 through January 2025, 44,064 intervals, 13 severe
episodes.  Each month contributes only rows after a 288-interval warm-up, so
the critic never sees a stale cross-month trailing window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solar_bidding.dab_net import extract_causal_features
from solar_bidding.model import Battery

from v19_stress_dfl import V19_GRID, train_v19
from v26_common import CHECKPOINT_DIR, ROOT

PANEL = ROOT / "data/expanded/v26_train_pre_feb_2025"
TAG = "expanded"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _train_one(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    seed = int(job["seed"])
    frame = pd.read_csv(PANEL / "market.csv")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    quality = json.loads((PANEL / "quality.json").read_text())
    valid_range = np.concatenate(
        [
            np.arange(int(start), int(end) + 1)
            for start, end, _month in quality["valid_ranges"]
        ]
    )
    feats = np.stack(
        [extract_causal_features(frame, t) for t in range(len(frame))]
    )
    prices = frame.RRP.to_numpy(dtype=np.float32)
    battery = Battery(
        power_mw=5.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.94868,
        eta_discharge=0.94868,
        degradation_aud_mwh=10.0,
        connection_mw=5.0,
    )
    critic, history, kkt_failures = train_v19(
        frame,
        feats,
        prices,
        battery,
        torch.device("cpu"),
        seed=seed,
        epochs=int(job["epochs"]),
        num_scenarios=32,
        spike_weight=0.0,
        reserve_weight=0.0,
        reserve_qp_mwh=0.0,
        p_d_grid=V19_GRID,
        level_loss=job["objective"],
        quantile_tau=float(job["quantile_tau"]),
        valid_range=valid_range,
    )
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINT_DIR / f"{TAG}_seed_{seed}.pt"
    torch.save(critic.state_dict(), checkpoint)
    history.to_csv(CHECKPOINT_DIR / f"{TAG}_seed_{seed}_history.csv", index=False)
    metadata = dict(
        checkpoint=str(checkpoint.relative_to(ROOT)),
        tag=TAG,
        seed=seed,
        epochs=int(job["epochs"]),
        objective=job["objective"],
        quantile_tau=float(job["quantile_tau"]),
        spike_weight=0.0,
        augment=False,
        train_panel="v26_train_pre_feb_2025",
        rows=int(len(frame)),
        valid_rows=int(len(valid_range)),
        valid_ranges=quality["valid_ranges"],
        severe_5k_intervals=quality["severe_5k_intervals"],
        severe_15k_intervals=quality["severe_15k_intervals"],
        timestamp_min=str(frame.timestamp.min()),
        timestamp_max=str(frame.timestamp.max()),
        kkt_failures=int(kkt_failures),
        code_commit=job["commit"],
        code_state="V26 working tree",
        panel_quality_sha256=_sha256(PANEL / "quality.json"),
        panel_market_sha256=_sha256(PANEL / "market.csv"),
        note=(
            "Strictly pre-February 2025 critic. September 2024 through January "
            "2025 only; February/April/October 2025 never enter training."
        ),
    )
    (CHECKPOINT_DIR / f"{TAG}_seed_{seed}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return metadata


def main(seeds: list[int], epochs: int, workers: int, objective: str, tau: float) -> None:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    jobs = [
        dict(
            seed=seed,
            epochs=epochs,
            objective=objective,
            quantile_tau=tau,
            commit=commit,
        )
        for seed in seeds
    ]
    if workers <= 1:
        records = [_train_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(_train_one, jobs))
    for record in records:
        print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--objective", choices=["mse", "pinball"], default="mse")
    parser.add_argument("--quantile-tau", type=float, default=0.05)
    args = parser.parse_args()
    main(args.seeds, args.epochs, args.workers, args.objective, args.quantile_tau)
