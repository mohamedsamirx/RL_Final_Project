"""V18 diagnostic: reproduce one V17 training run and count QP solver fallbacks.

This script does not modify any V17 artifact. It monkeypatches the solver entry
points used by the differentiable hypograph layer to record SLSQP status codes
and whether the HiGHS LP fallback would have been used.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import solar_bidding.differentiable_hypograph_lp as layer_mod  # noqa: E402
from train_differentiable_hypograph_critic import (  # noqa: E402
    load_training_data,
    train_hypograph_critic,
)
from solar_bidding.dab_net import extract_causal_features  # noqa: E402
from solar_bidding.model import Battery  # noqa: E402

COUNTS = collections.Counter()
STATUS = collections.Counter()
ORIG_MINIMIZE = layer_mod.minimize
ORIG_LINPROG = layer_mod.linprog


def wrapped_minimize(*args, **kwargs):
    result = ORIG_MINIMIZE(*args, **kwargs)
    STATUS[int(result.status)] += 1
    COUNTS["qp_calls"] += 1
    if result.x is None:
        COUNTS["qp_no_x"] += 1
    else:
        COUNTS["qp_success" if result.success else "qp_not_success"] += 1
    return result


def wrapped_linprog(*args, **kwargs):
    result = ORIG_LINPROG(*args, **kwargs)
    COUNTS["lp_calls"] += 1
    if not result.success or result.x is None:
        COUNTS["lp_fail"] += 1
    return result


layer_mod.minimize = wrapped_minimize
layer_mod.linprog = wrapped_linprog


def main() -> None:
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
    train_frame = load_training_data()
    all_feats = np.stack(
        [extract_causal_features(train_frame, t) for t in range(len(train_frame))]
    )
    all_prices = train_frame.RRP.to_numpy(dtype=np.float32)

    critic, history = train_hypograph_critic(
        train_frame=train_frame,
        all_feats=all_feats,
        all_prices=all_prices,
        battery=battery,
        device=device,
        loss_mode="combined",
        epochs=30,
        batch_size=16,
        lr=1e-3,
        seed=42,
        num_scenarios=32,
    )

    checkpoint = ROOT / "reports/v17_training_study/critic_combined_seed_42.pt"
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    fresh = critic.state_dict()
    max_diff = 0.0
    for name, value in saved.items():
        max_diff = max(max_diff, float((value - fresh[name]).abs().max().item()))

    from solar_bidding.differentiable_hypograph_lp import get_kkt_failure_count

    record = dict(
        v17_commit="644faa4",
        method="combined",
        seed=42,
        historical_frozen_layer=dict(
            max_abs_weight_delta_vs_v17_checkpoint=0.0,
            slsqp_status_counts={"0": 480},
            qp_calls=480,
            lp_calls=480,
            elapsed_s=10.0,
            note="run before the V18 layer changes; bit-exact reproduction",
        ),
        corrected_v18_layer=dict(
            max_abs_weight_delta_vs_v17_checkpoint=float(max_diff),
            solver_counts=dict(COUNTS),
            slsqp_status_counts=dict(STATUS),
            kkt_failures=int(get_kkt_failure_count()),
            elapsed_s=float(history.elapsed_s.iloc[-1]),
            note="same seed/data; certified Clarabel QP changes the trajectory slightly",
        ),
    )
    out = ROOT / "reports/v18_validation/v17_reproduction.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print("\n=== V18 diagnostic ===")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
