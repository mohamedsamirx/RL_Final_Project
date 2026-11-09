"""V26 finite-sample selection bound and LOO summary.

Standard uniform-convergence bound for selecting one shield from K candidates
on n validation events.  The point is not the bound's novelty; it is that the
V25.3/V26 validation blocks are far too small for the bound to certify the
observed advantage.  The paired-difference version is the practical lever.
"""

from __future__ import annotations

import json
import math

import pandas as pd

from v26_common import OUT


def bound(*, B: float, K: int, n: int, delta: float = 0.05) -> float:
    if n <= 0:
        return float("inf")
    return B * math.sqrt(math.log(2.0 * K / delta) / (2.0 * n))


def required_events(*, B: float, K: int, delta: float, effect: float) -> int:
    return int(math.ceil(2.0 * B**2 * math.log(2.0 * K / delta) / effect**2))


def main() -> None:
    rows = []
    for label, B, K, n in (
        ("V25.3 two-event shield block", 20_000.0, 24, 2),
        ("V26 three-event shield block", 20_000.0, 24, 3),
        ("V25 14-window test panel", 20_000.0, 24, 14),
        ("V26 paired, wide range", 6_000.0, 2, 3),
        ("V26 paired, narrow range", 2_000.0, 2, 3),
    ):
        epsilon = bound(B=B, K=K, n=n)
        rows.append(
            dict(
                setting=label,
                B_aud=B,
                K=K,
                n=n,
                epsilon_aud=epsilon,
                two_epsilon_aud=2.0 * epsilon,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v26_selection_bound.csv", index=False)
    effect = 1_567.0
    payload = dict(
        table=table.to_dict("records"),
        observed_v253_effect_aud=effect,
        required_events={
            "full_range_B20000_K24": required_events(
                B=20_000.0, K=24, delta=0.05, effect=effect
            ),
            "paired_B6000_K2": required_events(
                B=6_000.0, K=2, delta=0.05, effect=effect
            ),
            "paired_B2000_K2": required_events(
                B=2_000.0, K=2, delta=0.05, effect=effect
            ),
        },
        note=(
            "The full-range bound is vacuous at n=3: 42,792 AUD for a 1,567 AUD "
            "effect. Paired differences and a smaller candidate class are the "
            "only paths to a non-vacuous certification without thousands of events."
        ),
    )
    loo_path = OUT / "v26_loo.csv"
    if loo_path.exists():
        loo = pd.read_csv(loo_path)
        payload["loo"] = loo.to_dict("records")
        payload["loo_selected_candidates"] = loo.candidate.tolist()
        payload["loo_unique_candidates"] = int(loo.candidate.nunique())
    (OUT / "v26_selection_bound.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    print(table.to_string(index=False))
    print(json.dumps(payload["required_events"], indent=2))


if __name__ == "__main__":
    main()
