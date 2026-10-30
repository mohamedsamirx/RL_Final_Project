"""Post-hoc daily concentration diagnostic for a completed replication block.

This reads frozen block-1 outputs only.  It is descriptive, was specified
after the block result, and cannot select a policy, day, seed or horizon.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mechanism_replication"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(index):
    config = json.loads((ROOT / "configs/mechanism_replication.json").read_text())
    block = config["blocks"][index]
    folder = OUT / block["name"]
    verification = json.loads((folder / "verification.json").read_text())
    assert verification["passed"]
    summary = pd.read_csv(folder / "summary.csv")
    market = pd.read_csv(folder / "market.csv")
    market.timestamp = pd.to_datetime(market.timestamp)
    test = market.iloc[6048:]
    joint = {
        path: pd.read_csv(folder / f"joint_{path}_daily.csv")
        for path in config["paths"]
    }
    records = []
    for row in summary.itertuples(index=False):
        daily = pd.read_csv(folder / f"{row.family}_{row.seed}_{row.path}_daily.csv")
        joint_daily = joint[row.path]
        assert len(daily) == len(joint_daily) == 7
        delta = daily.incremental_value_aud.to_numpy(float) - joint_daily.incremental_value_aud.to_numpy(float)
        np.testing.assert_allclose(delta.sum(), row.delta_aud, atol=1e-8, rtol=0)
        for day, value in zip(daily.start.astype(str), delta):
            records.append(
                dict(
                    block=block["name"],
                    family=row.family,
                    seed=int(row.seed),
                    path=int(row.path),
                    day=day[:10],
                    delta_aud=float(value),
                )
            )
    detail = pd.DataFrame(records)
    daily = (
        detail.groupby(["block", "family", "day"], sort=True)["delta_aud"]
        .agg(["mean", "min", "max", "count"])
        .reset_index()
    )
    daily.to_csv(folder / "posthoc_daily_differences.csv", index=False)
    report = dict(
        status="posthoc_descriptive_not_a_selection_rule",
        block=block["name"],
        source_script_sha256=digest(Path(__file__)),
        block_verification_sha256=digest(folder / "verification.json"),
        n_daily_observations=len(detail),
        per_family={
            family: {
                "daily_mean_delta_aud": daily.loc[daily.family == family, "mean"].round(8).tolist(),
                "week_sum_mean_delta_aud": float(
                    daily.loc[daily.family == family, "mean"].sum()
                ),
            }
            for family in summary.family.drop_duplicates()
        },
        market=dict(
            test_start=str(test.timestamp.iloc[0]),
            test_end=str(test.timestamp.iloc[-1]),
            max_rrp_aud_mwh=float(test.RRP.max()),
            intervals_rrp_ge_1000=int((test.RRP >= 1000).sum()),
            max_r6_aud_mw=float(test.RAISE6SECRRP.max()),
            intervals_r6_ge_100=int((test.RAISE6SECRRP >= 100).sum()),
        ),
        limitations=[
            "one post-hoc week; the final-day concentration may not recur",
            "equal seed/path daily means are descriptive, not independent market days",
            "no policy, day, seed or horizon was selected from this diagnostic",
            "August 2025 remains untouched",
        ],
    )
    (folder / "posthoc_daily.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, required=True)
    args = parser.parse_args()
    main(args.block)
