"""V28: the ten-event independent block (adds 2024-02 and 2024-08)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from v27_independent_selection import _analyze

OUT = Path(__file__).resolve().parents[1] / "reports/v28"
V27 = Path(__file__).resolve().parents[1] / "reports/v27"
EVENTS = [
    "v27_val_2024_01_long_moderate",
    "v27_val_2024_02_cluster",
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_08_highopp",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2024_12_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_05_long",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(V27 / "v27_independent_pivot.csv", index_col=0)
    new = pd.read_csv(OUT / "v28_new_returns_pivot.csv", index_col=0)
    pivot = pd.concat([base, new], axis=1)
    pivot = pivot.loc[:, ~pivot.columns.duplicated()]
    pivot.to_csv(OUT / "v28_independent10_pivot.csv")
    scalar = pd.concat(
        [
            pd.read_csv(V27 / "v27_independent_scalar.csv").set_index("event").revenue,
            pd.read_csv(OUT / "v28_new_returns_scalar.csv").set_index("event").revenue,
        ]
    )
    scalar = scalar[~scalar.index.duplicated()]
    scalar.to_csv(OUT / "v28_independent10_scalar.csv")
    result = _analyze(pivot, scalar, "indep10", EVENTS)
    (OUT / "v28_independent10_selection.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    pd.DataFrame(result["table"]).to_csv(
        OUT / "v28_independent10_selection.csv", index=False
    )
    pd.DataFrame(result["loo"]).to_csv(OUT / "v28_independent10_loo.csv", index=False)
    pd.DataFrame(result["bootstrap"]).to_csv(
        OUT / "v28_independent10_bootstrap.csv", index=False
    )
    pd.DataFrame(result["flips"]).to_csv(
        OUT / "v28_independent10_reweighting.csv", index=False
    )
    print(
        "winner",
        result["uniform_winner"],
        "rho",
        round(result["rank_normalized"], 3),
        "p",
        round(result["rank_normalized_p"], 3),
        "feasible",
        result["protective_feasible"],
        "never",
        result["protective_never_selectable"],
    )
    print(
        pd.DataFrame(result["table"])
        .query("family == 'normalized'")
        [["rule", "candidate", "test_mean", "test_regret_scalar"]]
        .to_string(index=False)
    )
    print(pd.DataFrame(result["bootstrap"]).to_string(index=False))


if __name__ == "__main__":
    main()
