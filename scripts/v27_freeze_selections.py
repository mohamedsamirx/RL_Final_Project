"""Freeze the V27 selection protocols for the prospective December 2026 window."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


def _pool() -> dict[str, list[list[float]]]:
    payload = json.loads((OUT / "v27_candidate_returns.json").read_text())
    return {item["candidate"]: item["ladder"] for item in payload["pool"]}


def main() -> None:
    pool = _pool()
    three = pd.read_csv(OUT / "v27_selection_rules.csv").set_index("rule")
    clean_raw = pd.read_csv(OUT / "v27_regime_selection.csv")
    clean_raw = clean_raw[clean_raw.block == "clean6"].set_index("rule")
    clean_norm = pd.read_csv(OUT / "v27_normalized_selection.csv")
    clean_norm = clean_norm[clean_norm.block == "clean6"].set_index("rule")
    independent = pd.read_csv(OUT / "v27_independent_selection.csv")
    independent = independent[
        (independent.block == "indep8") & (independent.family == "normalized")
    ].set_index("rule")
    selections = dict(
        schema_version=1,
        frozen="2026-11-09",
        pools=dict(three_event=pool),
        three_event={
            rule: dict(
                candidate=row.candidate,
                ladder=pool[row.candidate],
                test_mean=float(row.test_mean),
            )
            for rule, row in three.iterrows()
        },
        clean6=dict(
            raw={
                rule: dict(candidate=row.candidate, ladder=pool[row.candidate])
                for rule, row in clean_raw.iterrows()
            },
            normalized={
                rule: dict(candidate=row.candidate, ladder=pool[row.candidate])
                for rule, row in clean_norm.iterrows()
            },
        ),
        independent8={
            rule: dict(
                candidate=row.candidate,
                ladder=pool[row.candidate],
                test_mean=float(row.test_mean),
            )
            for rule, row in independent.iterrows()
        },
        primary=dict(
            name="independent8_normalized_mean_min",
            candidate=str(independent.loc["mean_min", "candidate"]),
            ladder=pool[str(independent.loc["mean_min", "candidate"])],
            rule="normalize each event by the tuned scalar; maximize mean + 0.25*min",
        ),
        secondary=[
            dict(
                name="clean6_normalized_paired_minimax",
                candidate=str(clean_norm.loc["paired_minimax", "candidate"]),
                ladder=pool[str(clean_norm.loc["paired_minimax", "candidate"])],
            ),
            dict(
                name="three_event_mean_min",
                candidate=str(three.loc["mean_min", "candidate"]),
                ladder=pool[str(three.loc["mean_min", "candidate"])],
            ),
            dict(
                name="three_event_paired_minimax",
                candidate=str(three.loc["paired_minimax", "candidate"]),
                ladder=pool[str(three.loc["paired_minimax", "candidate"])],
            ),
        ],
        note=(
            "The protocols disagree. The December 2026 window can therefore "
            "discriminate among them; the independent8 mean+min is primary "
            "because its block excludes V26 tuning and shield validation."
        ),
    )
    grid_path = OUT / "v27_grid_selection.json"
    if grid_path.exists():
        grid = json.loads(grid_path.read_text())
        selected = grid["selected"]
        selections["secondary"].append(
            dict(
                name="grid210_normalized_mean_min",
                candidate=selected["candidate"],
                ladder=selected["ladder"],
            )
        )
        selections["secondary"].append(
            dict(
                name="ten_event_gain_median",
                candidate="pool_11",
                ladder=pool["pool_11"],
            )
        )
        selections["grid210"] = dict(
            candidate=selected["candidate"],
            ladder=selected["ladder"],
            validation_score=selected["score"],
            test_mean=grid.get("test", {}).get("mean"),
            test_regret_scalar=grid.get("test", {}).get("regret_scalar"),
            note="Predeclared 210-ladder robustness check; exact ladder is a near-tie.",
        )
    selections["note"] = (
        selections["note"]
        + " The 210-grid selects a different near-tie (6/6/6/2), so the exact "
        "ladder is not identified; the protection level is."
    )
    (OUT / "v27_frozen_selections.json").write_text(
        json.dumps(selections, indent=2) + "\n"
    )
    print(json.dumps(selections["primary"], indent=2))
    print("secondary", [item["candidate"] for item in selections["secondary"]])
    print("independent", {k: v["candidate"] for k, v in selections["independent8"].items()})


if __name__ == "__main__":
    main()
