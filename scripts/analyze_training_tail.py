"""Inverse-probability summaries for the fixed-policy training-tail diagnostic.

Reads only the frozen producer tables.  It does not fit, tune, or select a model.
All weighted quantities use the original origin inclusion probability.  The nine
SOC values per origin are a fixed design grid and are never counted as nine
independent market events.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from training_tail_core import (
    LEARNER_METRICS,
    origin_table,
    stratified_summary,
    summarize_origins,
    summarize_values,
    weighted_mean,
    weighted_median,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/training_tail"
ANALYSIS = OUT / "analysis"
REF = ROOT / "reports/expert_selector"
EXPECTED_STATES = 6921
EXPECTED_ORIGINS = 769
EXPECTED_BRANCHES = EXPECTED_STATES * 8
EXPECTED_CANDIDATES = EXPECTED_STATES * 4


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def load_states(weeks):
    frames = []
    for week in weeks:
        frame = read_csv(OUT / week / "state_scores.csv")
        frame["week"] = week
        frames.append(frame)
    states = pd.concat(frames, ignore_index=True)
    states["low_soc"] = states["energy_mwh"] <= 1.0
    states["high_soc"] = states["energy_mwh"] >= 19.0
    return states


def build_strata(states, weeks):
    strata = {"all_origins": np.ones(len(states), dtype=bool)}
    for name, mask in (
        ("rare_price_origin", states["rare"].to_numpy(bool)),
        ("nonrare_price_origin", ~states["rare"].to_numpy(bool)),
        ("energy_spike_origin", states["energy_spike"].to_numpy(bool)),
        ("reserve_price_high_origin", states["reserve_price_high"].to_numpy(bool)),
        ("low_soc_le_1_mwh", states["low_soc"].to_numpy(bool)),
        ("high_soc_ge_19_mwh", states["high_soc"].to_numpy(bool)),
        ("distinct_first_controls", states["distinct_controls"].to_numpy(bool)),
    ):
        strata[name] = mask
    for week in weeks:
        strata[f"week::{week}"] = (states["week"] == week).to_numpy(bool)
    return strata


def learner_summary(states):
    rows = []
    for column in LEARNER_METRICS:
        kind, seed, _ = column.split("_", 2)
        for scope, part in [("pooled", states), *[(w, states[states.week == w]) for w in states.week.unique()]]:
            values = part[column].to_numpy(float)
            weights = part["weight"].to_numpy(float)
            material = values > 1.0
            rows.append(
                dict(
                    model=kind,
                    seed=int(seed),
                    scope=scope,
                    states=len(part),
                    origins=int(part.groupby(["week", "decision_index"]).ngroups),
                    raw_mean_gap_aud=float(values.mean()),
                    weighted_mean_gap_aud=weighted_mean(values, weights),
                    raw_median_gap_aud=float(np.median(values)),
                    weighted_median_gap_aud=weighted_median(values, weights),
                    max_gap_aud=float(values.max()),
                    gaps_over_1_aud=int(material.sum()),
                    origins_with_gap_over_1_aud=int(
                        part.loc[material].groupby(["week", "decision_index"]).ngroups
                    ),
                )
            )
    return pd.DataFrame(rows)


def material_origin_table(origins):
    table = origins[origins["any_material"].astype(bool)].copy()
    table = table.sort_values(
        ["max_shortfall_aud", "week", "decision_index"], ascending=[False, True, True]
    )
    return table


def main():
    if ANALYSIS.exists() and any(ANALYSIS.iterdir()):
        raise RuntimeError("Refusing to overwrite existing training-tail analysis")
    spec = json.loads((OUT / "spec.json").read_text())
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    if complete["status"] != "complete" or complete["August_accessed"] is not False:
        raise RuntimeError("Producer is incomplete or accessed August")
    weeks = list(complete["weeks"])
    states = load_states(weeks)
    if len(states) != EXPECTED_STATES:
        raise RuntimeError(f"Expected {EXPECTED_STATES} states, found {len(states)}")
    if states.groupby(["week", "decision_index"]).ngroups != EXPECTED_ORIGINS:
        raise RuntimeError("Eligible origin count changed")
    for week in weeks:
        candidates = read_csv(OUT / week / "candidates.csv")
        branches = read_csv(OUT / week / "branches.csv")
        expected_states = int((states.week == week).sum())
        if len(candidates) != expected_states * 4 or len(branches) != expected_states * 8:
            raise RuntimeError(f"Candidate/branch count mismatch in {week}")

    ANALYSIS.mkdir(parents=True)
    origins = origin_table(states)
    # Attach the realized origin price context for descriptive figures only.
    config = json.loads((REF / "run_spec.json").read_text())["config"]
    price_frames = []
    for block in config["train_windows"]:
        market = pd.read_csv(ROOT / block["market"])
        part = origins[origins.week == block["name"]].copy()
        rows = market.iloc[part.decision_index.to_numpy(int)]
        part["rrp_aud_mwh"] = rows.RRP.to_numpy(float)
        part["reserve_price_aud_mw"] = rows.RAISE6SECRRP.to_numpy(float)
        part["solar_mw"] = rows.solar_mw.to_numpy(float)
        price_frames.append(part)
    origins = pd.concat(price_frames, ignore_index=True)
    states = states.merge(
        origins[["week", "decision_index", "rrp_aud_mwh", "reserve_price_aud_mw", "solar_mw"]],
        on=["week", "decision_index"],
        how="left",
        validate="many_to_one",
    )
    states.to_csv(ANALYSIS / "states.csv", index=False)
    origins.to_csv(ANALYSIS / "origins.csv", index=False)
    summarize_values(states).to_csv(ANALYSIS / "state_summary.csv", index=False)
    summarize_origins(origins).to_csv(ANALYSIS / "origin_presence_summary.csv", index=False)
    stratified_summary(states, origins, build_strata(states, weeks)).to_csv(
        ANALYSIS / "strata_summary.csv", index=False
    )
    learner_summary(states).to_csv(ANALYSIS / "learner_summary.csv", index=False)
    material_origin_table(origins).to_csv(
        ANALYSIS / "material_origins.csv", index=False
    )

    week_rows = []
    for week in weeks:
        part = states[states.week == week]
        origin_part = origins[origins.week == week]
        row = dict(
            week=week,
            origins=int(len(origin_part)),
            states=int(len(part)),
            rare_origins=int(origin_part.rare.sum()),
            energy_spike_origins=int(origin_part.energy_spike.sum()),
            reserve_high_origins=int(origin_part.reserve_price_high.sum()),
            material_origins=int(origin_part.any_material.sum()),
            disjoint_origins=int(origin_part.any_disjoint.sum()),
            prefix_disjoint_origins=int(origin_part.any_prefix_disjoint.sum()),
            material_state_occurrences=int(part.material.sum()),
            disjoint_state_occurrences=int(part.disjoint.sum()),
            distinct_control_state_occurrences=int(part.distinct_controls.sum()),
            raw_mean_shortfall_aud=float(part.shortfall_aud.mean()),
            weighted_mean_shortfall_aud=weighted_mean(
                part.shortfall_aud, part.weight
            ),
            raw_mean_correction_span_aud=float(part.correction_span_aud.mean()),
            weighted_mean_correction_span_aud=weighted_mean(
                part.correction_span_aud, part.weight
            ),
            max_shortfall_aud=float(part.shortfall_aud.max()),
        )
        week_rows.append(row)
    pd.DataFrame(week_rows).to_csv(ANALYSIS / "week_summary.csv", index=False)

    origin_presence = summarize_origins(origins).set_index("property")
    pooled = summarize_values(
        states, value_columns=("shortfall_aud", "correction_span_aud", "joint_gap_aud")
    ).set_index("metric")

    def value(metric, field):
        return float(pooled.loc[metric, field])

    summary = dict(
        status="analysis_complete_not_yet_reported",
        scope=spec["scope"],
        weeks=weeks,
        week_count=len(weeks),
        eligible_origins=EXPECTED_ORIGINS,
        origins=EXPECTED_ORIGINS,
        states=EXPECTED_STATES,
        candidate_rows=EXPECTED_CANDIDATES,
        branch_rows=EXPECTED_BRANCHES,
        rare_origins=int(origins.rare.sum()),
        energy_spike_origins=int(origins.energy_spike.sum()),
        reserve_price_high_origins=int(origins.reserve_price_high.sum()),
        material_origins=int(origins.any_material.sum()),
        material_state_occurrences=int(states.material.sum()),
        disjoint_origins=int(origins.any_disjoint.sum()),
        disjoint_state_occurrences=int(states.disjoint.sum()),
        prefix_disjoint_origins=int(origins.any_prefix_disjoint.sum()),
        material_origin_fraction_raw=float(origin_presence.loc["any_material", "origin_fraction"]),
        material_origin_fraction_weighted=float(
            origin_presence.loc["any_material", "weighted_fraction"]
        ),
        disjoint_origin_fraction_raw=float(origin_presence.loc["any_disjoint", "origin_fraction"]),
        disjoint_origin_fraction_weighted=float(
            origin_presence.loc["any_disjoint", "weighted_fraction"]
        ),
        raw_mean_shortfall_aud=value("shortfall_aud", "raw_mean"),
        weighted_mean_shortfall_aud=value("shortfall_aud", "weighted_mean"),
        raw_median_shortfall_aud=value("shortfall_aud", "raw_median"),
        weighted_median_shortfall_aud=value("shortfall_aud", "weighted_median"),
        max_shortfall_aud=float(states.shortfall_aud.max()),
        raw_mean_correction_span_aud=value("correction_span_aud", "raw_mean"),
        weighted_mean_correction_span_aud=value("correction_span_aud", "weighted_mean"),
        raw_median_correction_span_aud=value("correction_span_aud", "raw_median"),
        weighted_median_correction_span_aud=value("correction_span_aud", "weighted_median"),
        raw_mean_joint_gap_aud=value("joint_gap_aud", "raw_mean"),
        weighted_mean_joint_gap_aud=value("joint_gap_aud", "weighted_mean"),
        by_week=pd.DataFrame(week_rows).to_dict("records"),
        limitations=[
            "reused training-grid origins, not states visited by any policy",
            "nine fixed SOC values per origin are not independent market events",
            "rare origins were included with probability one; non-rare with 1/12",
            "future requests follow one saved historical IID path, not its distribution",
            "fixed joint_nominal continuation is not an optimal Q or an upper bound",
            "raw pooled means overweight the June block because it contains more included origins",
            "no August data, learner fitting, promotion, or statistical market inference",
        ],
    )
    (ANALYSIS / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
