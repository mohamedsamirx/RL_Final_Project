"""Pure helpers for inverse-probability summaries of the training-tail diagnostic.

The training grid is a stratified origin sample: rare-price origins were included
with probability one, other origins with probability 1/12.  The nine SOC values
are a fixed design grid, not a random sample.  These helpers therefore keep
origin-level and state-level summaries separate and never treat the nine SOC
values as independent market origins.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = (
    "shortfall_aud",
    "correction_span_aud",
    "joint_gap_aud",
    "disjoint",
    "material",
    "prefix_disjoint",
    "distinct_controls",
)
LEARNER_METRICS = tuple(
    f"{kind}_{seed}_gap_aud"
    for kind in ("fqi", "adv")
    for seed in (42, 43, 44)
)
ANY_COLUMNS = ("disjoint", "material", "prefix_disjoint")


def _finite_positive(values, weights):
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.shape != w.shape or x.ndim != 1:
        raise ValueError("values and weights must be matching one-dimensional arrays")
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return x[mask], w[mask]


def weighted_mean(values, weights):
    """Inverse-inclusion-probability weighted mean; NaN when no usable row."""
    x, w = _finite_positive(values, weights)
    if len(x) == 0:
        return float("nan")
    return float(np.average(x, weights=w))


def weighted_median(values, weights):
    """Weighted median using the smallest cumulative weight reaching 1/2."""
    x, w = _finite_positive(values, weights)
    if len(x) == 0:
        return float("nan")
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    cumulative = np.cumsum(w)
    return float(x[int(np.searchsorted(cumulative, cumulative[-1] / 2.0))])


def origin_table(states, mean_columns=METRICS, any_columns=ANY_COLUMNS):
    """Aggregate the nine fixed SOC states into one descriptive row per origin."""
    required = {"week", "decision_index", "weight", "energy_mwh", *mean_columns, *any_columns}
    missing = required.difference(states.columns)
    if missing:
        raise ValueError(f"Missing state columns: {sorted(missing)}")
    rows = []
    grouped = states.groupby(["week", "decision_index"], sort=True)
    for (week, decision_index), part in grouped:
        weights = part["weight"].to_numpy(float)
        if not np.allclose(weights, weights[0], atol=0.0, rtol=0.0):
            raise ValueError("An origin's nine SOC states must share one inclusion weight")
        row = dict(
            week=week,
            decision_index=int(decision_index),
            offset=int(decision_index) - 6048,
            timestamp=str(part["timestamp"].iloc[0]),
            weight=float(weights[0]),
            soc_states=len(part),
            rare=bool(part["rare"].any()),
            energy_spike=bool(part["energy_spike"].any()),
            reserve_price_high=bool(part["reserve_price_high"].any()),
        )
        for column in mean_columns:
            row[f"mean_{column}"] = float(part[column].astype(float).mean())
        for column in any_columns:
            row[f"any_{column}"] = bool(part[column].astype(bool).any())
        row["material_soc_states"] = int(part["material"].astype(bool).sum())
        row["max_shortfall_aud"] = float(part["shortfall_aud"].max())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_values(frame, value_columns=METRICS, weight_column="weight"):
    """Raw and inverse-probability-weighted descriptive summaries."""
    records = []
    for column in value_columns:
        values = frame[column].to_numpy(float)
        weights = frame[weight_column].to_numpy(float)
        finite = np.isfinite(values)
        records.append(
            dict(
                metric=column,
                n=int(finite.sum()),
                raw_mean=float(np.mean(values[finite])) if finite.any() else None,
                raw_median=float(np.median(values[finite])) if finite.any() else None,
                raw_p90=float(np.quantile(values[finite], 0.9)) if finite.any() else None,
                weighted_mean=weighted_mean(values, weights),
                weighted_median=weighted_median(values, weights),
                positive=int(np.sum(values[finite] > 0)),
                over_one_aud=int(np.sum(values[finite] > 1.0)),
            )
        )
    return pd.DataFrame(records)


def summarize_origins(origins, weight_column="weight"):
    """Origin-level presence and weighted fractions.

    The denominator is all sampled origins with positive weight; the numerator
    is origins where at least one of the nine SOC states has the property.  These
    are descriptive fractions of the sampled origin population, not independent
    market-event probabilities.
    """
    weights = origins[weight_column].to_numpy(float)
    total = float(weights.sum())
    records = []
    for column in (
        "any_disjoint",
        "any_material",
        "any_prefix_disjoint",
        "any_distinct_controls",
    ):
        if column not in origins:
            continue
        mask = origins[column].to_numpy(bool)
        records.append(
            dict(
                property=column,
                origins=int(mask.sum()),
                origin_fraction=float(mask.mean()) if len(mask) else None,
                weighted_fraction=float(weights[mask].sum() / total) if total else None,
            )
        )
    return pd.DataFrame(records)


def stratified_summary(states, origins, strata, weight_column="weight"):
    """Raw and weighted summaries for a named origin/state stratum.

    The legacy ``weighted_material_origin_fraction`` means materiality anywhere
    on an origin's full nine-SOC grid, conditional on that origin having a state
    represented in this stratum. For SOC/control strata this differs from
    materiality within the restricted stratum. State metrics use only its rows.
    """
    records = []
    for name, state_mask in strata.items():
        state_part = states.loc[state_mask]
        keys = state_part[["week", "decision_index"]].drop_duplicates()
        origin_part = origins.merge(keys, on=["week", "decision_index"], how="inner")
        record = dict(
            stratum=name,
            state_occurrences=len(state_part),
            origins=len(origin_part),
            rare_origins=int(origin_part["rare"].astype(bool).sum()),
            energy_spike_origins=int(origin_part["energy_spike"].astype(bool).sum()),
            reserve_high_origins=int(
                origin_part["reserve_price_high"].astype(bool).sum()
            ),
        )
        if len(origin_part):
            record["weighted_origin_share"] = float(
                origin_part[weight_column].sum() / origins[weight_column].sum()
            )
            record["weighted_material_origin_fraction"] = float(
                origin_part.loc[origin_part["any_material"].astype(bool), weight_column].sum()
                / origin_part[weight_column].sum()
            )
        else:
            record["weighted_origin_share"] = None
            record["weighted_material_origin_fraction"] = None
        for column in ("shortfall_aud", "correction_span_aud", "joint_gap_aud"):
            values = state_part[column].to_numpy(float)
            weights = state_part[weight_column].to_numpy(float)
            record[f"raw_mean_{column}"] = float(values.mean()) if len(values) else None
            record[f"weighted_mean_{column}"] = weighted_mean(values, weights)
            record[f"median_{column}"] = (
                float(np.median(values)) if len(values) else None
            )
        record["material_state_occurrences"] = int(
            state_part["material"].astype(bool).sum()
        )
        record["state_material_fraction_raw"] = float(
            state_part["material"].astype(bool).mean()
        )
        record["state_material_fraction_weighted"] = weighted_mean(
            state_part["material"].astype(float), state_part[weight_column]
        )
        record["disjoint_state_occurrences"] = int(
            state_part["disjoint"].astype(bool).sum()
        )
        records.append(record)
    return pd.DataFrame(records)
