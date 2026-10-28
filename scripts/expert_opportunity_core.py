"""Pure helpers for the post-hoc expert opportunity diagnostic."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

EXPERTS = ("energy_only", "joint_nominal", "q_persistence", "fixed_mark")
PHYSICAL_TOLERANCE = 1e-7


def deterministic_sample_offsets(prices, reserve_prices, stop=2015, stride=12,
                                 energy_threshold=1000.0, reserve_threshold=100.0):
    """Return fixed stride-plus-rare offsets and explicit inclusion reasons."""
    p, q = np.asarray(prices, float), np.asarray(reserve_prices, float)
    if p.shape != q.shape or p.ndim != 1 or stop > len(p) or stop <= 0 or stride <= 0:
        raise ValueError("Invalid diagnostic sampling inputs")
    reasons = {}
    for i in range(stop):
        regular = i % stride == 0
        rare_energy = abs(p[i]) >= energy_threshold
        rare_reserve = q[i] >= reserve_threshold
        if regular or rare_energy or rare_reserve:
            tags = []
            if regular:
                tags.append("stride")
            if rare_energy:
                tags.append("rare_energy_price")
            if rare_reserve:
                tags.append("rare_reserve_price")
            reasons[i] = tuple(tags)
    return tuple(reasons), reasons


def first_representative_groups(signatures, tolerance=PHYSICAL_TOLERANCE):
    """Group by max-norm tolerance to first-seen representatives (not transitive)."""
    x = np.asarray(signatures, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or tolerance < 0:
        raise ValueError("Invalid signatures")
    reps, labels = [], []
    for row in x:
        distances = [float(np.max(np.abs(row - rep))) for rep in reps]
        match = next((j for j, distance in enumerate(distances) if distance <= tolerance), None)
        if match is None:
            match = len(reps)
            reps.append(row.copy())
        labels.append(match)
    return np.asarray(labels, dtype=int), np.asarray(reps, dtype=float)


def pairwise_equivalence(sample_id, expert_names, signatures, kind,
                         tolerance=PHYSICAL_TOLERANCE):
    names = tuple(expert_names)
    x = np.asarray(signatures, dtype=float)
    if x.shape[0] != len(names) or len(names) != len(set(names)):
        raise ValueError("Expert/signature mismatch")
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            distance = float(np.max(np.abs(x[i] - x[j])))
            rows.append(dict(sample_id=sample_id, action_kind=kind,
                             expert_a=names[i], expert_b=names[j],
                             max_abs_difference=distance,
                             equivalent=bool(distance <= tolerance),
                             tolerance=tolerance))
    return rows


def branch_expected(no_call, full_call, probability):
    a, b = np.asarray(no_call, float), np.asarray(full_call, float)
    if a.shape != b.shape or not 0 <= probability <= 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid activation branches")
    return (1.0 - probability) * a + probability * b


def shaped_marked_value(cash, passive_solar_cash, current_soc, next_soc, terminal, scale=100.0):
    """Match selector's telescoping shaped reward, returned in AUD and scaled units."""
    values = np.asarray([cash, passive_solar_cash, current_soc, next_soc, terminal, scale], float)
    if not np.isfinite(values).all() or scale <= 0:
        raise ValueError("Invalid marked reward inputs")
    marked = float(cash + terminal * (next_soc - current_soc))
    shaped = float((cash - passive_solar_cash + terminal * (next_soc - current_soc)) / scale)
    return marked, shaped


def branch_continued_score(reward_no_call, next_value_no_call, reward_full_call,
                           next_value_full_call, probability):
    """One additional Bellman backup over the two activation branches."""
    no = np.asarray(reward_no_call, float) + np.asarray(next_value_no_call, float)
    full = np.asarray(reward_full_call, float) + np.asarray(next_value_full_call, float)
    return branch_expected(no, full, probability)


def chosen_gap(scores, chosen_index):
    x = np.asarray(scores, float)
    if x.shape != (len(EXPERTS),) or not np.isfinite(x).all() or not 0 <= chosen_index < len(EXPERTS):
        raise ValueError("Invalid action scores")
    return float(x.max() - x[chosen_index])


def top_gap_concentration(gaps, fractions=(0.01, 0.05, 0.10)):
    x = np.asarray(gaps, float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or (x < -1e-8).any():
        raise ValueError("Expected nonnegative local gaps")
    x = np.maximum(x, 0.0)
    order = np.sort(x)[::-1]
    total = float(x.sum())
    rows = []
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Invalid concentration fraction")
        count = max(1, int(math.ceil(len(order) * fraction)))
        captured = float(order[:count].sum())
        rows.append(dict(fraction=float(fraction), top_state_count=count,
                         sample_state_count=len(order), gap_sum_aud=total,
                         top_gap_sum_aud=captured,
                         share_of_sample_gap_sum=captured / total if total else 0.0,
                         interpretation="descriptive share in rare-enriched sample; not recoverable profit"))
    return rows


def summarize_strata(state_rows, metrics):
    """Summarize overlapping, predeclared boolean strata without inference."""
    frame = pd.DataFrame(state_rows)
    definitions = {"all_sample_states": np.ones(len(frame), dtype=bool)}
    for name in ("low_soc", "high_soc", "energy_spike", "reserve_price_high", "selected_reserve"):
        definitions[name] = frame[name].to_numpy(bool)
    rows = []
    for stratum, mask in definitions.items():
        part = frame.loc[mask]
        for metric in metrics:
            values = part[metric].to_numpy(float)
            if len(values):
                rows.append(dict(stratum=stratum, metric=metric, state_count=len(values),
                                 mean=float(np.mean(values)), median=float(np.median(values)),
                                 p90=float(np.quantile(values, .9)),
                                 scope="unweighted overlapping diagnostic sample"))
            else:
                rows.append(dict(stratum=stratum, metric=metric, state_count=0,
                                 mean=float("nan"), median=float("nan"), p90=float("nan"),
                                 scope="unweighted overlapping diagnostic sample"))
    return pd.DataFrame(rows)


def action_class_labels(proposals, proposal_columns, executed_columns,
                        tolerance=PHYSICAL_TOLERANCE):
    proposal_labels, _ = first_representative_groups(proposals[proposal_columns], tolerance)
    executed_labels, _ = first_representative_groups(proposals[executed_columns], tolerance)
    return proposal_labels, executed_labels
