"""Pure ranking and suffix-cache helpers for the fixed joint-MPC tail diagnostic."""
from __future__ import annotations

import math
import numpy as np

EXPERTS = ("energy_only", "joint_nominal", "q_persistence", "fixed_mark")
RANK_TOLERANCE_AUD = 1e-6
MATERIAL_SHORTFALL_AUD = 1.0


def expected_branch_score(no_call, full_call, probability):
    no, full = np.asarray(no_call, float), np.asarray(full_call, float)
    if no.shape != full.shape or not 0 <= probability <= 1:
        raise ValueError("Invalid branch scores or probability")
    if not np.isfinite(no).all() or not np.isfinite(full).all():
        raise ValueError("Branch scores must be finite")
    return (1.0-probability)*no + probability*full


def marked_total(cash, initial_soc, endpoint_soc, terminal_mark):
    vals = np.asarray([cash, initial_soc, endpoint_soc, terminal_mark], float)
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite marked-total input")
    return float(cash + terminal_mark*(endpoint_soc-initial_soc))


def winner_set(scores, tolerance=RANK_TOLERANCE_AUD):
    x = np.asarray(scores, float)
    if x.shape != (len(EXPERTS),) or not np.isfinite(x).all() or tolerance < 0:
        raise ValueError("Invalid expert scores")
    best = float(x.max())
    return tuple(i for i, value in enumerate(x) if best-float(value) <= tolerance)


def winner_set_shortfall(reference_scores, continuation_scores,
                         tolerance=RANK_TOLERANCE_AUD):
    reference = np.asarray(reference_scores, float)
    continuation = np.asarray(continuation_scores, float)
    if reference.shape != (len(EXPERTS),) or continuation.shape != (len(EXPERTS),):
        raise ValueError("Expected four scores per ranking")
    ref_set = winner_set(reference, tolerance)
    cont_set = winner_set(continuation, tolerance)
    ref_best_tail = max(float(continuation[i]) for i in ref_set)
    shortfall = float(continuation.max()-ref_best_tail)
    return dict(reference_winner_indices=ref_set, continuation_winner_indices=cont_set,
                winner_sets_disjoint=not bool(set(ref_set).intersection(cont_set)),
                continuation_best_minus_reference_winner_set_aud=shortfall,
                materially_costly=bool(shortfall > MATERIAL_SHORTFALL_AUD),
                reference_best_expert=EXPERTS[ref_set[0]],
                continuation_best_expert=EXPERTS[cont_set[0]],
                reference_winner_best_tail_expert=EXPERTS[max(ref_set,key=lambda i:float(continuation[i]))])


def suffix_cache_key(decision_index, energy, activation_seed, end_index,
                     policy="joint_nominal", variant="original"):
    if policy != "joint_nominal" or variant != "original":
        raise ValueError("This diagnostic freezes one joint nominal continuation")
    return (int(decision_index), float(energy).hex(), int(activation_seed), int(end_index), policy, variant)


def concentration_top5(gaps):
    x = np.maximum(np.asarray(gaps, float), 0.)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite one-dimensional gaps")
    count = max(1, int(math.ceil(.05*len(x))))
    total = float(x.sum())
    top = float(np.sort(x)[::-1][:count].sum())
    return dict(top_fraction=.05, top_count=count, sample_count=len(x),
                total_local_gap_aud=total, top_local_gap_aud=top,
                top_share=top/total if total else 0.,
                interpretation="descriptive reused-sample concentration; not weekly recoverable value")
