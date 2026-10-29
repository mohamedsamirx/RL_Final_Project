"""Gap-weighted pairwise expert classification with soft Borda aggregation."""

from itertools import combinations
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

PAIRS = tuple(combinations(range(4), 2))
VARIANTS = ("q24_gap", "q24_ipw", "m1_gap", "q24_gap_no_june26")


def pair_dataset(X, targets, origin_weight, gap_weighted=True, tolerance=1e-6):
    """Six fixed pair IDs; omit value ties and normalize retained weights."""
    X, targets, origin_weight = map(np.asarray, (X, targets, origin_weight))
    if X.ndim != 2 or targets.shape != (len(X), 4) or origin_weight.shape != (len(X),):
        raise ValueError("Invalid state, target or weight shape")
    if not all(np.isfinite(a).all() for a in (X, targets, origin_weight)) or np.any(
        origin_weight <= 0
    ):
        raise ValueError("Finite inputs and positive origin weights required")
    if tolerance < 0:
        raise ValueError("Negative tie tolerance")
    rows, labels, weights, states, ids = [], [], [], [], []
    for pair_id, (i, j) in enumerate(PAIRS):
        gap = targets[:, i] - targets[:, j]
        keep = np.flatnonzero(np.abs(gap) > tolerance)
        onehot = np.zeros((len(keep), 6))
        onehot[:, pair_id] = 1
        rows.append(np.column_stack((X[keep], onehot)))
        labels.append((gap[keep] > 0).astype(np.int8))
        weights.append(
            origin_weight[keep] * (np.abs(gap[keep]) if gap_weighted else 1.0)
        )
        states.append(keep)
        ids.append(np.full(len(keep), pair_id, dtype=np.int8))
    if not sum(map(len, labels)):
        raise ValueError("No non-tied pair examples")
    weight = np.concatenate(weights)
    weight /= weight.mean()
    return dict(
        X=np.concatenate(rows),
        y=np.concatenate(labels),
        weight=weight,
        state_index=np.concatenate(states),
        pair_id=np.concatenate(ids),
    )


def borda_scores(probabilities):
    """A pair's p is P(first expert wins); cycles remain valid soft scores."""
    p = np.asarray(probabilities, float)
    if (
        p.ndim != 2
        or p.shape[1] != 6
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Expected six finite pair probabilities in [0,1]")
    scores = np.zeros((len(p), 4))
    for k, (i, j) in enumerate(PAIRS):
        scores[:, i] += p[:, k]
        scores[:, j] += 1 - p[:, k]
    return scores


class PairwiseRanker:
    """Wrapper compatible with the existing causal rollout model.predict API."""

    def __init__(self, forest):
        self.forest = forest

    def predict(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.forest.n_features_in_ - 6:
            raise ValueError("Unexpected causal feature shape")
        expanded = np.column_stack(
            (np.repeat(X, 6, axis=0), np.tile(np.eye(6), (len(X), 1)))
        )
        proba = self.forest.predict_proba(expanded)
        classes = self.forest.classes_
        p = (
            proba[:, int(np.flatnonzero(classes == 1)[0])]
            if 1 in classes
            else np.zeros(len(expanded))
        )
        return borda_scores(p.reshape(len(X), 6))


def fit_ranker(pairs, forest_config, seed):
    forest = ExtraTreesClassifier(**forest_config, random_state=seed)
    forest.fit(pairs["X"], pairs["y"], sample_weight=pairs["weight"])
    return PairwiseRanker(forest)
