"""Unit tests for the V27 selection rules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v27_selection_rules import cvar_lower, rule_score  # noqa: E402


def test_cvar_lower():
    assert cvar_lower([1, 2, 3, 4], 0.5) == 1.5
    assert cvar_lower([5], 0.05) == 5.0
    assert cvar_lower([1, 2, 3], 0.34) == 1.5


def test_selection_rules_on_a_known_panel():
    values = np.array(
        [
            [10.0, 10.0, 10.0],
            [9.0, 9.0, 12.0],
            [20.0, 0.0, 0.0],
        ]
    )
    scalar = np.array([8.0, 8.0, 8.0])
    weights = np.ones(3)
    scores = {
        rule: np.array(
            [
                rule_score(rule, values[index], values, scalar, weights)
                for index in range(len(values))
            ]
        )
        for rule in (
            "mean_min",
            "cvar",
            "minimax_regret",
            "paired",
            "paired_minimax",
        )
    }
    assert int(np.argmax(scores["mean_min"])) == 0
    assert int(np.argmax(scores["cvar"])) == 0
    assert int(np.argmax(scores["minimax_regret"])) == 0
    assert int(np.argmax(scores["paired"])) == 0
    assert int(np.argmax(scores["paired_minimax"])) == 0


def test_paired_minimax_prefers_the_robust_ladder():
    values = np.array(
        [
            [13.0, 38.0, 18.0],
            [12.9, 41.9, 18.6],
        ]
    )
    scalar = np.array([8.7, 20.8, 12.5])
    weights = np.ones(3)
    scores = [
        rule_score("paired_minimax", values[index], values, scalar, weights)
        for index in range(2)
    ]
    assert int(np.argmax(scores)) == 0
