"""V26 protocol constants and helpers.

Strict chronology:
- critic train: September 2024 through January 2025 (44,064 intervals, 13 severe
  episodes), strictly before 2025-02-01;
- baseline validation: June/July 2025;
- severe shield validation: February 1-9, April 5-12, October 5-12 2025;
- test: 14 post-cutoff windows; the Nov 20-27 stress slice replaces Nov 1-8.

February and April are both severe (intervals above 15,000 AUD/MWh), so the
shield is no longer selected on a single severe event.  The expanded panel
fixes the V25.3 chronology (April was after February in the critic train) and
the 7-day slicing that missed later-month episodes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v25_common import TEST_EVENTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v26"
CHECKPOINT_DIR = OUT / "checkpoints"
CUTOFF = "2025-11-01T00:00:00+10:00"
TRAIN = ("jan_2025",)
BASELINE = ("jun_2025", "jul_2025")
SHIELD = ("feb_2025_long", "apr_2025", "oct_2025")
TEST = tuple(
    "nov_2025_stress" if name == "nov_2025" else name for name in TEST_EVENTS
)
SEEDS = [42, 43, 44, 45, 46]
ENSEMBLE_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
N_TOP = 3
N_LEARNED = 8


def assert_chronology() -> None:
    from v25_common import EVENTS

    groups = {
        "train": TRAIN,
        "baseline": BASELINE,
        "shield": SHIELD,
        "test": TEST,
    }
    names = [name for group in groups.values() for name in group]
    if len(names) != len(set(names)):
        raise AssertionError("V26 split groups overlap")
    cutoff = pd.Timestamp(CUTOFF)
    for name in TRAIN + BASELINE + SHIELD:
        start = pd.Timestamp(EVENTS[name]["start"], tz="Etc/GMT-10")
        if start >= cutoff:
            raise AssertionError(f"pre-cutoff event {name} starts at {start}")
    for name in TEST:
        start = pd.Timestamp(EVENTS[name]["start"], tz="Etc/GMT-10")
        if start < cutoff:
            raise AssertionError(f"test event {name} starts before the cutoff")
    train_end = pd.Timestamp("2025-01-28", tz="Etc/GMT-10")
    first_validation = pd.Timestamp(EVENTS["feb_2025_long"]["start"], tz="Etc/GMT-10")
    if train_end >= first_validation:
        raise AssertionError("critic training does not precede the first validation event")


def sha256_json(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def critic_path(seed: int, tag: str = "expanded") -> str:
    return str(CHECKPOINT_DIR / f"{tag}_seed_{seed}.pt")


def score(values) -> float:
    array = np.asarray(values, dtype=float)
    return float(array.mean() + 0.25 * array.min())


def cvar(values, alpha: float = 0.05) -> float:
    array = np.sort(np.asarray(values, dtype=float))
    if len(array) == 0:
        return float("nan")
    count = max(1, int(np.ceil(alpha * len(array))))
    return float(array[:count].mean())


def selection_metrics(values) -> dict:
    array = np.asarray(values, dtype=float)
    return dict(
        mean=float(array.mean()),
        minimum=float(array.min()),
        cvar05=cvar(array, 0.05),
        score=score(array),
    )
