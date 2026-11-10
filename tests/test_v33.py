"""V33: state-dependent shield gap and fixed-ladder scope."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v33"


def test_three_band_certificate():
    payload = json.loads((OUT / "v33_three_band_certificate.json").read_text())
    assert payload["shielded_common_feasible"] is True
    assert payload["unshielded_common_feasible"] is False
    assert payload["analytic"]["low_bound_aud"] == 750.0
    assert payload["analytic"]["high_bound_aud"] == 1750.0


def test_state_dependent_gap_is_universal_in_scan():
    payload = json.loads((OUT / "v33_gap_scan.json").read_text())
    assert payload["state_dependent_gaps"] == 5000
    assert payload["fixed_gaps"] == 0


def test_fixed_reserve_ladder_has_no_gap():
    payload = json.loads((OUT / "v33_fixed_ladder_scan.json").read_text())
    assert payload["tested"] == 2458
    assert payload["gaps"] == 0


def test_minimal_shielding_cap():
    frame = pd.read_csv(OUT / "v33_minimal_shielding.csv")
    assert frame[frame.cap < 5.0].gap.all()
    assert not frame[frame.cap == 5.0].gap.iloc[0]
    assert frame[frame.cap == 4.999].gap.iloc[0]


def test_quantitative_regret_bound_is_attained():
    payload = json.loads((OUT / "v33_quantitative_gap.json").read_text())
    assert abs(payload["best_max_objective_regret"] - 500.0 / 3.0) < 1e-6
    assert abs(payload["lower_bound_max"] - 500.0 / 3.0) < 1e-9


def test_monotone_adaptive_shield_still_has_gap():
    payload = json.loads((OUT / "v33_monotone_scan.json").read_text())
    summary = {row["mode"]: row for row in payload["summary"]}
    assert summary["monotone"]["gaps"] == 3000
    assert summary["nonmonotone"]["gaps"] == 3000


def test_v32_two_band_result_still_holds():
    payload = json.loads((ROOT / "reports/v32/v32_realizable_search.json").read_text())
    assert payload["genuine_gaps"] == 0
    assert payload["shielded_feasible"] == 22734
