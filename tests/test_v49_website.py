"""Artifact checks for the V49 interactive website.

The browser consumes a precomputed JSON file.  These tests verify that the
export is internally consistent with the simulator accounting and that the
page exposes the interactive controls the JavaScript expects.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "website/v49_data.json"
INDEX = ROOT / "website/index.html"
CSS = ROOT / "website/v49.css"
JS = ROOT / "website/v49.js"


def _data() -> dict:
    return json.loads(DATA.read_text())


def test_website_data_exists_and_has_three_events() -> None:
    data = _data()
    assert data["schema"] == 2
    assert "UTC+10" in data["timezone"]
    assert len(data["events"]) == 3
    assert set(data["events"]) == {
        "2024_02_cluster", "2024_11_long", "2025_04_short",
    }
    for event in data["events"].values():
        assert event["steps"] == 2016
        assert len(event["prices"]) == 2016
        assert len(event["times"]) == 2016
        assert set(event["policies"]) == {"scalar", "constant", "rule"}
        for policy in event["policies"].values():
            assert len(policy["trace"]["energy"]) == 2016
            assert len(policy["trace"]["cumulative"]) == 2016


def test_replay_accounting_matches_summary() -> None:
    data = _data()
    for event in data["events"].values():
        terminal = event["terminal_mark_aud"]
        for policy in event["policies"].values():
            trace = policy["trace"]
            summary = policy["summary"]
            expected = sum(trace["reward"]) + terminal * (
                summary["final_energy_mwh"] - data["battery"]["initial_mwh"]
            )
            assert summary["net_val_aud"] == pytest.approx(expected, abs=2e-3)
            assert trace["cumulative"][-1] == pytest.approx(
                sum(trace["reward"]), abs=2e-3
            )
            assert trace["cumulative_net"][-1] == pytest.approx(
                summary["net_val_aud"], abs=2e-3
            )
            assert all(0.0 <= e <= 20.0 + 1e-9 for e in trace["energy"])
            assert all(0.0 <= d <= 5.0 + 1e-9 for d in trace["discharge"])


def test_counterfactual_offsets_and_signs() -> None:
    data = _data()
    event = data["events"]["2024_02_cluster"]
    assert len(data["counterfactuals"]) == 2
    for key, expected_sign in (("t443", -1), ("t516", 1)):
        cf = data["counterfactuals"][key]
        expected_horizon = event["start_index"] + event["steps"] - cf["t"]
        assert cf["reference"]["horizon"] == expected_horizon > 288
        assert cf["intervention"]["horizon"] == expected_horizon
        assert cf["event_index"] == cf["t"] - event["start_index"]
        assert event["prices"][cf["event_index"]] == pytest.approx(
            cf["price0"], abs=1e-6
        )
        assert cf["advantage_aud"] * expected_sign > 0
        assert cf["shadow_aud_mwh"] > 0
        assert cf["cleared_delta_mw"] > 0
        terminal = cf["terminal_mark_aud"]
        reconciled = (
            cf["intervention"]["cumulative"][-1]
            - cf["reference"]["cumulative"][-1]
            + terminal * (
                cf["intervention"]["energy"][-1]
                - cf["reference"]["energy"][-1]
            )
        )
        assert reconciled == pytest.approx(cf["advantage_aud"], abs=1e-4)


def test_experiment_atlas_covers_all_fourteen_events() -> None:
    data = _data()
    rows = data["experiment"]
    assert len(rows) == 14
    assert sum(row["panel"] == "selection5" for row in rows) == 5
    assert sum(row["panel"] == "complement9" for row in rows) == 9
    for row in rows:
        for policy in ("scalar", "constant", "rule"):
            values = row["policies"][policy]
            assert values["operating_aud"] + values["terminal_adjustment_aud"] == pytest.approx(
                values["net_aud"], abs=1e-3
            )
    gain_scalar = [
        row["policies"]["rule"]["net_aud"] - row["policies"]["scalar"]["net_aud"]
        for row in rows
    ]
    gain_constant = [
        row["policies"]["rule"]["net_aud"] - row["policies"]["constant"]["net_aud"]
        for row in rows
    ]
    assert sum(gain_scalar) / len(rows) == pytest.approx(147.217599, abs=1e-4)
    assert sum(gain_constant) / len(rows) == pytest.approx(14.551896, abs=1e-4)
    assert sum(value > 0 for value in gain_constant) == 5


def test_bid_grid_contains_actual_optimizer_solutions() -> None:
    data = _data()
    assert len(data["bids"]) == 3
    for event in data["bids"].values():
        assert len(event["energies"]) == 3
        for state in event["energies"].values():
            assert set(state["policies"]) == {"scalar", "constant", "rule"}
            for policy in state["policies"].values():
                assert len(policy["qd"]) == 6
                assert len(policy["qc"]) == 4
                assert policy["cleared_discharge_mw"] >= 0.0
                assert policy["shadow_aud_mwh"] >= 0.0


def test_inverse_summary_is_correctly_qualified() -> None:
    data = _data()
    inv = data["inverse"]
    assert len(inv["reduced"]) == 3
    assert len(inv["full"]) == 3
    assert len(inv["joint"]) == 18
    assert inv["summary"]["n_converged"] == 13
    assert inv["summary"]["n_unconverged"] == 5
    assert inv["summary"]["robust_converged"] == 49
    assert inv["summary"]["robust_unconverged"] == 14
    assert inv["summary"]["robust_representable"] == 0
    assert inv["cvar"]["finite_aud"] == pytest.approx(18.1904761905)
    assert inv["cvar"]["continuous_aud"] == pytest.approx(24.7065155)


def test_v21_learning_trajectories_reconcile() -> None:
    data = json.loads((ROOT / "website/v21_learning.json").read_text())
    assert data["reserve_mwh"] == 6.0
    assert set(data["windows"]) == {
        "oct_stress_2026", "jun_stress_2025", "dec_2025",
    }
    for window in data["windows"].values():
        assert len(window["times"]) == 2016
        assert len(window["prices"]) == 2016
        assert len(window["learned"]) == 5
        diffs = []
        for seed, learned in window["learned"].items():
            assert len(learned["energy"]) == 2016
            assert len(learned["cumulative_net"]) == 2016
            diff = learned["incremental_battery_aud"] - window["hand"][
                "incremental_battery_aud"
            ]
            endpoint = learned["cumulative_net"][-1] - window["hand"][
                "cumulative_net"
            ][-1]
            assert endpoint == pytest.approx(diff, abs=1e-3)
            diffs.append(diff)
        assert sum(diffs) / len(diffs) == pytest.approx(
            window["paired"]["mean_aud"], abs=1e-5
        )
        assert sum(value > 0 for value in diffs) == window["paired"][
            "positive_seeds"
        ]


def test_page_exposes_the_interactive_surfaces() -> None:
    html = INDEX.read_text()
    for element_id in (
        "soc", "slope", "boundaryChart", "learning", "bidEvent", "bidEnergy", "bidChart",
        "eventSelect", "daySelect", "timeSlider", "priceChart", "energyChart",
        "diffChart", "atlasCompare", "atlasMeasure", "atlasChart",
        "forkCard", "cfSlider", "cfEnergyChart", "cfDiffChart",
        "invEvent", "invCap", "invChart", "inverseCards",
        "learnWindow", "learnSeed", "learnEnergyChart", "learnDiffChart",
    ):
        assert f'id="{element_id}"' in html
    assert "v49.css" in html
    assert "v49.js" in html
    assert "v49_data.json" in JS.read_text()
    assert "v21_learning.json" in JS.read_text()
    assert "v49_events14.csv" in html
    assert "v49_verification.json" in html
    assert "v49_provenance.json" in html
    assert "downloads/comparison.csv" not in html
    assert "downloads/verification.json" not in html
    assert "Research code · private" in html
    assert "artifact-details" in html
    assert "Bands above that price may clear" not in html
    assert "full.objective_regret * 1e8" in JS.read_text()


def test_v49_downloads_are_current_and_hash_linked() -> None:
    import csv
    import hashlib

    downloads = ROOT / "website/downloads"
    with (downloads / "v49_events14.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 14
    assert {row["panel"] for row in rows} == {"selection5", "complement9"}
    assert sum(float(row["rule_minus_scalar_aud"]) for row in rows) / 14 == pytest.approx(
        147.217599, abs=1e-5
    )
    assert sum(float(row["rule_minus_constant_aud"]) for row in rows) / 14 == pytest.approx(
        14.551896, abs=1e-5
    )
    verification = json.loads((downloads / "v49_verification.json").read_text())
    assert verification["comparisons"]["vs_scalar_r16"]["wins"] == 14
    assert verification["comparisons"]["vs_constant_r1580"]["wins"] == 5
    assert verification["counterfactuals"]["t443"]["advantage_aud"] == pytest.approx(-584.502035)
    assert verification["counterfactuals"]["t516"]["advantage_aud"] == pytest.approx(833.907463)
    provenance = json.loads((downloads / "v49_provenance.json").read_text())
    for relative, digest in provenance["sources"].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == digest


def test_time_is_nem_fixed_offset_without_browser_conversion() -> None:
    data = _data()
    assert "UTC+10" in data["timezone"]
    js = JS.read_text()
    assert "toLocaleTimeString" not in js
    assert "function nemTime" in js
    assert "NEM time UTC+10" in js


def test_website_build_cleans_obsolete_files() -> None:
    dist = ROOT / "website/dist"
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "obsolete-check.txt").write_text("stale")
    (dist / "downloads").mkdir(parents=True, exist_ok=True)
    (dist / "downloads/obsolete-check.pdf").write_text("stale")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"src:scripts:{ROOT}"
    subprocess.run(
        [sys.executable, "scripts/build_presentation.py"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        timeout=180,
    )
    assert not (dist / "obsolete-check.txt").exists()
    assert not (dist / "downloads/obsolete-check.pdf").exists()
    assert not (dist / "archive.html").exists()
    assert not (dist / "downloads/final_report.pdf").exists()
    assert (dist / "index.html").exists()
    assert (dist / "v21_learning.json").exists()


def test_style_avoids_generic_default_fonts() -> None:
    css = CSS.read_text()
    assert "Inter" not in css
    assert "Roboto" not in css
    assert "Open Sans" not in css
    assert "background: var(--paper)" in css
