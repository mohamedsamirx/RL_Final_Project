"""Independent verification of the V7 curtailment-timing counterfactuals."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/control_timing"
DT = 1.0 / 12.0


def period_mark(period, market):
    if period.startswith("expanded_2026_"):
        window = period.removeprefix("expanded_2026_")
        metrics = pd.read_csv(ROOT / "reports/expanded/metrics.csv")
        values = metrics.loc[metrics.window == window, "report_value_aud_mwh"].unique()
        if len(values) != 1:
            raise ValueError(period)
        return float(values[0])
    if period == "calendar_01_2026_10":
        meta = json.loads((ROOT / "reports/mechanism_replication/calendar_01/fit_metadata.json").read_text())
        return float(meta["terminal_aud_mwh"])
    return float(market.RRP.iloc[:4032].median())


def close(a, b, message, atol=1e-6):
    if not np.allclose(np.asarray(a, float), np.asarray(b, float), atol=atol, rtol=0.0):
        raise AssertionError(message)


def main():
    spec = json.loads((OUT / "spec.json").read_text())
    lock = json.loads((OUT / "execution_lock.json").read_text())
    assert hashlib.sha256((OUT / "spec.json").read_bytes()).hexdigest() == lock["spec_sha256"]
    for path, expected in spec["sources"].items():
        assert (ROOT / path).is_file(), path
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    panel = pd.read_csv(OUT / "panel.csv", float_precision="round_trip")
    summary = pd.read_csv(OUT / "summary.csv", float_precision="round_trip")
    with np.load(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz") as z:
        block1_forecast = z["points"][:, 0, 0]
    max_error = 0.0
    for row in panel.itertuples(index=False):
        # Use the known period paths; panel identities were checked above.
        period_map = {
            "calendar_01_2026_10": ("reports/mechanism_replication/calendar_01/market.csv",
                                    "reports/mechanism_replication/calendar_01"),
            "july_2025_development": ("data/expanded/reserve_validation_2025_07/market.csv",
                                      "reports/expert_selector/validation"),
            "july_2025_fixed": ("data/expanded/reserve_validation_2025_07/market.csv",
                                "reports/reserve_validation/reserve_validation_2025_07"),
            "reserve_validation_2025_01": ("data/expanded/reserve_validation_2025_01/market.csv",
                                           "reports/reserve_validation/reserve_validation_2025_01"),
            "reserve_validation_2025_04": ("data/expanded/reserve_validation_2025_04/market.csv",
                                           "reports/reserve_validation/reserve_validation_2025_04"),
            "expanded_2026_january": ("data/expanded/january/market.csv", "reports/expanded/january"),
            "expanded_2026_april": ("data/expanded/april/market.csv", "reports/expanded/april"),
            "expanded_2026_july": ("data/expanded/july/market.csv", "reports/expanded/july"),
        }
        market_path, folder = period_map[row.period]
        market = pd.read_csv(ROOT / market_path)
        frame = market.iloc[6048:].reset_index(drop=True)
        if row.period in {"july_2025_development"}:
            if row.method == "joint":
                trajectory_path = ROOT / f"reports/reserve_validation/reserve_validation_2025_07/joint_nominal_iid_{row.path}_trajectory.csv"
            elif row.method == "fqi":
                trajectory_path = ROOT / f"reports/expert_selector/validation/fqi_{row.seed}_iid_{row.path}_trajectory.csv"
            elif row.method == "adv_fqi":
                trajectory_path = ROOT / f"reports/advantage_selector/validation/adv_fqi_{row.seed}_iid_{row.path}_trajectory.csv"
            elif row.method == "q24_gap":
                trajectory_path = ROOT / f"reports/rollout_ranker/validation/q24_gap_{row.seed}_iid_{row.path}_trajectory.csv"
            else:
                raise AssertionError(row.method)
        else:
            if row.period == "calendar_01_2026_10":
                if row.method == "joint":
                    trajectory_path = ROOT / f"reports/mechanism_replication/calendar_01/joint_{row.path}_trajectory.csv"
                else:
                    trajectory_path = ROOT / f"reports/mechanism_replication/calendar_01/{row.method}_{row.seed}_{row.path}_trajectory.csv"
            elif row.period == "july_2025_fixed":
                if row.method == "energy_only":
                    trajectory_path = ROOT / "reports/reserve_validation/reserve_validation_2025_07/energy_only_none_trajectory.csv"
                elif row.method == "joint":
                    trajectory_path = ROOT / f"reports/reserve_validation/reserve_validation_2025_07/joint_nominal_iid_{row.path}_trajectory.csv"
                else:
                    trajectory_path = ROOT / f"reports/reserve_validation/reserve_validation_2025_07/{row.method}_iid_{row.path}_trajectory.csv"
            elif row.period.startswith("reserve_validation_"):
                if row.method == "energy_only":
                    trajectory_path = ROOT / f"{folder}/energy_only_none_trajectory.csv"
                elif row.method == "joint":
                    trajectory_path = ROOT / f"{folder}/joint_nominal_iid_{row.path}_trajectory.csv"
                else:
                    trajectory_path = ROOT / f"{folder}/{row.method}_iid_{row.path}_trajectory.csv"
            else:
                trajectory_path = ROOT / f"{folder}/{row.method}_trajectory.csv"
        trajectory = pd.read_csv(trajectory_path)
        p = frame.RRP.to_numpy(float)
        z = frame.solar_mw.to_numpy(float)
        c = trajectory.charge_mw.to_numpy(float)
        d = trajectory.discharge_mw.to_numpy(float)
        a_saved = trajectory.curtailed_mw.to_numpy(float)
        if row.schema == "joint":
            r = trajectory.enabled_reserve_mw.to_numpy(float)
            activation = trajectory.activation_energy_cash_aud.to_numpy(float)
            capacity = trajectory.capacity_cash_aud.to_numpy(float)
            wear = trajectory.degradation_aud.to_numpy(float)
            terminal = period_mark(row.period, market) * (
                trajectory.energy_mwh.iloc[-1] - trajectory.energy_before_mwh.iloc[0])
        else:
            r = trajectory.reserve_mw.to_numpy(float)
            activation = np.zeros_like(r)
            capacity = trajectory.reserve_revenue_aud.to_numpy(float)
            wear = trajectory.degradation_aud.to_numpy(float)
            terminal = period_mark(row.period, market) * (
                trajectory.energy_mwh.iloc[-1] - trajectory.energy_before_mwh.iloc[0])
        head = np.maximum(z + d - c + r - 15.0, 0.0)
        alternatives = {"A": a_saved, "B": head,
                        "D": np.maximum(head, np.where(p < 0, z, 0.0))}
        if row.period == "calendar_01_2026_10":
            alternatives["C"] = np.maximum(head, np.where(block1_forecast < 0, z, 0.0))
        if row.contract not in alternatives:
            raise AssertionError(f"Unexpected contract {row.contract}")
        a = alternatives[row.contract]
        marked = float((p * (z - a + d - c) * DT + activation + capacity - wear).sum() + terminal)
        base = float((p * (z - a_saved + d - c) * DT + activation + capacity - wear).sum() + terminal)
        close(row.marked_aud, marked, f"marked {row.period}/{row.method}/{row.contract}")
        close(row.delta_vs_A_aud, marked - base, f"delta {row.period}/{row.method}/{row.contract}")
        close(row.removed_curtail_mwh, (a_saved - a).sum() * DT,
              f"removed {row.period}/{row.method}/{row.contract}")
        max_error = max(max_error, abs(marked - row.marked_aud), abs(marked - base - row.delta_vs_A_aud))
    # A-marked values must match the verified V6 panel.
    v6 = pd.read_csv(ROOT / "reports/economic_consistency/panel.csv")
    v6 = v6[["period", "method", "seed", "path", "marked_aud"]].rename(columns={"marked_aud": "v6_marked"})
    a_rows = panel[panel.contract == "A"].merge(v6, on=["period", "method", "seed", "path"])
    assert len(a_rows) == 111
    for row in a_rows.itertuples(index=False):
        close(row.marked_aud, row.v6_marked, "V7 A vs V6 marked")

    # Summary means.
    for row in summary.itertuples(index=False):
        part = panel[(panel.period == row.period) & (panel.method == row.method)
                     & (panel.contract == row.contract)]
        close(row.marked_mean_aud, part.marked_aud.mean(), "summary marked")
        close(row.delta_vs_A_mean_aud, part.delta_vs_A_aud.mean(), "summary delta")
    # Public headline.
    joint_b = panel[(panel.period == "calendar_01_2026_10") & (panel.method == "joint")
                    & (panel.contract == "B")]
    assert len(joint_b) == 3
    assert np.isclose(joint_b.delta_vs_A_aud.mean(), 4948.695700545074)
    probe = json.loads((ROOT / "reports/solar_availability/solar_availability_probe.json").read_text())
    assert probe["intervals"] == 2016
    assert probe["region"] == "NSW1"
    assert "not NYNGAN1" in probe["interpretation"][1]
    result = dict(
        status="passed",
        panel_rows=len(panel),
        periods=sorted(panel.period.unique().tolist()),
        contracts=sorted(panel.contract.unique().tolist()),
        max_arithmetic_error_aud=max_error,
        source_hashes_checked=len(spec["sources"]),
        headline=dict(block1_joint_B_gain_aud=float(joint_b.delta_vs_A_aud.mean()),
                     block1_joint_B_removed_mwh=float(joint_b.removed_curtail_mwh.mean())),
        solar_probe=dict(intervals=probe["intervals"], correlation_plant_uigf=probe["correlation_plant_uigf"],
                         interpretation=probe["interpretation"]),
        checks=["frozen_sources", "A_saved_ledger", "B_headroom", "C_forecast_sign",
                "D_actual_sign", "delta_identity", "removed_curtailment", "summary_means",
                "solar_probe_metadata"],
        limitations=["fixed actions/SOC; no reoptimization", "C/D are not deployable",
                     "actual-price counterfactual", "one block for C", "no August 2025"],
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
