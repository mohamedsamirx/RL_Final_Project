import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from economic_consistency_core import (  # noqa: E402
    audit_trajectory,
    curtailment_split,
    passive_cash,
    validate_control,
    wear_sensitivity,
)


def test_passive_cash_caps_solar_at_connection():
    prices = np.array([10.0, 10.0, 10.0, 10.0])
    solar = np.array([20.0, 20.0, 0.0, 0.0])
    assert passive_cash(prices, solar, 15.0) == pytest.approx(25.0)


def test_curtailment_split_separates_headroom_and_extra():
    p = np.array([10.0, 10.0])
    solar = np.array([20.0, 20.0])
    actual = np.array([20.0, 15.0])
    split = curtailment_split(p, solar, actual, [0.0, 0.0], [0.0, 0.0],
                              [0.0, 0.0], connection=15.0,
                              planned_fraction=[1.0, 0.75])
    assert split.passive_mwh == pytest.approx(10.0 / 12.0)
    assert split.headroom_mwh == pytest.approx(10.0 / 12.0)
    assert split.extra_mwh == pytest.approx(25.0 / 12.0)
    assert split.total_mwh == pytest.approx(35.0 / 12.0)
    assert split.extra_effect_aud == pytest.approx(-250.0 / 12.0)


def test_joint_waterfall_reconciles_to_passive():
    frame = pd.DataFrame(dict(
        RRP=[10.0, 10.0, 10.0, 10.0],
        solar_mw=[20.0, 20.0, 0.0, 0.0],
    ))
    trajectory = pd.DataFrame(dict(
        charge_mw=[0.0, 0.0, 10.0, 0.0],
        discharge_mw=[10.0, 0.0, 0.0, 0.0],
        enabled_reserve_mw=[0.0, 0.0, 0.0, 0.0],
        curtail_fraction=[0.0, 0.0, 0.0, 0.0],
        curtailed_mw=[15.0, 5.0, 0.0, 0.0],
        base_export_mw=[15.0, 15.0, -10.0, 0.0],
        energy_before_mwh=[10.0, 10.0, 10.0, 10.0],
        energy_mwh=[10.0, 10.0, 10.0, 10.0],
        activation_energy_mwh=[0.0, 0.0, 0.0, 0.0],
        base_energy_cash_aud=[12.5, 12.5, -8.333333333333334, 0.0],
        activation_energy_cash_aud=[0.0, 0.0, 0.0, 0.0],
        capacity_cash_aud=[0.0, 0.0, 0.0, 0.0],
        degradation_aud=[0.8333333333333334, 0.0, 0.8333333333333334, 0.0],
        reward_aud=[11.666666666666666, 12.5, -9.166666666666666, 0.0],
    ))
    record = audit_trajectory(frame, trajectory, mark=100.0, schema="joint")
    assert record["passive_aud"] == pytest.approx(25.0)
    assert record["battery_trade_aud"] == pytest.approx(0.0)
    assert record["curtail_effect_aud"] == pytest.approx(-100.0 / 12.0)
    assert record["wear_aud"] == pytest.approx(-5.0 / 3.0)
    assert record["delta_aud"] == pytest.approx(record["marked_aud"] - 25.0)
    assert abs(record["reconciliation_aud"]) < 1e-10


def test_wear_sensitivity_returns_original_value_at_rate_one():
    record = dict(schema="joint", marked_aud=100.0, wear_aud=-10.0,
                  throughput_mwh=10.0, passive_aud=50.0)
    rows = {row["wear_rate_aud_mwh"]: row for row in wear_sensitivity(record, (1.0, 5.0))}
    assert rows[1.0]["marked_aud"] == pytest.approx(100.0)
    assert rows[1.0]["delta_vs_passive_aud"] == pytest.approx(50.0)
    assert rows[5.0]["marked_aud"] == pytest.approx(60.0)
    assert rows[5.0]["delta_vs_passive_aud"] == pytest.approx(10.0)


def test_strict_validator_rejects_out_of_range_curtailment():
    # The production executor clips; the audit validator must not.
    assert validate_control([0.0, 10.0, 0.0, 9.12, 0.0, 0.0], 10.0, 20.0)
    with pytest.raises(ValueError):
        validate_control([0.0, 10.0, 1.2, 9.12, 0.0, 0.0], 10.0, 20.0)
    with pytest.raises(ValueError):
        validate_control([-1.0, 0.0, 0.0, 10.0, 1.0, 0.0], 10.0, 20.0)
