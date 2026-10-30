import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from control_timing_core import contract_audit, contracts, marked_with_curtailment  # noqa: E402


def fixture():
    frame = pd.DataFrame(dict(
        RRP=[10.0, 10.0, 10.0, 10.0],
        solar_mw=[20.0, 20.0, 0.0, 0.0],
    ))
    trajectory = pd.DataFrame(dict(
        charge_mw=[0.0, 0.0, 10.0, 0.0],
        discharge_mw=[10.0, 0.0, 0.0, 0.0],
        enabled_reserve_mw=[0.0, 0.0, 0.0, 0.0],
        curtailed_mw=[20.0, 15.0, 0.0, 0.0],
        energy_before_mwh=[10.0, 10.0, 10.0, 10.0],
        energy_mwh=[10.0, 10.0, 10.0, 10.0],
        activation_energy_mwh=[0.0, 0.0, 0.0, 0.0],
        base_energy_cash_aud=[8.333333333333334, 4.166666666666667,
                              -8.333333333333334, 0.0],
        activation_energy_cash_aud=[0.0, 0.0, 0.0, 0.0],
        capacity_cash_aud=[0.0, 0.0, 0.0, 0.0],
        degradation_aud=[0.8333333333333334, 0.0, 0.8333333333333334, 0.0],
        reward_aud=[7.5, 4.166666666666667, -9.166666666666666, 0.0],
    ))
    return frame, trajectory


def test_contracts_split_headroom_and_feedback():
    frame, trajectory = fixture()
    result = contracts(frame, trajectory, "joint", forecast_price=np.array([-1.0, 10.0, 10.0, 10.0]))
    np.testing.assert_allclose(result["A"], [20.0, 15.0, 0.0, 0.0])
    np.testing.assert_allclose(result["B"], [15.0, 5.0, 0.0, 0.0])
    np.testing.assert_allclose(result["C"], [20.0, 5.0, 0.0, 0.0])
    np.testing.assert_allclose(result["D"], [15.0, 5.0, 0.0, 0.0])


def test_contract_audit_delta_identity_and_headline_values():
    frame, trajectory = fixture()
    rows = {row["contract"]: row for row in contract_audit(
        frame, trajectory, "joint", mark=100.0,
        forecast_price=np.array([-1.0, 10.0, 10.0, 10.0]))}
    assert rows["A"]["marked_aud"] == pytest.approx(2.5)
    assert rows["B"]["delta_vs_A_aud"] == pytest.approx(15.0 * 10.0 / 12.0)
    assert rows["C"]["delta_vs_A_aud"] == pytest.approx(10.0 * 10.0 / 12.0)
    assert rows["D"]["delta_vs_A_aud"] == pytest.approx(15.0 * 10.0 / 12.0)
    assert rows["B"]["removed_curtail_mwh"] == pytest.approx(15.0 / 12.0)


def test_contract_curtailment_never_exceeds_solar():
    frame, trajectory = fixture()
    result = contracts(frame, trajectory, "joint", forecast_price=np.array([-1.0, 10.0, 10.0, 10.0]))
    for value in result.values():
        assert (value <= frame.solar_mw.to_numpy() + 1e-9).all()
        assert (value >= -1e-9).all()


def test_marked_with_curtailment_rejects_bad_shape():
    frame, trajectory = fixture()
    with pytest.raises(ValueError):
        marked_with_curtailment(frame, trajectory, "joint", np.zeros(3), 100.0)
