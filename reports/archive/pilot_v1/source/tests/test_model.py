import numpy as np
import pandas as pd
import pytest
from solar_bidding.model import Battery, DT, optimize, transition
from solar_bidding.data import clean_prices
from solar_bidding.forecast import DirectRidge


def test_units_and_efficiency():
    b = Battery()
    r = transition(b, 10, (0, 5, 0), 300)
    assert r["energy_revenue_aud"] == pytest.approx(125)
    assert r["energy_mwh"] == pytest.approx(10 - 5 * DT / 0.95)
    r = transition(b, 10, (5, 0, 0), 0)
    assert r["energy_mwh"] == pytest.approx(10 + 5 * DT * 0.95)


def test_empty_full_and_invalid():
    b = Battery()
    assert transition(b, 0, (0, 10, 10), 100)["discharge_mw"] == 0
    assert transition(b, 20, (10, 0, 0), 100)["charge_mw"] == 0
    with pytest.raises(ValueError):
        transition(b, 10, (1, 1, 0), 100)
    with pytest.raises(ValueError):
        transition(b, 10, (0, 0, 0), float("nan"))


def test_reserve_and_connection():
    b = Battery(connection_mw=5)
    r = transition(b, 10, (0, 0, 10), 100, 10, 20)
    assert r["export_mw"] + r["reserve_mw"] <= 5 + 1e-8
    assert (
        r["reserve_mw"] * b.reserve_duration_h / b.eta_discharge
        <= r["energy_mwh"] + 1e-8
    )
    assert r["curtailed_mw"] <= 20


def test_constant_positive_prices_no_free_cycle():
    b = Battery()
    plan = optimize(b, 10, np.ones(12) * 100, np.zeros(12), np.zeros(12), 100, False)
    e = 10
    cash = 0
    for row in plan:
        r = transition(b, e, (row[0], row[1], row[4]), 100)
        e = r["energy_mwh"]
        cash += r["reward_aud"]
    assert cash + 100 * (e - 10) <= 1e-5


def test_negative_prices_exclusive_and_feasible():
    b = Battery()
    p = np.array([-100, -50, 200, 300.0])
    plan = optimize(b, 10, p, np.ones(4) * 30, np.ones(4) * 10, 50)
    e = 10
    for row, price in zip(plan, p):
        assert min(row[0], row[1]) < 1e-5
        r = transition(b, e, (row[0], row[1], row[4]), price, 30, 10)
        assert r["projection_mw"] < 1e-5
        assert 0 <= r["energy_mwh"] <= 20
        e = r["energy_mwh"]


def test_data_gaps_duplicates_intervention():
    frame = pd.DataFrame(
        {
            "SETTLEMENTDATE": ["2026/10/01 00:05", "2026/10/01 00:10"],
            "INTERVENTION": [0, 0],
            "RRP": [10, 20],
            "RAISE6SECRRP": [1, 2],
        }
    )
    assert len(clean_prices(frame)) == 2
    with pytest.raises(ValueError):
        clean_prices(pd.concat([frame, frame]))
    frame.loc[1, "SETTLEMENTDATE"] = "2026/10/01 00:15"
    with pytest.raises(ValueError):
        clean_prices(frame)


def test_future_mutation_cannot_change_forecast_features():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01", periods=350, freq="5min", tz="Etc/GMT-10"
            ),
            "RRP": np.arange(350.0),
            "RAISE6SECRRP": np.ones(350),
            "solar_mw": np.ones(350),
        }
    )
    model = DirectRidge(4).fit(frame, 320)
    before = model.predict(frame, 330, 4)
    frame.loc[330:, ["RRP", "RAISE6SECRRP", "solar_mw"]] = 99999
    np.testing.assert_allclose(before, model.predict(frame, 330, 4))
    with pytest.raises(ValueError):
        model.predict(frame, 319, 4)


def test_hand_computed_two_interval_arbitrage():
    b = Battery(
        power_mw=1,
        capacity_mwh=1,
        initial_mwh=0,
        eta_charge=1,
        eta_discharge=1,
        degradation_aud_mwh=0,
    )
    plan = optimize(b, 0, [0, 120], [0, 0], [0, 0], 0, False)
    assert plan[0, 0] == pytest.approx(1)
    assert plan[1, 1] == pytest.approx(1)
    assert -np.dot([0, 120], -plan[:, 3]) * DT == pytest.approx(10)


def test_random_plans_match_independent_simulator():
    rng = np.random.default_rng(42)
    b = Battery()
    for _ in range(8):
        prices = rng.uniform(-100, 500, 8)
        reserves = rng.uniform(0, 20, 8)
        solar = rng.uniform(0, 20, 8)
        energy = float(rng.uniform(0, 20))
        plan = optimize(b, energy, prices, reserves, solar, 60)
        for t, row in enumerate(plan):
            result = transition(
                b,
                energy,
                np.maximum([row[0], row[1], row[4], row[2]], 0),
                prices[t],
                reserves[t],
                solar[t],
            )
            assert result["projection_mw"] < 1e-5
            assert result["energy_mwh"] == pytest.approx(row[5], abs=1e-6)
            assert result["export_mw"] == pytest.approx(row[3], abs=1e-6)
            energy = result["energy_mwh"]


def test_initial_inventory_has_no_free_value():
    b = Battery()
    plan = optimize(b, 10, [100] * 4, [0] * 4, [0] * 4, 100, False)
    assert plan[-1, 5] == pytest.approx(10)


def test_nonfinite_data_rejected():
    frame = pd.DataFrame(
        {
            "SETTLEMENTDATE": ["2026/10/01 00:05"],
            "INTERVENTION": [0],
            "RRP": [np.nan],
            "RAISE6SECRRP": [1],
        }
    )
    with pytest.raises(ValueError):
        clean_prices(frame)


def test_curtailment_cannot_create_excess_grid_import():
    b = Battery(connection_mw=5)
    r = transition(b, 0, (10, 0, 0, 10), -50, 0, 10)
    assert r["export_mw"] >= -5
    assert r["charge_mw"] == pytest.approx(5)


def test_roundoff_at_empty_battery_remains_valid_next_step():
    b = Battery()
    r = transition(b, 0.01, (0, 10, 0), 100)
    assert r["energy_mwh"] >= 0
    transition(b, r["energy_mwh"], (0, 10, 0), 100)
