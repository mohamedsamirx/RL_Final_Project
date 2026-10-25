"""Guard the key ablation confound: disabling reserve must not disable CVaR."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from solar_bidding.model import Battery


@pytest.mark.parametrize(
    "method,expected_risk", [("A_point", 0.0), ("B_scenario", 0.25)]
)
def test_reserve_disabled_intervention_keeps_planner_risk(
    monkeypatch, method, expected_risk
):
    path = Path(__file__).resolve().parents[1] / "scripts/run_fcas.py"
    spec = importlib.util.spec_from_file_location("v3_frozen_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def solve(b, energy, paths, terminal, limit, risk, alpha):
        calls.append((limit, risk))
        return SimpleNamespace(
            controls=np.array([[0.0, 0.0, 0.0, energy, 0.0, 0.0]]),
            seconds=0.0,
            mip_gap=0.0,
        )

    monkeypatch.setattr(module, "solve_joint", solve)

    class Model:
        def point_cube(self, frame, start, end):
            return np.zeros((end - start, 1, 3))

        def paths(self, point, t, stamp, h):
            return point[None, :h]

    frame = pd.DataFrame(
        dict(
            timestamp=pd.date_range(
                "2025-01-01 00:05", periods=576, freq="5min", tz="Etc/GMT-10"
            ),
            RRP=100.0,
            RAISE6SECRRP=1.0,
            solar_mw=0.0,
        )
    )
    c = dict(
        battery=vars(Battery()),
        train_days=1,
        horizon=1,
        rule_quantiles=[0.4, 0.6],
        risk_weight=0.25,
        reserve_limit_mw=0.0,
        cvar_alpha=0.75,
    )
    tr, _, _ = module.simulate(frame, c, Model(), 288, 576, method, "synthetic_stress")
    assert calls == [(0.0, expected_risk)] * 288
    np.testing.assert_allclose(tr.enabled_reserve_mw, 0)
    np.testing.assert_allclose(tr.activation_energy_mwh, 0)
