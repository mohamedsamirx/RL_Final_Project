"""Independent replay and provenance audit for the single q-persistence control."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/reserve_persistence_control"
IV = ROOT / "reports/inventory_value"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def near(a, b, atol=2e-5):
    np.testing.assert_allclose(a, b, atol=atol, rtol=1e-9)


def main():
    spec = json.loads((OUT / "spec.json").read_text())
    done = json.loads((OUT / "COMPLETE.json").read_text())
    assert done["status"] == "complete"
    for rel, expected in spec["source_hashes"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    c = json.loads((ROOT / "configs/inventory_value.json").read_text())
    b = Battery(**c["battery"])
    summary = read(OUT / "summary.csv")
    assert len(summary) == 4
    intervals = solves = 0
    for w in c["windows"]:
        name = w["name"]
        folder = OUT / name
        market = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        points = np.load(IV / name / "value_model.npz")["points"]
        terminal = float(market.RRP.iloc[:4032].median())
        tr, solver = read(folder / "trajectory.csv"), read(folder / "solver.csv")
        assert len(tr) == len(solver) == 2016
        assert np.array_equal(solver.solve_id.to_numpy(), np.arange(2016))
        assert np.array_equal(tr.offset.to_numpy(), np.arange(2016))
        indices = np.arange(spec["start_index"], spec["start_index"]+2016)
        assert np.array_equal(tr.market_index.to_numpy(), indices)
        assert np.array_equal(tr.timestamp.astype(str).to_numpy(), market.timestamp.iloc[indices].astype(str).to_numpy())
        assert solver.success.all() and (solver.status == 0).all()
        gap = abs(solver.primal_objective_aud-solver.dual_bound_aud)
        near(gap, solver.absolute_gap_aud)
        assert ((gap <= 1e-6+1e-10) | (solver.relative_gap <= 1e-6+1e-10)).all()
        assert (solver.horizon == 72).all() and (solver.reserve_limit_mw == 4).all()
        assert (tr.energy_before_mwh.iloc[0] == b.initial_mwh)
        near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
        assert np.isfinite(tr.select_dtypes(include="number")).all().all()
        near(tr.price, market.RRP.iloc[indices])
        near(tr.reserve_price, market.RAISE6SECRRP.iloc[indices])
        near(tr.solar_mw, market.solar_mw.iloc[indices])
        near(tr.previous_reserve_price, market.RAISE6SECRRP.iloc[indices-1])
        near(tr.issued_q, tr.previous_reserve_price)
        near(solver.previous_reserve_price, tr.previous_reserve_price)
        near(solver.issued_q, tr.issued_q)
        near(tr.issued_p, points[:2016, 0, 0])
        near(tr.issued_solar, points[:2016, 0, 2])
        near(solver.issued_p, tr.issued_p)
        near(solver.issued_solar, tr.issued_solar)
        near(tr.activation_fraction, np.zeros(2016))
        near(solver.market_index, indices)
        near(solver.initial_energy_mwh, tr.energy_before_mwh)
        controls = solver[[f"control_{j}" for j in range(6)]].to_numpy(float)
        near(controls[:, 0], tr.charge_mw)
        near(controls[:, 1], tr.discharge_mw)
        near(controls[:, 2], tr.curtail_fraction)
        near(controls[:, 3], tr.post_energy_plan_mwh)
        near(controls[:, 4], tr.control_mode)
        near(controls[:, 5], tr.enabled_reserve_mw)
        assert (controls[:, 0] >= -1e-7).all() and (controls[:, 0] <= b.power_mw+1e-6).all()
        assert (controls[:, 1] >= -1e-7).all() and (controls[:, 1]+controls[:, 5] <= b.power_mw+1e-6).all()
        assert (controls[:, 5] >= -1e-7).all() and (controls[:, 5] <= 4+1e-6).all()
        assert (controls[:, 2] >= -1e-7).all() and (controls[:, 2] <= 1+1e-7).all()
        assert np.max(abs(controls[:, 4]-np.round(controls[:, 4]))) <= 1e-7
        assert (controls[:, 0] <= b.power_mw*controls[:, 4]+1e-6).all()
        assert (controls[:, 1]+controls[:, 5] <= b.power_mw*(1-controls[:, 4])+1e-6).all()
        nominal = tr.energy_before_mwh.to_numpy()+b.eta_charge*controls[:, 0]/12-controls[:, 1]/(12*b.eta_discharge)
        near(tr.energy_mwh, nominal)
        assert (controls[:, 3] >= controls[:, 5]/(12*b.eta_discharge)-1e-6).all()
        assert (controls[:, 3] <= b.capacity_mwh+1e-6).all()
        export = tr.solar_mw.to_numpy()-tr.curtailed_mw.to_numpy()+tr.discharge_mw.to_numpy()-tr.charge_mw.to_numpy()
        assert (export >= -b.connection_mw-1e-6).all()
        assert (export+tr.enabled_reserve_mw.to_numpy() <= b.connection_mw+1e-6).all()
        replay, energy, = [], b.initial_mwh
        for control, ix in zip(controls, indices, strict=True):
            row = execute_joint(b, energy, control,
                                float(market.RRP.iloc[ix]), float(market.RAISE6SECRRP.iloc[ix]),
                                float(market.solar_mw.iloc[ix]), 0.)
            replay.append(row)
            energy = row["energy_mwh"]
        replay = pd.DataFrame(replay)
        for col in replay.columns:
            near(tr[col], replay[col])
        # Cross-check each published summary row, including terminal inventory mark.
        for method in ("energy_only", "joint_nominal"):
            baseline = json.loads((IV/name/f"{method}_none_metrics.json").read_text())
            row = summary[(summary.window == name) & (summary.baseline_method == method)].iloc[0]
            value = replay.reward_aud.sum()+terminal*(energy-b.initial_mwh)
            near(row.intervals, 2016)
            near(row.cash_aud, replay.reward_aud.sum())
            near(row.final_energy_mwh, energy)
            near(row.inventory_mark_aud, terminal*(energy-b.initial_mwh))
            near(row.value_aud, value)
            near(row.baseline_value_aud, baseline["net_value_aud"])
            near(row.baseline_cash_aud, baseline["cash_aud"])
            near(row.baseline_final_energy_mwh, baseline["final_energy_mwh"])
            near(row.delta_value_aud, value-baseline["net_value_aud"])
        intervals += len(tr)
        solves += len(solver)
    result = dict(status="passed", source_hashes_checked=len(spec["source_hashes"]),
                  blocks=len(c["windows"]), replay_intervals=intervals, solver_rows=solves,
                  scope="Independent input, telemetry, physical, cash, and summary audit; exploratory post-hoc comparison")
    (OUT/"verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
