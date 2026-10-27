"""Independent audit for the post-outcome June spike forecast interventions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from solar_bidding.fcas import execute_joint
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spike_forensics"
SOURCE = ROOT / "reports/inventory_value/inventory_june_2025"
START = 6048
H = 72


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def near(a, b, atol=2e-5):
    np.testing.assert_allclose(a, b, atol=atol, rtol=1e-9)


def audit_solver(table):
    assert table.success.all() and (table.status == 0).all()
    vals = table[["primal_objective_aud", "dual_bound_aud", "absolute_gap_aud", "relative_gap"]]
    assert np.isfinite(vals).all().all()
    gap = abs(table.primal_objective_aud - table.dual_bound_aud)
    near(gap, table.absolute_gap_aud)
    assert ((gap <= 1e-6 + 1e-10) | (table.relative_gap <= 1e-6 + 1e-10)).all()
    return int(len(table))


def execute_rows(b, energy, controls, market, indices):
    replay = []
    for control, ix in zip(controls, indices, strict=True):
        row = execute_joint(b, energy, control,
                            float(market.RRP.iloc[ix]),
                            float(market.RAISE6SECRRP.iloc[ix]),
                            float(market.solar_mw.iloc[ix]), 0.0)
        replay.append(row)
        energy = row["energy_mwh"]
    return pd.DataFrame(replay), energy


def main():
    spec = json.loads((OUT / "spec.json").read_text())
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    assert complete["status"] == "complete"
    assert complete["replay_rows"] == 8 * 1945
    assert complete["new_replay_rows"] == 6 * 1945
    assert complete["probe_rows"] == len(spec["probe_offsets"]) * 2 * len(spec["probe_variants"]) * 2
    for rel, expected in spec["source_hashes"].items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected, f"source hash mismatch: {rel}"

    c = json.loads((ROOT / "configs/inventory_value.json").read_text())
    b = Battery(**c["battery"])
    market = pd.read_csv(ROOT / "data/expanded/inventory_june_2025/market.csv")
    points = np.load(SOURCE / "value_model.npz")["points"]
    refs = {m: read(SOURCE / f"{m}_none_trajectory.csv")
            for m in ("energy_only", "joint_nominal")}
    n = spec["replay_intervals"]
    assert n == len(points) - H + 1 == 1945
    assert spec["start_index"] == START and spec["horizon"] == H
    near(spec["terminal"], float(market.RRP.iloc[:4032].median()))
    expected_times = market.timestamp.iloc[START:START+n].astype(str).to_numpy()
    assert len(expected_times) == n

    summary = read(OUT / "replay_summary.csv")
    assert len(summary) == 8
    replay_count = 0
    for variant in spec["variants"]:
        for method in ("energy_only", "joint_nominal"):
            tr = read(OUT / f"{variant}_{method}_trajectory.csv")
            assert len(tr) == n
            assert np.array_equal(tr.timestamp.astype(str).to_numpy(), expected_times)
            assert np.isfinite(tr.select_dtypes(include="number")).all().all()
            near(tr.energy_before_mwh.iloc[0], b.initial_mwh)
            near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
            if variant == "forecast":
                baseline = refs[method].iloc[:n]
                for col in ("energy_before_mwh", "energy_mwh", "charge_mw", "discharge_mw",
                            "enabled_reserve_mw", "curtail_fraction", "curtailed_mw",
                            "base_export_mw", "mean_export_mw", "peak_export_mw", "price",
                            "reserve_price", "solar_mw", "base_energy_cash_aud",
                            "capacity_cash_aud", "degradation_aud", "reward_aud"):
                    near(tr[col], baseline[col])
            else:
                # Runner stores executed action columns rather than the raw MILP
                # vectors. The nominal post-energy coordinate is reconstructed
                # from the saved executed SOC; mode follows the charge binary.
                ctrls = np.column_stack([tr.charge_mw, tr.discharge_mw,
                    tr.curtail_fraction, tr.energy_mwh,
                    (tr.charge_mw > 1e-7).astype(float), tr.enabled_reserve_mw])
                # Independently replay every transition and all cash against actual inputs.
                replay, final_e = execute_rows(b, b.initial_mwh, ctrls, market,
                                               range(START, START+n))
                for col in replay.columns:
                    near(tr[col], replay[col])
                # Validate the current issued forecast vector used by every
                # replan against the locked point cube and intervention rule.
                truth_rows = market.iloc[START:START+n]
                p0, q0, z0 = points[:n, 0, 0], points[:n, 0, 1], points[:n, 0, 2]
                near(tr.forecast_p, truth_rows.RRP.to_numpy() if variant in ("p_truth", "pq_truth") else p0)
                near(tr.forecast_q, truth_rows.RAISE6SECRRP.to_numpy() if variant in ("q_truth", "pq_truth") else q0)
                near(tr.forecast_solar, z0)
                nominal = tr.energy_before_mwh.to_numpy() + b.eta_charge*tr.charge_mw.to_numpy()/12 - tr.discharge_mw.to_numpy()/(12*b.eta_discharge)
                near(tr.energy_mwh, nominal)
                assert np.all((tr.charge_mw <= 1e-7) | ((tr.discharge_mw + tr.enabled_reserve_mw) <= 1e-7))
                assert (tr.enabled_reserve_mw.to_numpy() <= (4. if method == "joint_nominal" else 0.) + 1e-6).all()
                actual_solar = truth_rows.solar_mw.to_numpy()
                base_export = actual_solar-tr.curtailed_mw.to_numpy()+tr.discharge_mw.to_numpy()-tr.charge_mw.to_numpy()
                assert (tr.curtail_fraction.to_numpy() >= -1e-7).all() and (tr.curtail_fraction.to_numpy() <= 1+1e-7).all()
                assert (base_export >= -b.connection_mw-1e-6).all()
                assert (base_export+tr.enabled_reserve_mw.to_numpy() <= b.connection_mw+1e-6).all()
                row = summary[(summary.variant == variant) & (summary.method == method)].iloc[0]
                near(row.cash_aud, replay.reward_aud.sum())
                near(row.final_energy_mwh, final_e)
                near(row.inventory_mark_aud, spec["terminal"] * (final_e-b.initial_mwh))
                near(row.value_aud, replay.reward_aud.sum()+spec["terminal"]*(final_e-b.initial_mwh))
                replay_count += len(tr)
            # Audit the published aggregate row for both reference and new runs.
            row = summary[(summary.variant == variant) & (summary.method == method)].iloc[0]
            near(row.intervals, n)
            near(row.cash_aud, tr.reward_aud.sum())
            near(row.final_energy_mwh, tr.energy_mwh.iloc[-1])
            near(row.capacity_cash_aud, tr.capacity_cash_aud.sum())
            near(row.inventory_mark_aud, spec["terminal"]*(tr.energy_mwh.iloc[-1]-b.initial_mwh))
            near(row.value_aud, row.cash_aud+row.inventory_mark_aud)

    probes = read(OUT / "probes.csv")
    plans = read(OUT / "probe_plans.csv")
    solver = read(OUT / "solver.csv")
    solves = audit_solver(solver)
    assert np.array_equal(solver.solve_id.to_numpy(), np.arange(len(solver)))
    assert len(probes) == complete["probe_rows"]
    assert probes.solve_id.is_unique and plans.solve_id.nunique() == len(probes)
    assert set(plans.step.unique()) == set(range(H))
    assert (plans.groupby("solve_id").size() == H).all()
    probe_lookup = probes.set_index("solve_id")
    assert set(probe_lookup.index) == set(plans.solve_id.unique())
    for row in probes.itertuples():
        ix = START + int(row.offset)
        assert 0 <= row.offset < n
        state_ref = refs[row.reference_state]
        near(row.energy_mwh, state_ref.energy_before_mwh.iloc[row.offset])
        assert str(row.timestamp) == str(state_ref.timestamp.iloc[row.offset])
        truth = market.loc[ix:ix+H-1, ["RRP", "RAISE6SECRRP", "solar_mw"]].to_numpy(float)
        point = points[row.offset].copy()
        variant = row.variant
        if variant in ("p_truth", "pq_truth", "all_truth"):
            point[:, 0] = truth[:, 0]
        if variant in ("q_truth", "pq_truth", "all_truth"):
            point[:, 1] = truth[:, 1]
        if variant == "q_current_truth":
            point[0, 1] = truth[0, 1]
        if variant == "q_future_truth":
            point[1:, 1] = truth[1:, 1]
        if variant == "all_truth":
            point[:, 2] = truth[:, 2]
        near(row.forecast_p, point[0, 0])
        near(row.forecast_q, point[0, 1])
        near(row.actual_p, truth[0, 0])
        near(row.actual_q, truth[0, 1])
        group = plans[plans.solve_id == row.solve_id].sort_values("step")
        ctrl = group[[f"control_{j}" for j in range(6)]].to_numpy(float)
        assert np.array_equal(group.step.to_numpy(), np.arange(H))
        assert (ctrl >= -1e-7).all()
        assert (ctrl[:, 0] <= b.power_mw+1e-6).all()
        assert (ctrl[:, 1]+ctrl[:, 5] <= b.power_mw+1e-6).all()
        limit = 4. if row.method == "joint_nominal" else 0.
        assert (ctrl[:, 5] <= limit+1e-6).all()
        assert np.max(abs(ctrl[:, 4]-np.round(ctrl[:, 4]))) <= 1e-7
        assert (ctrl[:, 2] >= -1e-7).all() and (ctrl[:, 2] <= 1+1e-7).all()
        assert (ctrl[:, 0] <= b.power_mw*ctrl[:, 4]+1e-6).all()
        assert (ctrl[:, 1]+ctrl[:, 5] <= b.power_mw*(1-ctrl[:, 4])+1e-6).all()
        near(ctrl[:, 3], row.energy_mwh + np.cumsum(
            b.eta_charge*ctrl[:, 0]/12-ctrl[:, 1]/(12*b.eta_discharge)))
        assert (ctrl[:, 3] >= ctrl[:, 5]/(12*b.eta_discharge)-1e-6).all()
        assert (ctrl[:, 3] <= b.capacity_mwh+1e-6).all()
        solar_plan = point[:, 2]
        peak_export = solar_plan*(1-ctrl[:, 2])+ctrl[:, 1]-ctrl[:, 0]+ctrl[:, 5]
        base_export = solar_plan*(1-ctrl[:, 2])+ctrl[:, 1]-ctrl[:, 0]
        assert (peak_export <= b.connection_mw+1e-6).all()
        assert (base_export >= -b.connection_mw-1e-6).all()
        # Reproduce the exact constant omitted from joint_cost's decision form.
        passive_constant = np.sum(point[:, 0] * (point[:, 2] - np.minimum(point[:, 2], b.connection_mw))) / 12
        predicted = (-(1/12) * np.sum(
            (point[:, 0] + b.degradation_aud_mwh) * ctrl[:, 0]
            + (b.degradation_aud_mwh - point[:, 0]) * ctrl[:, 1]
            + point[:, 0] * point[:, 2] * ctrl[:, 2]
            - point[:, 1] * ctrl[:, 5]
        ) + spec["terminal"] * (ctrl[-1, 3] - row.energy_mwh)
                     + passive_constant)
        near(row.predicted_return_aud, predicted, atol=5e-5)
        telem = solver.loc[solver.solve_id == row.solve_id].iloc[0]
        near(row.predicted_return_aud,
             -telem.primal_objective_aud + passive_constant-spec["terminal"]*row.energy_mwh,
             atol=5e-5)
        # Matched paired solve: reserve-enabled joint feasible set contains the
        # zero-reserve energy-only feasible set at identical state and inputs.
        mate = probes[(probes.offset == row.offset)
                      & (probes.reference_state == row.reference_state)
                      & (probes.variant == row.variant)
                      & (probes.method != row.method)]
        assert len(mate) == 1
        if row.method == "joint_nominal":
            assert row.predicted_return_aud + 2e-5 >= mate.predicted_return_aud.iloc[0]
        # Replay open-loop realized control sequence through the physical/cash
        # execution function, including actual solar headroom and zero calls.
        phys, final_e = execute_rows(b, row.energy_mwh, ctrl, market, range(ix, ix+H))
        openloop = phys.reward_aud.sum() + spec["terminal"] * (final_e-row.energy_mwh)
        near(row.realized_open_loop_return_aud, openloop, atol=5e-5)
        near(row.realized_first_cash_aud, phys.reward_aud.iloc[0])
        near(row.charge_mw, phys.charge_mw.iloc[0])
        near(row.discharge_mw, phys.discharge_mw.iloc[0])
        near(row.reserve_mw, phys.enabled_reserve_mw.iloc[0])

    # Reserve price is immaterial to an energy-only solve whose reserve limit
    # is zero. Confirm q_truth reproduces the forecast trajectory's physical and
    # financial columns; q forecasts themselves may differ in the log.
    q_e = read(OUT / "q_truth_energy_only_trajectory.csv")
    f_e = read(OUT / "forecast_energy_only_trajectory.csv")
    for col in ("energy_before_mwh", "energy_mwh", "charge_mw", "discharge_mw",
                "enabled_reserve_mw", "curtail_fraction", "curtailed_mw", "base_export_mw",
                "price", "reserve_price", "solar_mw", "reward_aud", "capacity_cash_aud",
                "degradation_aud"):
        near(q_e[col], f_e[col])

    result = dict(status="passed", source_hashes_checked=len(spec["source_hashes"]),
                  replay_intervals_per_cell=n, replay_cells=8,
                  independently_replayed_intervals=replay_count,
                  probe_rows=len(probes), probe_plan_rows=len(plans),
                  solver_rows_checked=solves, matched_objective_pairs=len(probes)//2,
                  scope="Independent replay and accounting audit; no scientific winner or deployment claim")
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
