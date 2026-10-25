"""Reproduce saved solver-gap flags without modifying frozen numerical code."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from solar_bidding.model import Battery
from solar_bidding.fcas_learning import JointEnsemble
import solar_bidding.fcas as physics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/fcas"


def main():
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    selected = json.loads((OUT / "selected.json").read_text())
    diagnostics = []
    for window in c["windows"]:
        folder = OUT / window["name"]
        for path in folder.glob("B_scenario_*_trajectory.csv"):
            tr = pd.read_csv(path)
            flagged = tr.index[tr.mip_gap > 1e-6 + 1e-9]
            if not len(flagged):
                continue
            frame = pd.read_csv(ROOT / "data/expanded" / window["name"] / "market.csv")
            frame["timestamp"] = pd.to_datetime(frame.timestamp)
            start = (
                c["train_days"] + c["calibration_days"] + c["validation_days"]
            ) * 288
            end = start + window["test_days"] * 288
            model = JointEnsemble(frame, c, selected["scenario_variant"])
            point = model.point_cube(frame, start, end)
            for offset in range(int(flagged.max()) + 1):
                t = start + offset
                h = min(c["horizon"], end - t)
                paths = model.paths(point[offset], t, frame.timestamp.iloc[t], h)
                if offset not in flagged:
                    continue
                captured = []
                original = physics.milp

                def capture(*args, **kwargs):
                    result = original(*args, **kwargs)
                    captured.append(
                        dict(
                            primal_objective=float(result.fun),
                            dual_bound=float(result.mip_dual_bound),
                            relative_gap=float(result.mip_gap),
                            success=bool(result.success),
                            status=int(result.status),
                            message=result.message,
                        )
                    )
                    return result

                physics.milp = capture
                try:
                    row = tr.iloc[offset]
                    terminal = float(frame.RRP.iloc[: c["train_days"] * 288].median())
                    plan = physics.solve_joint(
                        Battery(**c["battery"]),
                        float(row.energy_before_mwh),
                        paths,
                        terminal,
                        c["reserve_limit_mw"],
                        c["risk_weight"],
                        c["cvar_alpha"],
                    )
                finally:
                    physics.milp = original
                result = captured[0]
                result["absolute_primal_dual_gap_aud"] = abs(
                    result["primal_objective"] - result["dual_bound"]
                )
                result.update(
                    window=window["name"],
                    trajectory_file=path.name,
                    interval_offset=offset,
                    timestamp=row.timestamp,
                    saved_relative_gap=float(row.mip_gap),
                    reproduced_first_control=plan.controls[0].tolist(),
                    recorded_first_action=[
                        float(row.charge_mw),
                        float(row.discharge_mw),
                        float(row.curtail_fraction),
                        float(row.enabled_reserve_mw),
                    ],
                    note="Diagnostic replay, not retroactively recorded original primal/dual objectives. Replays same forecaster chronology and state; source dispatch/results are unchanged.",
                )
                np.testing.assert_allclose(
                    plan.controls[0][[0, 1, 2, 5]],
                    result["recorded_first_action"],
                    atol=2e-5,
                )
                diagnostics.append(result)
    (OUT / "solver_gap_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
