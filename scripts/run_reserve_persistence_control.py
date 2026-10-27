"""Post-hoc causal reserve-price persistence control on the two locked weeks."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd

from solar_bidding.fcas import solve_joint, execute_joint
from solar_bidding.model import Battery
from run_confirmatory import solver_telemetry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/reserve_persistence_control"
IV = ROOT / "reports/inventory_value"
H = 72
START = 6048


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("Existing persistence-control results preserved; refusing overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / "configs/inventory_value.json"
    c = json.loads(config_path.read_text())
    blocks = []
    for w in c["windows"]:
        market_path = ROOT / "data/expanded" / w["name"] / "market.csv"
        model_path = IV / w["name"] / "value_model.npz"
        blocks.append(dict(name=w["name"], market=market_path, model=model_path,
                           reference=IV / w["name"]))
    sources = [Path(__file__), config_path,
               ROOT / "scripts/run_confirmatory.py",
               ROOT / "src/solar_bidding/fcas.py", ROOT / "src/solar_bidding/model.py",
               *[x[k] for x in blocks for k in ("market", "model")],
               *[x["reference"] / f"{m}_none_trajectory.csv" for x in blocks
                 for m in ("energy_only", "joint_nominal")]]
    spec = dict(
        scope="Exploratory post-hoc single-control comparison; no fresh holdout or deployment claim",
        run_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        method="Replace all 72 reserve-price forecasts by the last observed RAISE6SECRRP at t-1; retain cached p and solar forecasts",
        source_hashes={str(p.relative_to(ROOT)): digest(p) for p in sources},
        start_index=START, horizon=H, intervals_per_window=2016,
        battery=c["battery"], reserve_limit_mw=4.0, terminal="median of first 4032 RRP observations per block",
        initial_energy_mwh=c["battery"]["initial_mwh"], activation="zero for all intervals",
        forecast_sources="Existing cached causal point-cube energy and solar forecasts; no refit",
        windows=[w["name"] for w in c["windows"]], baseline_files=["energy_only_none", "joint_nominal_none"],
        inference="Post-hoc exploratory reuse of two historical blocks; no selection, significance, or generalization claim")
    spec_path = OUT / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    b = Battery(**c["battery"])
    summaries = []
    for w in blocks:
        folder = OUT / w["name"]
        folder.mkdir()
        market = pd.read_csv(w["market"])
        points = np.load(w["model"])["points"]
        ref = w["reference"]
        terminal = float(market.RRP.iloc[:4032].median())
        assert len(points) == len(market) - 21*288
        end = START + 2016
        assert end <= len(points) + START  # full interval window, forecasts fixed at 72 leads
        e = b.initial_mwh
        trajectories, telemetry = [], []
        for offset, t in enumerate(range(START, end)):
            issue = points[offset].copy()
            assert issue.shape == (H, 3)
            previous_q = float(market.RAISE6SECRRP.iloc[t-1])
            issue[:, 1] = previous_q
            with solver_telemetry() as record:
                plan = solve_joint(b, e, issue[None], terminal, reserve_limit=4.0)
            control = plan.controls[0]
            row = execute_joint(b, e, control, float(market.RRP.iloc[t]),
                                float(market.RAISE6SECRRP.iloc[t]),
                                float(market.solar_mw.iloc[t]), 0.0)
            row.update(timestamp=str(market.timestamp.iloc[t]), offset=offset,
                       market_index=t, previous_reserve_price=previous_q,
                       issued_p=float(issue[0, 0]), issued_q=float(issue[0, 1]),
                       issued_solar=float(issue[0, 2]),
                       predicted_return_aud=float(plan.returns[0]),
                       control_mode=float(control[4]), post_energy_plan_mwh=float(control[3]))
            trajectories.append(row)
            telemetry.append(dict(solve_id=offset, market_index=t, offset=offset,
                                  initial_energy_mwh=e, terminal_aud_mwh=terminal,
                                  horizon=H, reserve_limit_mw=4., previous_reserve_price=previous_q,
                                  issued_p=issue[0, 0], issued_q=issue[0, 1], issued_solar=issue[0, 2],
                                  primal_objective_aud=record[0]["primal_objective_aud"],
                                  dual_bound_aud=record[0]["dual_bound_aud"],
                                  absolute_gap_aud=record[0]["absolute_gap_aud"],
                                  relative_gap=record[0]["relative_gap"],
                                  success=record[0]["success"], status=record[0]["status"],
                                  solve_seconds=plan.seconds,
                                  **{f"control_{j}": float(v) for j, v in enumerate(control)}))
            e = row["energy_mwh"]
            if offset and offset % 400 == 0:
                print(w["name"], "INTERVAL", offset, 2016, flush=True)
        tr = pd.DataFrame(trajectories)
        sol = pd.DataFrame(telemetry)
        tr.to_csv(folder / "trajectory.csv", index=False)
        sol.to_csv(folder / "solver.csv", index=False)
        for method in ("energy_only", "joint_nominal"):
            baseline = json.loads((ref / f"{method}_none_metrics.json").read_text())
            summaries.append(dict(window=w["name"], method="q_persistence", intervals=len(tr),
                                  cash_aud=float(tr.reward_aud.sum()),
                                  final_energy_mwh=float(e),
                                  inventory_mark_aud=terminal*(e-b.initial_mwh),
                                  value_aud=float(tr.reward_aud.sum()+terminal*(e-b.initial_mwh)),
                                  capacity_cash_aud=float(tr.capacity_cash_aud.sum()),
                                  baseline_method=method, baseline_value_aud=baseline["net_value_aud"],
                                  baseline_cash_aud=baseline["cash_aud"],
                                  baseline_final_energy_mwh=baseline["final_energy_mwh"],
                                  delta_value_aud=float(tr.reward_aud.sum()+terminal*(e-b.initial_mwh)-baseline["net_value_aud"])))
        pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
        print("COMPLETE_BLOCK", w["name"], len(tr), flush=True)
    (OUT / "COMPLETE.json").write_text(json.dumps(dict(status="complete", blocks=len(blocks),
        intervals_per_block=2016, total_intervals=2016*len(blocks),
        solves=2016*len(blocks), source_hashes=len(spec["source_hashes"])), indent=2)+"\n")


if __name__ == "__main__":
    main()
