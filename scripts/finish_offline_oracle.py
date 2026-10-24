"""Complete an offline-only hindsight solve with a longer explicit deadline.

The economic MILP and solver gap are unchanged. This is not used by an online
controller. Record the supplemental source/option provenance before execution.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from scipy.optimize import milp as scipy_milp
from solar_bidding.experiments import simulate
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads((ROOT / "configs/full_months.json").read_text())
    name = "august"
    target = ROOT / "reports/full_months" / name
    window = next(w for w in config["windows"] if w["name"] == name)
    record = {
        "reason": "Original offline hindsight solve reached 10-second deadline; no controller results or physical/economic constraints changed.",
        "scope": "August full-window offline oracle only",
        "time_limit_seconds": 120.0,
        "mip_rel_gap": 1e-6,
        "source": str(Path(__file__).relative_to(ROOT)),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "status": "started",
    }
    meta_path = target / "oracle_runtime_extension.json"
    meta_path.write_text(json.dumps(record, indent=2) + "\n")
    frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    val = (config["train_days"] + config["validation_days"]) * 288
    end = val + window["test_days"] * 288
    common = float(frame.RRP.iloc[:val].median())

    def extended_milp(*args, **kwargs):
        kwargs["options"] = {
            **kwargs.get("options", {}),
            "time_limit": record["time_limit_seconds"],
        }
        result = scipy_milp(*args, **kwargs)
        record.update(
            {
                "solver_status": int(result.status),
                "solver_message": str(result.message),
                "success": bool(result.success),
                "mip_gap": float(getattr(result, "mip_gap", float("nan"))),
                "mip_dual_bound": float(
                    getattr(result, "mip_dual_bound", float("nan"))
                ),
            }
        )
        meta_path.write_text(json.dumps(record, indent=2) + "\n")
        return result

    with patch("solar_bidding.model.milp", extended_milp):
        trajectory, metrics = simulate(
            frame, val, end, Battery(**config["battery"]), 24, common, kind="oracle"
        )
    metrics.update(
        {
            "window": name,
            "method": "oracle",
            "test_start": str(frame.timestamp.iloc[val]),
            "test_end": str(frame.timestamp.iloc[end - 1]),
            "test_days": window["test_days"],
            "offline_solver_time_limit_seconds": record["time_limit_seconds"],
        }
    )
    trajectory.to_csv(target / "oracle_trajectory.csv", index=False)
    (target / "oracle_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    record["status"] = "complete"
    meta_path.write_text(json.dumps(record, indent=2) + "\n")
    print(
        name,
        "offline oracle",
        round(metrics["net_value_aud"], 2),
        record["solver_message"],
        flush=True,
    )


if __name__ == "__main__":
    main()
