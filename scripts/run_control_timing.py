"""Run the V7 controlled curtailment-timing counterfactuals on saved trajectories."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from audit_economic_consistency import panel_specs
from control_timing_core import contract_audit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/control_timing"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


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


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("Refusing to overwrite existing control-timing outputs")
    OUT.mkdir(parents=True)
    specs = panel_specs()
    sources = {
        "scripts/control_timing_core.py": sha(ROOT / "scripts/control_timing_core.py"),
        "scripts/run_control_timing.py": sha(ROOT / "scripts/run_control_timing.py"),
        "scripts/audit_economic_consistency.py": sha(ROOT / "scripts/audit_economic_consistency.py"),
        "scripts/economic_consistency_core.py": sha(ROOT / "scripts/economic_consistency_core.py"),
        "docs/control_timing_protocol.md": sha(ROOT / "docs/control_timing_protocol.md"),
        "reports/mechanism_replication/calendar_01/forecast.npz": sha(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz"),
        "reports/mechanism_replication/calendar_01/fit_metadata.json": sha(ROOT / "reports/mechanism_replication/calendar_01/fit_metadata.json"),
        "reports/expanded/metrics.csv": sha(ROOT / "reports/expanded/metrics.csv"),
    }
    for spec in specs:
        for path in (spec["market"], spec["trajectory"]):
            sources[path] = sha(ROOT / path)
    write(OUT / "spec.json", dict(
        date="2026-10-29",
        scope="Post-outcome controlled curtailment-timing counterfactuals on fixed saved actions; no optimization or policy selection",
        protocol="docs/control_timing_protocol.md",
        contracts=dict(
            A="saved planned fraction plus realized headroom (production contract)",
            B="minimum realized connection headroom (within-interval solar feedback)",
            C="curtail all solar when issued current price <0, else B (block 1 only)",
            D="curtail all solar when realized price <0, else B (hindsight diagnostic)",
        ),
        sources=sources,
        notes=["battery actions, reserve, SOC, prices and terminal marks are held fixed",
               "C/D are not deployable policies",
               "the eight-block replication is unchanged"],
    ))
    write(OUT / "execution_lock.json", dict(
        frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        spec_sha256=sha(OUT / "spec.json"),
    ))
    with np.load(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz") as z:
        block1_forecast = z["points"][:, 0, 0]
    rows = []
    for item in specs:
        market = pd.read_csv(ROOT / item["market"])
        frame = market.iloc[6048:].reset_index(drop=True)
        trajectory = pd.read_csv(ROOT / item["trajectory"])
        if len(frame) != len(trajectory):
            raise ValueError(item["trajectory"])
        mark = period_mark(item["period"], market)
        forecast = block1_forecast if item["period"] == "calendar_01_2026_10" else None
        for result in contract_audit(frame, trajectory, item["schema"], mark, forecast):
            rows.append(dict(
                period=item["period"], method=item["method"], seed=item["seed"],
                path=item["path"], role=item["role"], schema=item["schema"], **result,
            ))
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "panel.csv", index=False)
    summary = data.groupby(["period", "method", "contract"], sort=True).agg(
        trajectories=("marked_aud", "size"),
        marked_mean_aud=("marked_aud", "mean"),
        delta_vs_A_mean_aud=("delta_vs_A_aud", "mean"),
        delta_vs_A_min_aud=("delta_vs_A_aud", "min"),
        delta_vs_A_max_aud=("delta_vs_A_aud", "max"),
        total_curtail_mwh=("total_curtail_mwh", "mean"),
        removed_curtail_mwh=("removed_curtail_mwh", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    block1 = data[data.period == "calendar_01_2026_10"]
    block1_summary = block1.groupby(["method", "contract"]).agg(
        marked_mean_aud=("marked_aud", "mean"),
        delta_vs_A_mean_aud=("delta_vs_A_aud", "mean"),
        removed_curtail_mwh=("removed_curtail_mwh", "mean"),
    ).reset_index()
    block1_summary.to_csv(OUT / "block1_summary.csv", index=False)
    write(OUT / "summary.json", dict(
        status="counterfactual_run_complete",
        block1_joint={row.contract: dict(marked_aud=float(row.marked_aud),
                                        delta_vs_A_aud=float(row.delta_vs_A_aud),
                                        removed_curtail_mwh=float(row.removed_curtail_mwh))
                      for row in block1[(block1.method == "joint")].itertuples(index=False)},
        block1_method_summary=block1_summary.to_dict("records"),
        periods=sorted(data.period.unique().tolist()),
        trajectories_contracts=len(data),
        limitations=[
            "fixed saved battery actions/SOC; no reoptimization",
            "C/D are counterfactual information contracts, not deployable policies",
            "removed curtailment value is at actual prices, not guaranteed profit",
            "block 1 only for the forecast-sign C contract",
            "no August 2025 data",
        ],
    ))
    print((OUT / "summary.json").read_text())


if __name__ == "__main__":
    main()
