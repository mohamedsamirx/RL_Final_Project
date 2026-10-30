"""Post-hoc economic-consistency audit for saved solar–battery trajectories.

No policy is optimized or selected.  The audit reconstructs the passive-solar
reference, waterfall components, curtailment split, fixed-action wear sensitivity
and strict control bounds from existing frozen artifacts.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from economic_consistency_core import (
    DT,
    WEAR_RATES,
    audit_trajectory,
    curtailment_split,
    strict_validate_saved_frame,
    validate_control,
    wear_sensitivity,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/economic_consistency"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def panel_specs():
    """Existing saved artifacts only; overlapping periods are labeled explicitly."""
    rows = []

    def add(period, method, seed, path, market, trajectory, schema, role, note=""):
        rows.append(dict(period=period, method=method, seed=int(seed), path=int(path),
                         market=str(market), trajectory=str(trajectory),
                         schema=schema, role=role, note=note))

    # Fresh calendar block 1.
    for path in (1701, 1702, 1703):
        add("calendar_01_2026_10", "joint", 0, path,
            "reports/mechanism_replication/calendar_01/market.csv",
            f"reports/mechanism_replication/calendar_01/joint_{path}_trajectory.csv",
            "joint", "fixed_reference")
        for seed in (42, 43, 44):
            for method, stem in (("fqi", "fqi"), ("adv_fqi", "adv_fqi"), ("q24_gap", "q24_gap")):
                add("calendar_01_2026_10", method, seed, path,
                    "reports/mechanism_replication/calendar_01/market.csv",
                    f"reports/mechanism_replication/calendar_01/{stem}_{seed}_{path}_trajectory.csv",
                    "joint", "learned")

    # July 2025 development: learned families + joint reference.
    for path in (1701, 1702, 1703):
        add("july_2025_development", "joint", 0, path,
            "data/expanded/reserve_validation_2025_07/market.csv",
            f"reports/reserve_validation/reserve_validation_2025_07/joint_nominal_iid_{path}_trajectory.csv",
            "joint", "fixed_reference")
        for seed in (42, 43, 44):
            add("july_2025_development", "fqi", seed, path,
                "data/expanded/reserve_validation_2025_07/market.csv",
                f"reports/expert_selector/validation/fqi_{seed}_iid_{path}_trajectory.csv",
                "joint", "learned")
            add("july_2025_development", "adv_fqi", seed, path,
                "data/expanded/reserve_validation_2025_07/market.csv",
                f"reports/advantage_selector/validation/adv_fqi_{seed}_iid_{path}_trajectory.csv",
                "joint", "learned")
            add("july_2025_development", "q24_gap", seed, path,
                "data/expanded/reserve_validation_2025_07/market.csv",
                f"reports/rollout_ranker/validation/q24_gap_{seed}_iid_{path}_trajectory.csv",
                "joint", "learned")

    # Fixed experts in the July and disjoint validation weeks.
    for period, week in (("july_2025_fixed", "2025_07"),
                         ("reserve_validation_2025_01", "2025_01"),
                         ("reserve_validation_2025_04", "2025_04")):
        market = f"data/expanded/reserve_validation_{week}/market.csv"
        base = f"reports/reserve_validation/reserve_validation_{week}"
        for path in (1701, 1702, 1703):
            add(period, "joint", 0, path, market,
                f"{base}/joint_nominal_iid_{path}_trajectory.csv", "joint", "fixed_reference")
            add(period, "q_persistence", 0, path, market,
                f"{base}/q_persistence_iid_{path}_trajectory.csv", "joint", "fixed_expert")
            add(period, "fixed_mark", 0, path, market,
                f"{base}/fixed_mark_iid_{path}_trajectory.csv", "joint", "fixed_expert")
        add(period, "energy_only", 0, 1701, market,
            f"{base}/energy_only_none_trajectory.csv", "joint", "fixed_expert",
            "activation-invariant; one path")

    # Expanded seasonal benchmark (energy-only schema).
    for month in ("january", "april", "july"):
        for method in ("rule", "persistence", "persistence_lex", "ridge_default",
                       "ridge_selected", "seasonal", "oracle"):
            add(f"expanded_2026_{month}", method, 0, 0,
                f"data/expanded/{month}/market.csv",
                f"reports/expanded/{month}/{method}_trajectory.csv",
                "seasonal", "oracle_diagnostic" if method == "oracle" else "controller")
    return rows


def load_market(path):
    frame = pd.read_csv(ROOT / path)
    if len(frame) != 8064:
        raise ValueError(f"Unexpected market length: {path}")
    return frame.iloc[6048:].reset_index(drop=True), frame


def period_mark(period, full):
    """Use the original study's reporting mark for each included period."""
    if period.startswith("expanded_2026_"):
        window = period.removeprefix("expanded_2026_")
        metrics = pd.read_csv(ROOT / "reports/expanded/metrics.csv")
        values = metrics.loc[metrics.window == window, "report_value_aud_mwh"].unique()
        if len(values) != 1:
            raise ValueError(f"Ambiguous expanded reporting mark: {period}")
        return float(values[0])
    if period == "calendar_01_2026_10":
        meta = json.loads((ROOT / "reports/mechanism_replication/calendar_01/fit_metadata.json").read_text())
        return float(meta["terminal_aud_mwh"])
    return float(full.RRP.iloc[:4032].median())


def panel():
    specs = panel_specs()
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise RuntimeError("Refusing to overwrite existing economic-consistency outputs")
    sources = {
        "scripts/economic_consistency_core.py": sha(ROOT / "scripts/economic_consistency_core.py"),
        "scripts/audit_economic_consistency.py": sha(ROOT / "scripts/audit_economic_consistency.py"),
        "docs/economic_consistency_protocol.md": sha(ROOT / "docs/economic_consistency_protocol.md"),
        "reports/mechanism_replication/calendar_01/forecast.npz": sha(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz"),
        "reports/mechanism_replication/calendar_01/fit_metadata.json": sha(ROOT / "reports/mechanism_replication/calendar_01/fit_metadata.json"),
        "reports/expanded/metrics.csv": sha(ROOT / "reports/expanded/metrics.csv"),
    }
    for spec in specs:
        for path in (spec["market"], spec["trajectory"]):
            if (ROOT / path).is_file():
                sources[path] = sha(ROOT / path)
            else:
                raise FileNotFoundError(path)
    spec = dict(
        date="2026-10-29",
        scope="Post-outcome economic-consistency audit; no policy training, selection or date change",
        protocol="docs/economic_consistency_protocol.md",
        panel_size=len(specs),
        wear_rates_aud_mwh=list(WEAR_RATES),
        sources=sources,
        notes=[
            "overlapping July periods are the same market week, not independent blocks",
            "the eight-block calendar study remains at 1/8 and is not modified",
            "oracle trajectories are diagnostic, not deployable controllers",
            "passive solar is a benchmark, not a policy recommendation",
        ],
    )
    write(OUT / "spec.json", spec)
    write(OUT / "execution_lock.json", dict(
        frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        spec_sha256=sha(OUT / "spec.json"),
    ))
    records = []
    validation = []
    for item in specs:
        frame, full = load_market(item["market"])
        trajectory = pd.read_csv(ROOT / item["trajectory"])
        if len(trajectory) != len(frame):
            raise ValueError(f"Length mismatch: {item['trajectory']}")
        mark = period_mark(item["period"], full)
        record = audit_trajectory(frame, trajectory, mark, item["schema"])
        record.update({key: item[key] for key in
                       ("period", "method", "seed", "path", "role", "note", "market", "trajectory")})
        records.append(record)
        try:
            strict_validate_saved_frame(trajectory, item["schema"])
            if item["schema"] == "joint":
                # Check every saved first action with the independent strict validator.
                for row in trajectory.itertuples(index=False):
                    validate_control(
                        np.asarray([row.charge_mw, row.discharge_mw, row.curtail_fraction,
                                    row.energy_mwh,
                                    1.0 if row.charge_mw > 1e-6 else 0.0,
                                    row.enabled_reserve_mw]),
                        float(row.energy_before_mwh), float(row.solar_mw),
                    )
            validation.append(dict(period=item["period"], method=item["method"],
                                   seed=item["seed"], path=item["path"],
                                   schema=item["schema"], passed=True, rows=len(trajectory)))
        except Exception as exc:
            validation.append(dict(period=item["period"], method=item["method"],
                                   seed=item["seed"], path=item["path"],
                                   schema=item["schema"], passed=False, rows=len(trajectory),
                                   error=repr(exc)))
    data = pd.DataFrame(records)
    data.to_csv(OUT / "panel.csv", index=False)
    summary = (
        data.groupby(["period", "method"], sort=True)
        .agg(
            trajectories=("delta_aud", "size"),
            passive_aud=("passive_aud", "mean"),
            marked_aud=("marked_aud", "mean"),
            delta_aud=("delta_aud", "mean"),
            delta_min_aud=("delta_aud", "min"),
            delta_max_aud=("delta_aud", "max"),
            battery_trade_aud=("battery_trade_aud", "mean"),
            curtail_effect_aud=("curtail_effect_aud", "mean"),
            activation_aud=("activation_aud", "mean"),
            capacity_aud=("capacity_aud", "mean"),
            wear_aud=("wear_aud", "mean"),
            terminal_aud=("terminal_aud", "mean"),
            curtail_total_mwh=("curtail_total_mwh", "mean"),
            curtail_headroom_mwh=("curtail_headroom_mwh", "mean"),
            curtail_extra_mwh=("curtail_extra_mwh", "mean"),
            extra_curtail_value_aud=("extra_curtail_value_aud", "mean"),
            throughput_mwh=("throughput_mwh", "mean"),
            equivalent_full_cycles=("equivalent_full_cycles", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "summary.csv", index=False)

    # Block-1 waterfall for the exact path highlighted in the V6 review.
    block1_joint = data[(data.period == "calendar_01_2026_10")
                        & (data.method == "joint") & (data.path == 1701)].iloc[0]
    waterfall = [
        dict(component="passive_solar", aud=block1_joint.passive_aud),
        dict(component="battery_trade", aud=block1_joint.battery_trade_aud),
        dict(component="curtailment", aud=block1_joint.curtail_effect_aud),
        dict(component="reserve_activation", aud=block1_joint.activation_aud),
        dict(component="reserve_capacity", aud=block1_joint.capacity_aud),
        dict(component="wear", aud=block1_joint.wear_aud),
        dict(component="terminal", aud=block1_joint.terminal_aud),
        dict(component="marked_value", aud=block1_joint.marked_aud),
    ]
    pd.DataFrame(waterfall).to_csv(OUT / "waterfall_block1_joint_1701.csv", index=False)

    # Curtailment summary (already in summary; separate for report convenience).
    curtail_cols = ["period", "method", "curtail_total_mwh", "curtail_headroom_mwh",
                    "curtail_extra_mwh", "curtail_passive_mwh", "extra_curtail_value_aud",
                    "curtail_headroom_effect_aud", "curtail_extra_effect_aud"]
    data[curtail_cols].to_csv(OUT / "curtailment_panel.csv", index=False)

    # Block-1 forecast diagnostic: issued origin price/solar vs realized.
    with np.load(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz") as z:
        points = z["points"]
    fc_price = points[:, 0, 0]
    fc_solar = points[:, 0, 2]
    forecast_rows = []
    for item in specs:
        if item["period"] != "calendar_01_2026_10":
            continue
        frame, _ = load_market(item["market"])
        trajectory = pd.read_csv(ROOT / item["trajectory"])
        p = frame.RRP.to_numpy(float)
        z = frame.solar_mw.to_numpy(float)
        c = trajectory.charge_mw.to_numpy(float)
        d = trajectory.discharge_mw.to_numpy(float)
        r = trajectory.enabled_reserve_mw.to_numpy(float)
        actual = trajectory.curtailed_mw.to_numpy(float)
        curtailment_split(p, z, actual, c, d, r,
                          planned_fraction=trajectory.curtail_fraction.to_numpy(float))
        extra = np.maximum(actual - np.maximum(z + d - c + r - 15.0, 0.0), 0.0)
        neg = fc_price < 0
        forecast_rows.append(dict(
            period=item["period"], method=item["method"], seed=item["seed"], path=item["path"],
            price_bias_aud_mwh=float(np.mean(fc_price - p)),
            price_mae_aud_mwh=float(np.mean(np.abs(fc_price - p))),
            price_rmse_aud_mwh=float(np.sqrt(np.mean((fc_price - p) ** 2))),
            solar_bias_mw=float(np.mean(fc_solar - z)),
            solar_mae_mw=float(np.mean(np.abs(fc_solar - z))),
            solar_rmse_mw=float(np.sqrt(np.mean((fc_solar - z) ** 2))),
            extra_mwh_forecast_negative=float(extra[neg].sum() * DT),
            extra_value_forecast_negative_aud=float(np.sum(p[neg] * extra[neg] * DT)),
            extra_mwh_forecast_nonnegative=float(extra[~neg].sum() * DT),
            extra_value_forecast_nonnegative_aud=float(np.sum(p[~neg] * extra[~neg] * DT)),
            battery_trade_forecast_negative_aud=float(np.sum(p[neg] * (d[neg] - c[neg]) * DT)),
            intervals_forecast_negative=int(neg.sum()),
        ))
    forecast = pd.DataFrame(forecast_rows)
    forecast.to_csv(OUT / "forecast_diagnostic.csv", index=False)

    # Accounting-only wear sensitivity on fixed trajectories.
    wear_rows = []
    for row in data.itertuples(index=False):
        record = row._asdict()
        for item in wear_sensitivity(record, WEAR_RATES):
            wear_rows.append(dict(period=row.period, method=row.method, seed=row.seed,
                                  path=row.path, **item))
    wear = pd.DataFrame(wear_rows)
    wear.to_csv(OUT / "wear_sensitivity.csv", index=False)
    wear.groupby(["period", "method", "wear_rate_aud_mwh"], sort=True)[
        ["marked_aud", "delta_vs_passive_aud"]
    ].mean().reset_index().to_csv(OUT / "wear_summary.csv", index=False)

    pd.DataFrame(validation).to_csv(OUT / "control_validation.csv", index=False)
    assert all(v["passed"] for v in validation), "Strict control validation failed"
    summary_json = dict(
        status="posthoc_audit_complete",
        protocol=spec["protocol"],
        panel_trajectories=len(data),
        periods=sorted(data.period.unique().tolist()),
        block1_joint_path_1701={
            "passive_aud": float(block1_joint.passive_aud),
            "marked_aud": float(block1_joint.marked_aud),
            "delta_aud": float(block1_joint.delta_aud),
            "battery_trade_aud": float(block1_joint.battery_trade_aud),
            "curtail_effect_aud": float(block1_joint.curtail_effect_aud),
            "activation_aud": float(block1_joint.activation_aud),
            "capacity_aud": float(block1_joint.capacity_aud),
            "wear_aud": float(block1_joint.wear_aud),
            "terminal_aud": float(block1_joint.terminal_aud),
            "curtail_total_mwh": float(block1_joint.curtail_total_mwh),
            "curtail_headroom_mwh": float(block1_joint.curtail_headroom_mwh),
            "curtail_extra_mwh": float(block1_joint.curtail_extra_mwh),
            "extra_curtail_value_aud": float(block1_joint.extra_curtail_value_aud),
            "equivalent_full_cycles": float(block1_joint.equivalent_full_cycles),
        },
        block1_method_deltas=data[data.period == "calendar_01_2026_10"].groupby("method").delta_aud.mean().to_dict(),
        periods_with_negative_mean_delta=sorted(
            data.groupby("period").delta_aud.mean().loc[lambda x: x < 0].index.tolist()
        ),
        forecast_diagnostic=forecast.groupby("method")[
            ["price_mae_aud_mwh", "price_rmse_aud_mwh", "solar_mae_mw",
             "extra_mwh_forecast_negative", "extra_value_forecast_negative_aud"]
        ].mean().to_dict("index"),
        wear_sensitivity_rate_1_50_aud_mwh=WEAR_RATES,
        validation_all_passed=bool(all(v["passed"] for v in validation)),
        limitations=[
            "post-outcome audit; not a new policy or independent market test",
            "passive solar is a benchmark, not a deployable strategy",
            "extra curtailment value is not guaranteed recoverable profit",
            "wear sensitivity changes accounting only; actions are fixed",
            "overlapping July periods are not independent market weeks",
            "one market week cannot identify a general forecast failure mechanism",
            "no August 2025 data were acquired",
        ],
    )
    write(OUT / "summary.json", summary_json)
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    panel()
