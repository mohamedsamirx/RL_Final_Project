"""Independent arithmetic verification of the economic-consistency audit."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/economic_consistency"
DT = 1.0 / 12.0
TOL = 1e-7


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, message, atol=TOL, rtol=0.0):
    if not np.allclose(np.asarray(a, float), np.asarray(b, float), atol=atol, rtol=rtol,
                       equal_nan=False):
        raise AssertionError(message)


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


def verify_sources():
    spec = json.loads((OUT / "spec.json").read_text())
    lock = json.loads((OUT / "execution_lock.json").read_text())
    assert digest(OUT / "spec.json") == lock["spec_sha256"]
    for path, expected in spec["sources"].items():
        assert (ROOT / path).is_file(), path
        assert digest(ROOT / path) == expected, path
    return spec


def reconstruct(row):
    market = pd.read_csv(ROOT / row.market)
    test = market.iloc[6048:].reset_index(drop=True)
    trajectory = pd.read_csv(ROOT / row.trajectory)
    assert len(test) == len(trajectory) == 2016
    p = test.RRP.to_numpy(float)
    z = test.solar_mw.to_numpy(float)
    c = trajectory.charge_mw.to_numpy(float)
    d = trajectory.discharge_mw.to_numpy(float)
    curtailed = trajectory.curtailed_mw.to_numpy(float)
    if row.schema == "joint":
        reserve = trajectory.enabled_reserve_mw.to_numpy(float)
        activation = trajectory.activation_energy_cash_aud.to_numpy(float)
        capacity = trajectory.capacity_cash_aud.to_numpy(float)
        base_cash = trajectory.base_energy_cash_aud.to_numpy(float)
        export = trajectory.base_export_mw.to_numpy(float)
        wear = trajectory.degradation_aud.to_numpy(float)
        throughput = (c + d) * DT + trajectory.activation_energy_mwh.to_numpy(float)
        mark = period_mark(row.period, market)
        reward = trajectory.reward_aud.to_numpy(float)
        passive = float(np.sum(p * np.minimum(z, 15.0) * DT))
        terminal = mark * (trajectory.energy_mwh.iloc[-1] - trajectory.energy_before_mwh.iloc[0])
        marked = float(reward.sum() + terminal)
        battery = float(np.sum(p * (d - c) * DT))
        passive_curt = np.maximum(z - 15.0, 0.0)
        head = np.maximum(z + d - c + reserve - 15.0, 0.0)
        extra = np.maximum(curtailed - head, 0.0)
        curtail = float(np.sum(p * (passive_curt - curtailed) * DT))
        delta = marked - passive
        expected = battery + curtail + float(activation.sum()) + float(capacity.sum()) - float(wear.sum()) + terminal
        close(expected, delta, "joint waterfall")
    else:
        reserve = trajectory.reserve_mw.to_numpy(float)
        capacity = trajectory.reserve_revenue_aud.to_numpy(float)
        base_cash = trajectory.energy_revenue_aud.to_numpy(float)
        export = trajectory.export_mw.to_numpy(float)
        wear = trajectory.degradation_aud.to_numpy(float)
        throughput = (c + d) * DT
        mark = period_mark(row.period, market)
        reward = trajectory.reward_aud.to_numpy(float)
        passive = float(np.sum(p * np.minimum(z, 15.0) * DT))
        terminal = mark * (trajectory.energy_mwh.iloc[-1] - trajectory.energy_before_mwh.iloc[0])
        marked = float(reward.sum() + terminal)
        battery = float(np.sum(p * (d - c) * DT))
        passive_curt = np.maximum(z - 15.0, 0.0)
        head = np.maximum(z + d - c + reserve - 15.0, 0.0)
        extra = np.maximum(curtailed - head, 0.0)
        curtail = float(np.sum(p * (passive_curt - curtailed) * DT))
        delta = marked - passive
        expected = battery + curtail + float(capacity.sum()) - float(wear.sum()) + terminal
        close(expected, delta, "seasonal waterfall")
    close(export, z - curtailed + d - c, "export balance")
    close(base_cash, p * export * DT, "energy cash")
    close(reward, base_cash + (capacity if row.schema == "seasonal" else
           capacity + activation) - wear, "reward ledger")
    return dict(passive=passive, marked=marked, delta=delta, battery=battery,
                curtail=curtail, terminal=terminal,
                head=float(head.sum() * DT), extra=float(extra.sum() * DT),
                total_curtail=float(curtailed.sum() * DT),
                extra_value=float(np.sum(p * extra * DT)),
                activation=float(activation.sum()) if row.schema == "joint" else 0.0,
                capacity=float(capacity.sum()), wear=float(-wear.sum()),
                throughput=float(throughput.sum()))


def main():
    spec = verify_sources()
    panel = read(OUT / "panel.csv")
    max_errors = dict(passive=0.0, marked=0.0, delta=0.0, curtail=0.0, extra=0.0,
                      wear=0.0, throughput=0.0)
    for row in panel.itertuples(index=False):
        rec = reconstruct(row)
        for key in ("passive", "marked", "delta", "curtail", "wear", "throughput"):
            map_key = {"passive": "passive_aud", "marked": "marked_aud",
                       "delta": "delta_aud", "curtail": "curtail_effect_aud",
                       "wear": "wear_aud", "throughput": "throughput_mwh"}[key]
            close(getattr(row, map_key), rec[key], f"panel {key} {row.period}/{row.method}")
            max_errors[key] = max(max_errors[key], abs(float(getattr(row, map_key)) - rec[key]))
        close(row.curtail_headroom_mwh, rec["head"], "headroom")
        close(row.curtail_extra_mwh, rec["extra"], "extra")
        close(row.extra_curtail_value_aud, rec["extra_value"], "extra value")
        close(row.curtail_total_mwh, rec["total_curtail"], "total curtail")
        close(row.reconciliation_aud, 0.0, "reconciliation", atol=1e-6)

    # Cross-check expanded seasonal rows against the original study's metrics.
    expanded_metrics = pd.read_csv(ROOT / "reports/expanded/metrics.csv")
    expanded_checks = 0
    for row in panel[panel.period.str.startswith("expanded_2026_")].itertuples(index=False):
        window = row.period.removeprefix("expanded_2026_")
        source = expanded_metrics[(expanded_metrics.window == window)
                                  & (expanded_metrics.method == row.method)]
        assert len(source) == 1, (window, row.method)
        source = source.iloc[0]
        close(row.marked_aud, source.net_value_aud, "expanded marked value")
        close(row.passive_aud, source.passive_solar_value_aud, "expanded passive value")
        close(row.delta_aud, source.incremental_battery_value_aud, "expanded incremental value")
        expanded_checks += 1

    # Forecast diagnostic for block 1.
    with np.load(ROOT / "reports/mechanism_replication/calendar_01/forecast.npz") as z:
        points = z["points"]
    forecast = read(OUT / "forecast_diagnostic.csv")
    max_forecast_error = 0.0
    for row in forecast.itertuples(index=False):
        market = pd.read_csv(ROOT / "reports/mechanism_replication/calendar_01/market.csv").iloc[6048:].reset_index(drop=True)
        trajectory = pd.read_csv(ROOT / row.trajectory) if hasattr(row, "trajectory") else None
        # The panel row supplies seed/path; reconstruct from panel.
        prow = panel[(panel.period == "calendar_01_2026_10") & (panel.method == row.method)
                     & (panel.seed == row.seed) & (panel.path == row.path)].iloc[0]
        trajectory = pd.read_csv(ROOT / prow.trajectory)
        p = market.RRP.to_numpy(float)
        solar = market.solar_mw.to_numpy(float)
        c = trajectory.charge_mw.to_numpy(float)
        d = trajectory.discharge_mw.to_numpy(float)
        r = trajectory.enabled_reserve_mw.to_numpy(float)
        act = trajectory.curtailed_mw.to_numpy(float)
        head = np.maximum(solar + d - c + r - 15.0, 0.0)
        extra = np.maximum(act - head, 0.0)
        neg = points[:, 0, 0] < 0
        expected = dict(
            price_mae_aud_mwh=float(np.mean(np.abs(points[:, 0, 0] - p))),
            price_rmse_aud_mwh=float(np.sqrt(np.mean((points[:, 0, 0] - p) ** 2))),
            solar_mae_mw=float(np.mean(np.abs(points[:, 0, 2] - solar))),
            solar_rmse_mw=float(np.sqrt(np.mean((points[:, 0, 2] - solar) ** 2))),
            extra_mwh_forecast_negative=float(extra[neg].sum() * DT),
            extra_value_forecast_negative_aud=float(np.sum(p[neg] * extra[neg] * DT)),
        )
        for key, value in expected.items():
            close(getattr(row, key), value, f"forecast {key}")
            max_forecast_error = max(max_forecast_error, abs(float(getattr(row, key)) - value))

    # Wear sensitivity: rate 1 must equal the saved marked value.
    wear = read(OUT / "wear_sensitivity.csv")
    wear_error = 0.0
    for row in wear.itertuples(index=False):
        prow = panel[(panel.period == row.period) & (panel.method == row.method)
                     & (panel.seed == row.seed) & (panel.path == row.path)].iloc[0]
        expected = prow.marked_aud + (1.0 - row.wear_rate_aud_mwh) * prow.throughput_mwh
        close(row.marked_aud, expected, "wear sensitivity")
        wear_error = max(wear_error, abs(float(row.marked_aud) - expected))

    summary = json.loads((OUT / "summary.json").read_text())
    b1 = panel[(panel.period == "calendar_01_2026_10") & (panel.method == "joint")
               & (panel.path == 1701)].iloc[0]
    close(summary["block1_joint_path_1701"]["passive_aud"], b1.passive_aud, "summary passive")
    close(summary["block1_joint_path_1701"]["marked_aud"], b1.marked_aud, "summary marked")
    close(summary["block1_joint_path_1701"]["delta_aud"], b1.delta_aud, "summary delta")
    assert summary["validation_all_passed"]
    assert all(read(OUT / "control_validation.csv").passed)
    result = dict(
        status="passed",
        panel_trajectories=len(panel),
        periods=sorted(panel.period.unique().tolist()),
        source_hashes_checked=len(spec["sources"]),
        max_panel_errors=max_errors,
        max_forecast_error=max_forecast_error,
        max_wear_error=wear_error,
        expanded_metric_checks=expanded_checks,
        checks=[
            "frozen_source_hashes",
            "passive_reference",
            "joint_and_seasonal_waterfalls",
            "curtailment_headroom_extra_split",
            "export_energy_cash_reward_ledgers",
            "block1_forecast_diagnostic",
            "wear_sensitivity_rate_one_identity",
            "summary_headline_values",
            "strict_control_validation",
        ],
        limitations=[
            "post-outcome arithmetic audit only",
            "passive solar is a benchmark, not a deployable policy",
            "extra curtailment value is not guaranteed recoverable profit",
            "fixed-action wear sensitivity is not reoptimization",
            "no August 2025 data",
        ],
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
