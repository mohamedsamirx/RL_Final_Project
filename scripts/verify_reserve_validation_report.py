"""Check reported paired comparisons directly against audited canonical metrics."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/reserve_validation"


def read(name):
    return pd.read_csv(OUT / name, float_precision="round_trip")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-7)


def main():
    audit = json.loads((OUT / "verification.json").read_text())
    assert audit["status"] == "passed"
    metrics = read("metrics.csv").set_index(["window", "method", "case"])
    cells = read("all_cells.csv")
    planned = read("planned_cells.csv")
    assert len(cells) == 48 and len(planned) == 64
    assert planned.status.value_counts().to_dict() == dict(
        executed=39, data_unavailable=16, alias=9
    )
    assert int(cells.actual_executed_intervals.sum()) == 78624
    assert int(cells.execution_is_alias.sum()) == 9
    lookup = {}
    for row in cells.to_dict("records"):
        key = (row["window"], row["method"], row["case"])
        assert key not in lookup
        canonical = metrics.loc[
            (row["window"], row["method"], row["physical_source_case"])
        ]
        assert row["execution_is_alias"] == (
            row["method"] == "energy_only" and row["case"] != "none"
        )
        assert row["actual_executed_intervals"] == (
            0 if row["execution_is_alias"] else 2016
        )
        for field in [
            "net_value_aud",
            "cash_aud",
            "inventory_mark_aud",
            "capacity_cash_aud",
            "activation_mwh",
            "worst_daily_incremental_aud",
            "daily_cvar_loss_75_aud",
        ]:
            close(row[field], canonical[field])
        lookup[key] = row
    contrasts = read("contrasts.csv")
    assert len(contrasts) == 36
    for row in contrasts.itertuples():
        p = lookup[(row.window, "q_persistence", row.case)]
        b = lookup[(row.window, row.baseline, row.case)]
        for output, source in [
            ("delta_value_aud", "net_value_aud"),
            ("delta_worst_daily_incremental_aud", "worst_daily_incremental_aud"),
            ("delta_daily_cvar_loss_75_aud", "daily_cvar_loss_75_aud"),
        ]:
            close(getattr(row, output), p[source] - b[source])
    iid = read("iid_window_contrasts.csv")
    expected = (
        contrasts[contrasts.case != "none"]
        .groupby(["window", "baseline"])
        .mean(numeric_only=True)
    )
    for row in iid.itertuples():
        close(
            row.delta_value_aud,
            expected.loc[(row.window, row.baseline)].delta_value_aud,
        )
    summary = json.loads((OUT / "primary_summary.json").read_text())
    for comparison in summary["comparisons"]:
        x = iid[iid.baseline == comparison["baseline"]].delta_value_aud.to_numpy()
        assert comparison["window_count"] == len(x) == 3
        close(
            [
                comparison["mean_weekly_delta_aud"],
                comparison["median_weekly_delta_aud"],
                comparison["minimum_weekly_delta_aud"],
                comparison["maximum_weekly_delta_aud"],
                comparison["total_weekly_mean_delta_aud"],
            ],
            [x.mean(), np.median(x), x.min(), x.max(), x.sum()],
        )
        assert comparison["positive_windows"] == int((x > 0).sum())
    close(
        summary["comparisons"][0]["mean_weekly_delta_aud"],
        audit["primary_contrast"]["equal_window_mean"],
    )
    effects = read("activation_effects.csv")
    assert len(effects) == 36
    for row in effects.itertuples():
        close(
            row.delta_value_vs_none_aud,
            lookup[(row.window, row.method, row.case)]["net_value_aud"]
            - lookup[(row.window, row.method, "none")]["net_value_aud"],
        )
    errors = read("forecast_error_diagnostic.csv")
    assert len(errors) == 6
    for row in errors.itertuples():
        data = pd.read_csv(ROOT / "data/expanded" / row.window / "market.csv")
        z = np.load(OUT / row.window / "forecast_model.npz")
        y = data.RAISE6SECRRP.to_numpy()
        if row.forecast == "original":
            predicted = z["points"][:, :, 1]
        else:
            predicted = np.repeat(z["previous_q"][:, None], 72, axis=1)
        mse = np.mean((predicted[:, 0] - y[6048:]) ** 2)
        mae = np.mean(abs(predicted[:, 0] - y[6048:]))
        # Explicit origin loop independently checks the horizon boundary.
        h_errors = [
            np.square(predicted[i] - y[6048 + i : 6048 + i + 72]).mean()
            for i in range(1945)
        ]
        close(
            [row.current_mse, row.current_mae, row.horizon_mse_complete_origins],
            [mse, mae, np.mean(h_errors)],
        )
    result = dict(
        status="passed",
        logical_cells=48,
        planned_cells=64,
        paired_contrasts=36,
        iid_window_contrasts=9,
        activation_effects=36,
        forecast_diagnostic_rows=6,
        primary_mean_delta_aud=summary["comparisons"][0]["mean_weekly_delta_aud"],
    )
    (OUT / "report_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
