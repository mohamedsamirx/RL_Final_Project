"""Describe every locked reserve-validation cell without selecting a winner."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/reserve_validation"
LABELS = {
    "energy_only": "Energy only",
    "joint_nominal": "Original joint",
    "q_persistence": "Reserve persistence",
    "fixed_mark": "Energy-first filter",
}
COLORS = {
    "energy_only": "#777777",
    "joint_nominal": "#0072B2",
    "q_persistence": "#D55E00",
    "fixed_mark": "#009E73",
}


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def main():
    assert json.loads((OUT / "verification.json").read_text())["status"] == "passed"
    c = json.loads((OUT / "run_spec.json").read_text())["config"]
    eligibility = json.loads((OUT / "eligibility.json").read_text())
    entries = {w["window"]: w for w in eligibility["windows"]}
    metrics = pd.read_csv(OUT / "metrics.csv")
    cells, planned, requests = [], [], []
    for w in c["windows"]:
        name = w["name"]
        if entries[name]["status"] != "eligible":
            for method in c["methods"]:
                for case in ["none", *[f"iid_{s}" for s in c["activation_seeds"]]]:
                    planned.append(
                        dict(
                            window=name,
                            method=method,
                            case=case,
                            status="data_unavailable",
                            actual_executed_intervals=0,
                        )
                    )
            continue
        paths = pd.read_csv(OUT / name / "activation_paths.csv")
        block = metrics[metrics.window == name]
        for method in c["methods"]:
            for case in ["none", *[f"iid_{s}" for s in c["activation_seeds"]]]:
                alias = method == "energy_only" and case != "none"
                source = "none" if alias else case
                row = (
                    block[(block.method == method) & (block.case == source)]
                    .iloc[0]
                    .to_dict()
                )
                row.update(
                    case=case,
                    execution_is_alias=alias,
                    physical_source_case=source,
                    actual_executed_intervals=0 if alias else 2016,
                    requested_full_intervals=int(paths[case].sum()),
                )
                if alias:
                    row["unique_new_solves"] = 0
                cells.append(row)
                planned.append(
                    dict(
                        window=name,
                        method=method,
                        case=case,
                        status="alias" if alias else "executed",
                        actual_executed_intervals=row["actual_executed_intervals"],
                    )
                )
        for case in paths.columns[1:]:
            requests.append(
                dict(window=name, case=case, full_requests=int(paths[case].sum()))
            )
    cells = pd.DataFrame(cells)
    pd.DataFrame(planned).to_csv(OUT / "planned_cells.csv", index=False)
    pd.DataFrame(requests).to_csv(OUT / "request_counts.csv", index=False)
    cells.to_csv(OUT / "all_cells.csv", index=False)
    windows = [
        w["name"] for w in c["windows"] if entries[w["name"]]["status"] == "eligible"
    ]
    forecast_errors = []
    for window in windows:
        frame = pd.read_csv(ROOT / "data/expanded" / window / "market.csv")
        with np.load(OUT / window / "forecast_model.npz") as model:
            points = model["points"]
            previous = model["previous_q"]
        truth_current = frame.RAISE6SECRRP.iloc[6048:].to_numpy()
        n = len(truth_current) - c["horizon"] + 1
        future = frame.RAISE6SECRRP.to_numpy()[
            6048 + np.arange(n)[:, None] + np.arange(c["horizon"])
        ]
        for name, prediction in [
            ("original", points[:, :, 1]),
            ("persistence", np.repeat(previous[:, None], c["horizon"], axis=1)),
        ]:
            forecast_errors.append(
                dict(
                    window=window,
                    forecast=name,
                    current_mse=float(
                        np.square(prediction[:, 0] - truth_current).mean()
                    ),
                    current_mae=float(np.abs(prediction[:, 0] - truth_current).mean()),
                    horizon_mse_complete_origins=float(
                        np.square(prediction[:n] - future).mean()
                    ),
                    complete_origins=n,
                )
            )
    pd.DataFrame(forecast_errors).to_csv(
        OUT / "forecast_error_diagnostic.csv", index=False
    )
    (OUT / "forecast_error_diagnostic_scope.json").write_text(
        json.dumps(
            dict(
                scope="Post-outcome descriptive diagnostic, no refit, selector or new method",
                current_origin_count=2016,
                full_horizon_origin_count=1945,
                horizon=72,
                channel="Reserve price only; energy and solar forecasts are shared",
            ),
            indent=2,
        )
        + "\n"
    )
    contrasts = []
    for window in windows:
        block = cells[cells.window == window].set_index(["method", "case"])
        for baseline in ["joint_nominal", "energy_only", "fixed_mark"]:
            for case in ["none", *[f"iid_{s}" for s in c["activation_seeds"]]]:
                p, b = block.loc[("q_persistence", case)], block.loc[(baseline, case)]
                contrasts.append(
                    dict(
                        window=window,
                        baseline=baseline,
                        case=case,
                        delta_value_aud=p.net_value_aud - b.net_value_aud,
                        delta_worst_daily_incremental_aud=p.worst_daily_incremental_aud
                        - b.worst_daily_incremental_aud,
                        delta_daily_cvar_loss_75_aud=p.daily_cvar_loss_75_aud
                        - b.daily_cvar_loss_75_aud,
                    )
                )
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    iid = (
        contrasts[contrasts.case != "none"]
        .groupby(["window", "baseline"], sort=False)
        .mean(numeric_only=True)
        .reset_index()
    )
    iid.to_csv(OUT / "iid_window_contrasts.csv", index=False)
    aggregates = []
    for baseline in ["joint_nominal", "energy_only", "fixed_mark"]:
        values = iid[iid.baseline == baseline].delta_value_aud.to_numpy()
        aggregates.append(
            dict(
                baseline=baseline,
                window_count=len(values),
                mean_weekly_delta_aud=float(values.mean()),
                median_weekly_delta_aud=float(np.median(values)),
                minimum_weekly_delta_aud=float(values.min()),
                maximum_weekly_delta_aud=float(values.max()),
                positive_windows=int((values > 0).sum()),
                total_weekly_mean_delta_aud=float(values.sum()),
            )
        )
    summary = dict(
        primary_baseline="joint_nominal",
        case="mean over 3 matched IID paths within each week",
        planned_windows=4,
        evaluated_windows=len(windows),
        source_unavailable_windows=4 - len(windows),
        aggregation="Equal weight to each eligible week; seeds do not add independent market weeks",
        comparisons=aggregates,
        conclusion_scope="Descriptive disjoint historical validation; no universal winner or learned improvement",
    )
    (OUT / "primary_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    effects = []
    for window in windows:
        block = cells[cells.window == window].set_index(["method", "case"])
        for method in c["methods"]:
            for seed in c["activation_seeds"]:
                case = f"iid_{seed}"
                effects.append(
                    dict(
                        window=window,
                        method=method,
                        case=case,
                        delta_value_vs_none_aud=block.loc[(method, case)].net_value_aud
                        - block.loc[(method, "none")].net_value_aud,
                    )
                )
    pd.DataFrame(effects).to_csv(OUT / "activation_effects.csv", index=False)
    means = (
        cells[cells.case != "none"]
        .groupby(["window", "method"])
        .mean(numeric_only=True)
        .reset_index()
    )
    means.to_csv(OUT / "iid_method_means.csv", index=False)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(1, len(windows), figsize=(10, 3.5), layout="constrained")
    for ax, window in zip(np.atleast_1d(axs), windows, strict=True):
        block = iid[iid.window == window].set_index("baseline")
        largest = float(block.delta_value_aud.abs().max())
        for i, baseline in enumerate(["joint_nominal", "energy_only", "fixed_mark"]):
            value = block.loc[baseline, "delta_value_aud"]
            ax.barh(i, value, color=COLORS[baseline])
            inside = value < 0 and abs(value) > 0.15 * largest
            ax.annotate(
                f"{value:+,.2f}",
                (value / 2 if inside else value, i),
                xytext=(0 if inside else (4 if value >= 0 else -4), 0),
                textcoords="offset points",
                ha="center" if inside else ("left" if value >= 0 else "right"),
                color="white" if inside else "black",
                va="center",
                fontsize=8,
            )
        ax.axvline(0, color="black", lw=0.7)
        vals = block.delta_value_aud.to_numpy()
        pad = max(float(np.ptp(np.r_[vals, 0])) * 0.4, 20)
        ax.set_xlim(min(vals.min(), 0) - pad, max(vals.max(), 0) + pad)
        ax.set_yticks(
            range(3),
            [LABELS[m] for m in ["joint_nominal", "energy_only", "fixed_mark"]],
        )
        ax.set_title(window.removeprefix("reserve_validation_").replace("_", "-"))
        ax.set_xlabel("Persistence minus baseline (AUD)")
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.suptitle(
        "Locked disjoint-date evaluation: mean of 3 matched synthetic request paths\nSeptember unavailable; these are 3 market weeks, not 9 independent weeks",
        fontsize=10,
    )
    save(fig, "primary_contrasts")
    fig, axs = plt.subplots(1, len(windows), figsize=(10, 3.3), layout="constrained")
    for ax, window in zip(np.atleast_1d(axs), windows, strict=True):
        sub = cells[cells.window == window].set_index(["method", "case"])
        for k, method in enumerate(c["methods"]):
            value = float(
                means[
                    (means.window == window) & (means.method == method)
                ].net_value_aud.iloc[0]
            )
            ax.scatter(k, value, color=COLORS[method], s=35)
            ax.scatter(
                k,
                float(sub.loc[(method, "none")].net_value_aud),
                color=COLORS[method],
                marker="x",
                s=35,
            )
        ax.set_xticks(range(4), ["Energy", "Joint", "Persist.", "Filter"])
        ax.set_title(window.removeprefix("reserve_validation_").replace("_", "-"))
        ax.set_ylabel("Marked weekly value (AUD)")
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(style="plain", axis="y", useOffset=False)
    fig.suptitle(
        "Filled circles: IID mean; crosses: zero requests\nSame battery, accounting and energy/solar forecasts",
        fontsize=10,
    )
    save(fig, "method_values")
    fig, axs = plt.subplots(
        3, len(windows), figsize=(10, 6.5), layout="constrained", sharex=True
    )
    for column, window in enumerate(windows):
        f = pd.read_csv(ROOT / "data/expanded" / window / "market.csv").iloc[6048:]
        for row, (field, label) in enumerate(
            [
                ("RRP", "Energy (AUD/MWh)"),
                ("RAISE6SECRRP", "R6 price (AUD/(MW h))"),
                ("solar_mw", "Scaled solar (MW)"),
            ]
        ):
            ax = axs[row, column]
            ax.plot(
                np.arange(len(f)) / 288,
                f[field],
                lw=0.65,
                color=["#0072B2", "#D55E00", "#009E73"][row],
            )
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if column == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(
                    window.removeprefix("reserve_validation_").replace("_", "-")
                )
            if row == 2:
                ax.set_xlabel("Days from test start (NEM UTC+10)")
    fig.suptitle("All modeled market signals on the fixed test weeks", fontsize=10)
    save(fig, "input_signals")
    fig, axs = plt.subplots(
        len(windows), 1, figsize=(9, 4.8), layout="constrained", sharex=True
    )
    for ax, window in zip(np.atleast_1d(axs), windows, strict=True):
        paths = pd.read_csv(OUT / window / "activation_paths.csv")
        for i, seed in enumerate(c["activation_seeds"]):
            ix = np.flatnonzero(paths[f"iid_{seed}"].to_numpy())
            ax.scatter(ix / 288, np.full(len(ix), i), marker="|", s=80, color="#0072B2")
        ax.set_yticks(range(3), [str(s) for s in c["activation_seeds"]])
        ax.set_ylabel("Seed")
        ax.set_title(window.removeprefix("reserve_validation_").replace("_", "-"))
        ax.set_ylim(-0.6, 2.6)
    np.atleast_1d(axs)[-1].set_xlabel(
        "Days from test start; each mark is a full five-minute request"
    )
    fig.suptitle(
        "Synthetic requests shared by all methods; engineering rate 1/96", fontsize=10
    )
    save(fig, "activation_paths")
    print(json.dumps(summary, indent=2))
    print(iid.to_string(index=False))


if __name__ == "__main__":
    main()
