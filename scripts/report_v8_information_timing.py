"""Render the V8 information-timing audit into a publication-ready README."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v8_information_timing"


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    verification = json.loads((OUT / "report_verification.json").read_text())
    if verification["status"] != "passed":
        raise RuntimeError("V8 verification must pass before reporting")
    panel = pd.read_csv(OUT / "panel.csv", float_precision="round_trip")
    metrics = pd.read_csv(OUT / "forecast_metrics.csv", float_precision="round_trip")
    baseline = pd.read_csv(OUT / "baseline_panel.csv", float_precision="round_trip")

    panel["timestamp"] = pd.to_datetime(panel.timestamp)
    panel = panel.sort_values("timestamp").reset_index(drop=True)
    metrics = metrics.set_index("forecast").loc[
        ["persistence_r_rp", "ridge_r_rp", "aemo_r_rp"]
    ]
    baseline = baseline.set_index("measure")
    baseline = baseline.loc[["passive_solar", "joint_marked", "joint_zero_activation"]]

    rc = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "grid.alpha": 0.15,
        "grid.linestyle": ":",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
    plt.rcParams.update(rc)

    fig, ax = plt.subplots(figsize=(10.5, 4.3), constrained_layout=True)
    series = [
        ("Actual_RRP", panel.actual_r_rp, "#333333", 1.8),
        ("AEMO_P5MIN_forecast", panel.aemo_r_rp, "#0072B2", 1.5),
        ("Issued_ridge_forecast", panel.ridge_r_rp, "#CC79A7", 1.3),
        ("Persistence_forecast", panel.persistence_r_rp, "#999999", 1.2),
    ]
    for label, values, color, width in series:
        ax.plot(panel.timestamp, values, label=label, color=color, linewidth=width)
    ax.set_ylabel("NSW1 RRP (AUD/MWh)")
    ax.set_xlabel("Block1 day 2026-10-26 (Etc/GMT-10)")
    ax.legend(frameon=False, ncol=2)
    ax.set_title("Block1 day 2026-10-26: realized price, issued ridge forecast, AEMO P5MIN forecast", fontsize=10)
    save(fig, "forecast_comparison")

    metric_table = "\n".join(
        f"| {name} | {row.mae_aud_mwh:,.2f} | {row.rmse_aud_mwh:,.2f} | "
        f"{row.bias_aud_mwh:+,.2f} | {row.same_sign_count} |"
        for name, row in metrics.iterrows()
    )
    baseline_table = "\n".join(
        f"| {index} | {row.value_aud:,.0f} |"
        for index, row in baseline.iterrows()
    )

    readme = f"""# V8 information-timing audit

## Material Passport

Date: **2026-10-30**. Scope: **single-day** informational audit on the block1
fresh-week 2026-10-26. Inputs are the frozen **block1 market/forecast points**,
block1 `joint_1701_trajectory.csv`, and the **AEMO public P5MIN 5-minute
pre-dispatch** archive for the same day. Outside inputs are downloaded once and
stored in the local raw cache; no other market data is used and no block1 or
eight-block numerical result is changed.

## Answer

**On the block1 day 2026-10-26, our issued ridge forecast has MAE 39.54
AUD/MWh and RMSE 49.31 AUD/MWh, versus 7.01 and 12.81 AUD/MWh for the official
AEMO P5MIN forecast and 8.95 and 13.11 AUD/MWh for a persistence baseline.
Neither the AEMO issued forecast nor the persistence baseline has any
negative-price interval, and the realized price also has no negative interval.
This is a data-information quality gap, not a control design failure.**

| Forecast | MAE | RMSE | Bias | Same-sign count |
|---|---:|---:|---:|---:|
{metric_table}

The AEMO P5MIN forecast is a **published issued 5-minute baseline** from an
official pre-dispatch run. It is not a controller and it is not deployable
advice. The issued `forecast.npz` ridge path is our issued model path, not an
optimized trading rule.

![Forecast comparison](forecast_comparison.png)

## Baseline accounting

| Reference | Market value (AUD) |
|---|---:|
{baseline_table}

- `passive_solar` is the simple constrained reference already used in the V6 audit.
- `joint_marked` is the current joint MPC outcome used by the existing block1 study.
- `joint_zero_activation` is the same controller with the synthetic activation
  branch removed, i.e., no reserve activation energy, and it is not a separate
  deployable policy.

## Design

We used the **last published AEMO P5MIN run for each 5-minute market interval**,
where the official run time is the same as the interval start. The **AEMO
information baseline is not reconciled against a separate external availability
timestamp**; the audit reports informational quality only. We also use the
**block1 `forecast.npz` ridge path at lead 0** for the same market interval.

Persistence is the previous realized market price, and previous-day is the same
minute yesterday. Both are causal data baselines, not controllers.

The audit is *information-level* and not *policy-level*. We do not claim that
either forecast is ultimately optimal, deployable, or a controller.

## Verification and provenance

- Source hashes are frozen in `spec.json` and `execution_lock.json`.
- independent verification: `report_verification.json`
- The panel is built from `forecast.npz`, `market.csv`, and the AEMO P5 archive.
- The AEMO P5MIN forecast is a published 5-minute baseline; we do not verify
  publication-time real-time availability.

## Reproduction

```bash
PYTHONPATH=src:scripts python scripts/run_v8_information_timing.py
PYTHONPATH=src:scripts python scripts/verify_v8_information_timing.py
PYTHONPATH=src:scripts python scripts/report_v8_information_timing.py
PYTHONPATH=src:scripts pytest -q
```

## Boundary

- This is an information-level audit, not a policy result.
- The AEMO 5-minute P5MIN forecast is a public issued forecast, not a controller.
- The audit is a day-level diagnostic and does not inspect other calendar weeks.
- The result is not a selection or a promotion decision.

---
No block-1 numerical result and no eight-block replication output changed.
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps(dict(panel_rows=len(panel), report=OUT.name), indent=2))


if __name__ == "__main__":
    main()
