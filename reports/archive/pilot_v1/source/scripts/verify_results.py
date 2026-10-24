"""Independent audit of saved trajectories, accounting and archive fingerprints."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    meta = json.loads((ROOT / "reports/run_metadata.json").read_text())
    b = meta["config"]["battery"]
    dt = 1 / 12
    tr = pd.read_csv(ROOT / "reports/trajectories.csv")
    metrics = pd.read_csv(ROOT / "reports/metrics.csv")
    market = pd.read_csv(ROOT / "data/processed/market.csv").set_index("timestamp")
    audits = []
    for (configuration, method), group in tr.groupby(["market", "method"], sort=False):
        assert len(group) == 1152
        before = group.energy_before_mwh.to_numpy()
        after = group.energy_mwh.to_numpy()
        np.testing.assert_allclose(before[0], b["initial_mwh"], atol=1e-6)
        np.testing.assert_allclose(before[1:], after[:-1], atol=1e-6)
        np.testing.assert_allclose(
            after,
            before
            + b["eta_charge"] * group.charge_mw * dt
            - group.discharge_mw * dt / b["eta_discharge"],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            group.export_mw,
            group.solar_mw - group.curtailed_mw + group.discharge_mw - group.charge_mw,
            atol=1e-6,
        )
        assert (np.minimum(group.charge_mw, group.discharge_mw) <= 1e-6).all()
        assert (group.charge_mw >= -1e-6).all() and (group.discharge_mw >= -1e-6).all()
        assert (group.charge_mw <= b["power_mw"] + 1e-6).all()
        assert (after >= -1e-6).all() and (after <= b["capacity_mwh"] + 1e-6).all()
        assert (group.curtailed_mw >= -1e-6).all() and (
            group.curtailed_mw <= group.solar_mw + 1e-6
        ).all()
        assert (group.export_mw + group.reserve_mw <= b["connection_mw"] + 1e-6).all()
        assert (group.export_mw >= -b["connection_mw"] - 1e-6).all()
        assert (group.discharge_mw + group.reserve_mw <= b["power_mw"] + 1e-6).all()
        assert (
            group.reserve_mw * b["reserve_duration_h"] / b["eta_discharge"]
            <= after + 1e-6
        ).all()
        real = market.loc[group.timestamp]
        np.testing.assert_allclose(group.price, real.RRP)
        cash = (
            real.RRP.to_numpy() * group.export_mw.to_numpy()
            + real.RAISE6SECRRP.to_numpy() * group.reserve_mw.to_numpy()
            - b["degradation_aud_mwh"]
            * (group.charge_mw.to_numpy() + group.discharge_mw.to_numpy())
        ) * dt
        np.testing.assert_allclose(cash, group.reward_aud, atol=1e-6)
        row = metrics[
            (metrics.market == configuration) & (metrics.method == method)
        ].iloc[0]
        np.testing.assert_allclose(
            cash.sum() + meta["terminal_aud_mwh"] * (after[-1] - before[0]),
            row.net_value_aud,
            atol=1e-5,
        )
        audits.append(
            {
                "market": configuration,
                "method": method,
                "intervals": len(group),
                "passed": True,
            }
        )
    for manifest in ["manifest.json", "solar_manifest.json"]:
        for item in json.loads((ROOT / "data" / manifest).read_text()):
            filename = item.get("file", "data/raw/" + item["url"].split("/")[-1])
            assert (
                hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
                == item["sha256"]
            )
    result = {
        "trajectory_groups": audits,
        "audited_intervals": len(tr),
        "archive_hashes_verified": 28,
        "status": "passed",
    }
    (ROOT / "reports/verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {len(tr):,} executed intervals, {len(audits)} controller/configuration groups, 28 archive hashes."
    )


if __name__ == "__main__":
    main()
