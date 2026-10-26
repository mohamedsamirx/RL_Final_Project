"""Separate accounting, chronology, bank and objective-equivalence audit."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from solar_bidding.fcas import solve_joint
from solar_bidding.model import Battery
from mechanism_core import solve_components

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mechanism"


def near(a, b):
    np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-9)


def main():
    spec = json.loads((OUT / "run_spec.json").read_text())
    assert json.loads((OUT / "COMPLETE.json").read_text())["runs"] == 24
    for path, digest in spec["fingerprints"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    config, protocol = spec["base_config"], spec["protocol"]
    battery = config["battery"]
    count, solver_count, gap_flags, comparisons = 0, 0, 0, []
    banks = json.loads((OUT / "bank_manifest.json").read_text())
    results, reserve_rows = [], []
    for entry in banks:
        path = ROOT / entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        bank = np.load(path)["paths"]
        assert hashlib.sha256(bank.tobytes()).hexdigest() == entry["array_sha256"]
        window = entry["window"]
        folder = OUT / window
        market = pd.read_csv(ROOT / "data/expanded" / window / "market.csv")
        start = (config["train_days"] + config["calibration_days"] + config["validation_days"]) * 288
        truth = market.iloc[start:start + len(bank)].reset_index(drop=True)
        assert bank.shape == tuple(entry["shape"])
        trace = pd.read_csv(folder / "shared_maturity.csv")
        assert len(trace) == len(bank) and (trace.latest_target_index < trace.decision_index).all()
        original_trace = pd.read_csv(ROOT / "reports/confirmatory" / window / "B_scenario_on_synthetic_stress_maturity.csv")
        pd.testing.assert_frame_equal(trace, original_trace)
        for variant in protocol["variants"]:
            for case in protocol["cases"]:
                key = f"{variant}_{case['mode']}_{case['activation']}"
                tr = pd.read_csv(folder / f"{key}_trajectory.csv")
                m = json.loads((folder / f"{key}_metrics.json").read_text())
                assert m["bank_array_sha256"] == entry["array_sha256"]
                assert len(tr) == len(bank)
                assert np.array_equal(tr.timestamp, truth.timestamp)
                assert np.isfinite(tr.select_dtypes(include="number")).all().all()
                near(tr.price, truth.RRP)
                near(tr.reserve_price, truth.RAISE6SECRRP)
                near(tr.solar_mw, truth.solar_mw)
                c, d, r = tr.charge_mw, tr.discharge_mw, tr.enabled_reserve_mw
                assert min(c.min(), d.min(), r.min()) >= -1e-6
                assert c.max() <= battery["power_mw"] + 1e-6
                assert (d + r).max() <= battery["power_mw"] + 1e-6
                assert np.minimum(c, d + r).max() < 1e-6
                assert r.max() <= (0 if case["mode"] == "off" else 4) + 1e-6
                near(tr.energy_before_mwh.iloc[0], 10)
                near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
                nominal = tr.energy_before_mwh + .95 * c / 12 - d / (12 * .95)
                assert nominal.max() <= 20 + 1e-6
                assert (nominal - r / (12 * .95)).min() >= -1e-6
                stamps = pd.to_datetime(tr.timestamp)
                minutes = stamps.dt.hour * 60 + stamps.dt.minute
                request = np.zeros(len(tr))
                if case["activation"] == "synthetic_stress":
                    request[minutes.isin([720, 725, 730])] = 1
                    request[minutes == 1080] = 57 / 300
                near(tr.activation_fraction, request)
                activation = r * request / 12
                near(tr.activation_energy_mwh, activation)
                near(tr.energy_mwh, nominal - activation / .95)
                assert tr.energy_mwh.min() >= -1e-6
                assert tr.curtailed_mw.min() >= -1e-6
                assert (tr.curtailed_mw - tr.solar_mw).max() <= 1e-6
                base_export = tr.solar_mw - tr.curtailed_mw + d - c
                near(tr.base_export_mw, base_export)
                near(tr.mean_export_mw, base_export + r * request)
                near(tr.peak_export_mw, base_export + r)
                assert base_export.min() >= -15 - 1e-6 and (base_export + r).max() <= 15 + 1e-6
                energy_cash = tr.price * base_export / 12
                activation_cash = tr.price * activation
                capacity = tr.reserve_price * r / 12
                wear = (c + d) / 12 + activation
                cash = energy_cash + activation_cash + capacity - wear
                for field, values in [("base_energy_cash_aud", energy_cash), ("activation_energy_cash_aud", activation_cash),
                                      ("capacity_cash_aud", capacity), ("degradation_aud", wear), ("reward_aud", cash)]:
                    near(tr[field], values)
                mark = float(market.RRP.iloc[:config["train_days"] * 288].median())
                value = cash.sum() + mark * (tr.energy_mwh.iloc[-1] - 10)
                near(m["net_value_aud"], value)
                near(m["cash_aud"], cash.sum())
                near(m["terminal_aud_mwh"], mark)
                daily = pd.read_csv(folder / f"{key}_daily.csv")
                assert len(daily) * 288 == len(tr)
                for day, offset in enumerate(range(0, len(tr), 288)):
                    part = tr.iloc[offset:offset + 288]
                    assert part.timestamp.iloc[0][11:16] == "00:05" and part.timestamp.iloc[-1][11:16] == "00:00"
                    net = part.reward_aud.sum() + mark * (part.energy_mwh.iloc[-1] - part.energy_before_mwh.iloc[0])
                    passive = (part.price * np.minimum(part.solar_mw, 15) / 12).sum()
                    near(daily.net_value_aud.iloc[day], net)
                    near(daily.incremental_value_aud.iloc[day], net - passive)
                near(daily.net_value_aud.sum(), value)
                near(m["worst_daily_incremental_aud"], daily.incremental_value_aud.min())
                # Independent threshold/excess-loss definition, including
                # fractional tail mass for blocks with 7 or 14 days.
                losses = -daily.incremental_value_aud.to_numpy()
                tail = min(tau + np.maximum(losses - tau, 0).mean() / .25 for tau in losses)
                near(m["daily_cvar_loss_75_aud"], tail)
                telemetry = pd.read_csv(folder / f"{key}_solver.csv")
                assert len(telemetry) == len(tr) and telemetry.success.all() and (telemetry.status == 0).all()
                gap = abs(telemetry.primal_objective_aud - telemetry.dual_bound_aud)
                near(telemetry.absolute_gap_aud, gap)
                assert ((gap <= 1e-6 + 1e-10) | (telemetry.relative_gap <= 1e-6 + 1e-10)).all()
                gap_flags += int((telemetry.relative_gap > 1e-6 + 1e-10).sum())
                solver_count += len(telemetry)
                count += len(tr)
                results.append(m)
        # Actual origins and realized SOCs, independently compared with original
        # risk-neutral full-scenario solves. Equal optimal values, not unique actions.
        tr = pd.read_csv(folder / "S_risk_neutral_on_synthetic_stress_trajectory.csv")
        for index in np.linspace(0, len(bank) - 1, 24, dtype=int):
            h = min(config["horizon"], len(bank) - index)
            paths = bank[index, :, :h]
            energy = float(tr.energy_before_mwh.iloc[index])
            original = solve_joint(Battery(**battery), energy, paths, mark, risk_weight=0)
            compressed = solve_components(Battery(**battery), energy, paths, mark)
            difference = abs(original.returns.mean() - compressed.returns.mean())
            assert difference <= 1e-3 + 1e-6 * abs(original.returns.mean())
            comparisons.append(dict(window=window, offset=int(index), energy_mwh=energy,
                                    original_value=float(original.returns.mean()), compressed_value=float(compressed.returns.mean()),
                                    absolute_difference_aud=float(difference)))
        # Explicit preserved reference rows; never count these as fresh runs.
        for method in ["A_point", "B_scenario"]:
            for case in protocol["cases"]:
                key = f"{method}_{case['mode']}_{case['activation']}"
                m = json.loads((ROOT / "reports/confirmatory" / window / f"{key}_metrics.json").read_text())
                m["case_kind"] = "preserved reference; no new execution"
                results.append(m)
        del bank
    result = pd.DataFrame(results)
    result.to_csv(OUT / "all_cells.csv", index=False)
    contrasts = []
    for (window, mode, activation), group in result.groupby(["window", "reserve_mode", "activation_case"]):
        values = group.set_index("method").net_value_aud
        a, m, c, e, s, b = [values[k] for k in ["A_point", "M_mean", "C_cross_moment", "E_solar_envelope", "S_risk_neutral", "B_scenario"]]
        terms = dict(mean_replacement_aud=m-a, cross_moment_aud=c-m, solar_envelope_aud=e-m,
                     interaction_aud=s-c-e+m, cvar_aud=b-s)
        near(sum(terms.values()), b-a)
        contrasts.append(dict(window=window, reserve_mode=mode, activation_case=activation, **terms,
                              B_minus_A_aud=b-a, decomposition_residual_aud=sum(terms.values())-(b-a)))
    for (window, method), group in result.groupby(["window", "method"]):
        off = group[group.reserve_mode == "off"].iloc[0]
        for _, on in group[group.reserve_mode == "on"].iterrows():
            reserve_rows.append(dict(window=window, method=method, activation_case=on.activation_case,
                                     reserve_effect_aud=on.net_value_aud-off.net_value_aud))
    pd.DataFrame(contrasts).to_csv(OUT / "contrasts.csv", index=False)
    pd.DataFrame(reserve_rows).to_csv(OUT / "reserve_effects.csv", index=False)
    risk_rows = []
    for (window, mode, activation), group in result.groupby(["window", "reserve_mode", "activation_case"]):
        indexed = group.set_index("method")
        neutral, risk = indexed.loc["S_risk_neutral"], indexed.loc["B_scenario"]
        risk_rows.append(dict(window=window, reserve_mode=mode, activation_case=activation,
                              value_change_aud=risk.net_value_aud-neutral.net_value_aud,
                              worst_daily_incremental_change_aud=risk.worst_daily_incremental_aud-neutral.worst_daily_incremental_aud,
                              daily_cvar_loss_change_aud=risk.daily_cvar_loss_75_aud-neutral.daily_cvar_loss_75_aud))
    pd.DataFrame(risk_rows).to_csv(OUT / "risk_tradeoff.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "equivalence_probes.csv", index=False)
    assert count == solver_count == 72576 and len(results) == 36
    verification = dict(status="passed", new_runs=24, new_intervals=count, original_solver_records=solver_count,
                        relative_gap_flags_with_absolute_certificates=gap_flags, reused_reference_cells=12,
                        deterministic_cvar_mean_alias="No new run; same mathematical argmax as M_mean",
                        source_hashes_unchanged=True, shared_banks=2, original_trace_maturity_rows=6048,
                        objective_equivalence_probes=len(comparisons),
                        max_equivalence_difference_aud=max(r["absolute_difference_aud"] for r in comparisons),
                        scope="Exploratory mechanisms on observed periods; no significance or new holdout claim")
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
