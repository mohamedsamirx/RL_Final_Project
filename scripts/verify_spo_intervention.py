"""Independent optimizer replay, accounting and equal-budget selection audit."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.fcas import joint_spo_gradient
from solar_bidding.model import Battery

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spo_intervention"


def near(a, b, atol=2e-5):
    np.testing.assert_allclose(a, b, atol=atol, rtol=1e-9)


def certificates(path, expected):
    frame = pd.read_csv(path)
    assert len(frame) == expected and frame.success.all() and (frame.status == 0).all()
    gap = abs(frame.primal_objective_aud - frame.dual_bound_aud)
    near(gap, frame.absolute_gap_aud)
    assert ((gap <= 1e-6 + 1e-10) | (frame.relative_gap <= 1e-6 + 1e-10)).all()
    return int((frame.relative_gap > 1e-6 + 1e-10).sum())


def check_trajectory(folder, case, market, c, start, end):
    tr = pd.read_csv(folder / f"{case}_trajectory.csv")
    m = json.loads((folder / f"{case}_metrics.json").read_text())
    truth = market.iloc[start:end].reset_index(drop=True)
    assert len(tr) == end - start and np.array_equal(tr.timestamp, truth.timestamp)
    assert np.isfinite(tr.select_dtypes(include="number")).all().all()
    near(tr.price, truth.RRP)
    near(tr.reserve_price, truth.RAISE6SECRRP)
    near(tr.solar_mw, truth.solar_mw)
    charge, discharge, reserve = tr.charge_mw, tr.discharge_mw, tr.enabled_reserve_mw
    assert min(charge.min(), discharge.min(), reserve.min()) >= -1e-6
    assert charge.max() <= 10 + 1e-6 and (discharge + reserve).max() <= 10 + 1e-6
    assert reserve.max() <= 4 + 1e-6 and np.minimum(charge, discharge + reserve).max() < 1e-6
    near(tr.energy_before_mwh.iloc[0], 10)
    near(tr.energy_before_mwh.iloc[1:], tr.energy_mwh.iloc[:-1])
    nominal = tr.energy_before_mwh + .95 * charge / 12 - discharge / (12 * .95)
    assert nominal.max() <= 20 + 1e-6 and (nominal - reserve / (12 * .95)).min() >= -1e-6
    stamps = pd.to_datetime(tr.timestamp)
    minute = stamps.dt.hour * 60 + stamps.dt.minute
    request = np.zeros(len(tr))
    if case == "synthetic_stress":
        request[minute.isin([720, 725, 730])] = 1
        request[minute == 1080] = 57 / 300
    near(tr.activation_fraction, request)
    event = reserve * request / 12
    near(tr.activation_energy_mwh, event)
    near(tr.energy_mwh, nominal - event / .95)
    assert tr.energy_mwh.min() >= -1e-6
    assert tr.curtailed_mw.min() >= -1e-6 and (tr.curtailed_mw - tr.solar_mw).max() < 1e-6
    export = tr.solar_mw - tr.curtailed_mw + discharge - charge
    near(tr.base_export_mw, export)
    near(tr.mean_export_mw, export + request * reserve)
    near(tr.peak_export_mw, export + reserve)
    assert export.min() >= -15 - 1e-6 and (export + reserve).max() <= 15 + 1e-6
    base_cash, event_cash, capacity = tr.price * export / 12, tr.price * event, tr.reserve_price * reserve / 12
    wear = (charge + discharge) / 12 + event
    cash = base_cash + event_cash + capacity - wear
    for field, value in [("base_energy_cash_aud", base_cash), ("activation_energy_cash_aud", event_cash),
                         ("capacity_cash_aud", capacity), ("degradation_aud", wear), ("reward_aud", cash)]:
        near(tr[field], value)
    mark = float(market.RRP.iloc[:c["train_days"] * 288].median())
    near(m["net_value_aud"], cash.sum() + mark * (tr.energy_mwh.iloc[-1] - 10))
    near(m["cash_aud"], cash.sum())
    daily = pd.read_csv(folder / f"{case}_daily.csv")
    for day, offset in enumerate(range(0, len(tr), 288)):
        part = tr.iloc[offset:offset + 288]
        assert part.timestamp.iloc[0][11:16] == "00:05" and part.timestamp.iloc[-1][11:16] == "00:00"
        value = part.reward_aud.sum() + mark * (part.energy_mwh.iloc[-1] - part.energy_before_mwh.iloc[0])
        passive = (part.price * np.minimum(part.solar_mw, 15) / 12).sum()
        near(daily.net_value_aud.iloc[day], value)
        near(daily.incremental_value_aud.iloc[day], value - passive)
    near(daily.net_value_aud.sum(), m["net_value_aud"])
    near(m["worst_daily_incremental_aud"], daily.incremental_value_aud.min())
    losses = -daily.incremental_value_aud.to_numpy()
    near(m["daily_cvar_loss_75_aud"], min(t + np.maximum(losses - t, 0).mean() / .25 for t in losses))
    return m, certificates(folder / f"{case}_solver.csv", len(tr))


def main():
    spec = json.loads((OUT / "run_spec.json").read_text())
    for path, value in spec["source_hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == value, path
    complete = json.loads((OUT / "COMPLETE.json").read_text())
    assert complete == dict(status="complete", fits=24, validation_runs=50, intervals=100800, adversary_calls=3744, teacher_calls=156)
    p, c = spec["protocol"], spec["config"]
    w = next(w for w in c["windows"] if w["name"] == p["window"])
    market = pd.read_csv(ROOT / "data/expanded" / w["name"] / "market.csv").iloc[:spec["validation_end_exclusive"]].copy()
    train = market.iloc[:spec["train_end_exclusive"]].copy()
    train["timestamp"] = pd.to_datetime(train.timestamp)
    with np.load(OUT / "training_arrays.npz") as saved:
        a = {k: saved[k] for k in saved.files}
    model = JointForecaster(train, c)
    np.testing.assert_array_equal(model.initial_weights, a["initial"])
    np.testing.assert_array_equal(model.design(train, a["origins"]), a["x"])
    np.testing.assert_array_equal(model.raw_cube(train, a["origins"])[:, :, 2], a["solar"])
    np.testing.assert_array_equal(train[["RRP", "RAISE6SECRRP"]].std().to_numpy(), a["scale"])
    np.testing.assert_array_equal(a["truth"], train[["RRP", "RAISE6SECRRP"]].to_numpy()[a["origins"][:, None] + np.arange(c["horizon"])])
    assert (a["origins"] + c["horizon"] - 1).max() == 4031
    flags = certificates(OUT / "teacher_solver.csv", 156)
    records, training_summaries, oracle_probes, forecasts = [], [], [], []
    evaluation_frame = market.copy()
    evaluation_frame["timestamp"] = pd.to_datetime(evaluation_frame.timestamp)
    score_origins = np.arange(spec["validation_start"], spec["validation_end_exclusive"]-c["horizon"]+1, 12)
    forward_fields = ["price", "reserve_price", "solar_mw"]
    initial_model = JointForecaster(evaluation_frame, c, a["initial"])
    initial_raw = initial_model.raw_cube(evaluation_frame, score_origins)[:, :, :2]
    initial_issued = np.clip(initial_raw, [c["price_floor"], 0], c["price_cap"])
    initial_labels = evaluation_frame[["RRP", "RAISE6SECRRP"]].to_numpy()[score_origins[:, None]+np.arange(c["horizon"])]
    initial_diagnostics = dict(energy_mse=float(np.square(initial_issued[:, :, 0]-initial_labels[:, :, 0]).mean()),
        reserve_mse=float(np.square(initial_issued[:, :, 1]-initial_labels[:, :, 1]).mean()),
        reserve_lower_clipped_fraction=float((initial_raw[:, :, 1] <= 0).mean()),
        energy_clipped_fraction=float(((initial_raw[:, :, 0] <= c["price_floor"]) | (initial_raw[:, :, 0] >= c["price_cap"])).mean()),
        scope="Common initialization, complete six-hour validation horizons at hourly origins; not independent test")
    (OUT / "initial_forecast_diagnostics.json").write_text(json.dumps(initial_diagnostics, indent=2)+"\n")
    initial_cases = {}
    for case in p["activation_cases"]:
        m, gap_flags = check_trajectory(OUT / "init", case, market, c, spec["validation_start"], spec["validation_end_exclusive"])
        flags += gap_flags
        initial_cases[case] = m["net_value_aud"]
        old = json.loads((ROOT / "reports/spo_optimization/initialization_validation.json").read_text())
        near(m["net_value_aud"], old[case])
    for coordinate in p["coordinate_modes"]:
        for rule in p["gradient_rules"]:
            for rate in p["learning_rates"]:
                candidate = f"{coordinate}__{rule}__lr{rate:g}"
                for seed in p["seeds"]:
                    folder = OUT / f"{candidate}__seed{seed}"
                    log = pd.read_csv(folder / "training_log.csv")
                    meta = json.loads((folder / "fit_metadata.json").read_text())
                    with np.load(folder / "model.npz") as saved:
                        state = {k: saved[k] for k in saved.files}
                    scale = a["scale"] if coordinate == "training_scaled" else np.ones(2)
                    np.testing.assert_array_equal(state["initial"], a["initial"])
                    np.testing.assert_array_equal(state["scale"], scale)
                    assert len(log) == meta["updates"] == meta["adversary_calls"] == 156
                    assert not meta["validation_used_for_updates"] and not meta["test_rows_available"]
                    assert log.last_target_index.max() == meta["max_training_target"] == 4031
                    flags += certificates(folder / "training_solver.csv", 156)
                    rng = np.random.default_rng(seed)
                    schedule = [(epoch, int(i)) for epoch in range(1, 4) for i in rng.permutation(52)]
                    delta, first, second = [np.zeros_like(a["initial"]) for _ in range(3)]
                    for step, ((epoch, i), row) in enumerate(zip(schedule, log.itertuples()), start=1):
                        j = (i + epoch - 1) % 3
                        assert row.step == step and row.epoch == epoch and row.origin_index == i
                        assert row.origin == a["origins"][i] and row.energy_context_mwh == a["energies"][j]
                        weights = a["initial"] + scale * delta
                        raw = np.einsum("f,fhc->hc", a["x"][i], weights)
                        direction = state["oracle_directions"][step-1]
                        mask = (raw > [c["price_floor"], 0]) & (raw < c["price_cap"])
                        near(row.reserve_clipped_fraction, (~mask[:, 1]).mean(), 1e-12)
                        selected_direction = direction * mask if rule == "exact_clip" else direction
                        gradient = a["x"][i, :, None, None] * selected_direction[None] + c["anchor_gradient_weight"] * (weights - a["initial"])
                        norm = np.linalg.norm(gradient)
                        near(row.physical_gradient_norm_before_clip, norm, 1e-10)
                        coordinate_gradient = gradient * min(1, 10 / max(norm, 1e-12)) * scale
                        near(row.coordinate_gradient_norm, np.linalg.norm(coordinate_gradient), 1e-10)
                        if step in [1, 79, 156]:
                            loss, expected_g, _ = joint_spo_gradient(np.clip(raw, [c["price_floor"], 0], c["price_cap"]),
                                a["truth"][i], a["solar"][i], Battery(**c["battery"]), float(a["energies"][j]),
                                float(a["terminal"]), c["reserve_limit_mw"], a["teachers"][i, j])
                            near(direction, expected_g, 1e-8)
                            near(row.spo_plus_loss_aud, loss, 1e-5)
                            oracle_probes.append(dict(candidate=candidate, seed=seed, step=step, gradient_max_error=float(np.max(abs(direction-expected_g)))))
                        first = .9 * first + .1 * coordinate_gradient
                        second = .999 * second + .001 * coordinate_gradient ** 2
                        delta -= rate * (first / (1-.9**step)) / (np.sqrt(second / (1-.999**step)) + 1e-8)
                        update = a["initial"] + scale * delta - weights
                        near(row.energy_physical_update_norm, np.linalg.norm(update[:, :, 0]), 1e-10)
                        near(row.reserve_physical_update_norm, np.linalg.norm(update[:, :, 1]), 1e-10)
                        if step % 52 == 0:
                            near(state["epoch_weights"][epoch-1], a["initial"] + scale * delta, 1e-10)
                    for key, value in [("weights", a["initial"]+scale*delta), ("delta", delta), ("m", first), ("v", second)]:
                        near(state[key], value, 1e-10)
                    values = []
                    for case in p["activation_cases"]:
                        metrics, gap_flags = check_trajectory(folder, case, market, c, spec["validation_start"], spec["validation_end_exclusive"])
                        flags += gap_flags
                        values.append(metrics["net_value_aud"])
                        assert metrics["candidate"] == candidate and metrics["seed"] == seed
                        initial_trace = pd.read_csv(OUT / "init" / f"{case}_trajectory.csv")
                        current = pd.read_csv(folder / f"{case}_trajectory.csv")
                        np.testing.assert_array_equal(current[forward_fields], initial_trace[forward_fields])
                    records.append(dict(candidate=candidate, seed=seed, coordinate=coordinate, rule=rule, rate=rate, value=float(np.mean(values))))
                    last = log[log.epoch == 3]
                    training_summaries.append(dict(candidate=candidate, seed=seed, coordinate=coordinate, rule=rule, rate=rate,
                        final_epoch_mean_loss_aud=last.spo_plus_loss_aud.mean(), final_epoch_reserve_clipped_fraction=last.reserve_clipped_fraction.mean(),
                        mean_energy_physical_update_norm=log.energy_physical_update_norm.mean(), mean_reserve_physical_update_norm=log.reserve_physical_update_norm.mean(),
                        physical_displacement_norm=float(np.linalg.norm(state["weights"]-a["initial"]))))
                    fitted = JointForecaster(evaluation_frame, c, state["weights"])
                    raw_forecasts = fitted.raw_cube(evaluation_frame, score_origins)[:, :, :2]
                    issued = np.clip(raw_forecasts, [c["price_floor"], 0], c["price_cap"])
                    labels = evaluation_frame[["RRP", "RAISE6SECRRP"]].to_numpy()[score_origins[:, None]+np.arange(c["horizon"])]
                    final_training_raw = np.einsum("nf,fhc->nhc", a["x"], state["weights"])
                    forecasts.append(dict(candidate=candidate, seed=seed, coordinate=coordinate, rule=rule, rate=rate,
                        origins=len(score_origins), energy_mse=float(np.square(issued[:, :, 0]-labels[:, :, 0]).mean()),
                        reserve_mse=float(np.square(issued[:, :, 1]-labels[:, :, 1]).mean()),
                        energy_clipped_fraction=float(((raw_forecasts[:, :, 0] <= c["price_floor"]) | (raw_forecasts[:, :, 0] >= c["price_cap"])).mean()),
                        reserve_lower_clipped_fraction=float((raw_forecasts[:, :, 1] <= 0).mean()),
                        reserve_upper_clipped_fraction=float((raw_forecasts[:, :, 1] >= c["price_cap"]).mean()),
                        final_training_reserve_clipped_fraction=float(((final_training_raw[:, :, 1] <= 0) | (final_training_raw[:, :, 1] >= c["price_cap"])).mean()),
                        raw_reserve_min=float(raw_forecasts[:, :, 1].min()), raw_reserve_max=float(raw_forecasts[:, :, 1].max()),
                        validation_used_for_selection_only=True, test_evaluations=0))
    frame = pd.DataFrame(records)
    for seed in p["seeds"]:
        frame.loc[len(frame)] = ["init", seed, "alias", "alias", 0., np.mean(list(initial_cases.values()))]
    saved = pd.read_csv(OUT / "validation_results.csv")
    for row in saved.itertuples():
        near(row.mean_validation_value_aud, frame[(frame.candidate == row.candidate) & (frame.seed == row.seed)].value.iloc[0])
    assert len(saved) == len(frame) == 27
    medians = frame.groupby("candidate").value.median()
    best = medians.max()
    ties = sorted(medians.index[np.isclose(medians, best, atol=1e-8, rtol=0)])
    selected = "init" if "init" in ties else ties[0]
    assert json.loads((OUT / "selection.json").read_text())["selected_candidate"] == selected
    pd.DataFrame(training_summaries).to_csv(OUT / "training_summary.csv", index=False)
    pd.DataFrame(forecasts).to_csv(OUT / "forecast_diagnostics.csv", index=False)
    pd.DataFrame(oracle_probes).to_csv(OUT / "oracle_replay_probes.csv", index=False)
    effects = []
    trained = frame[frame.candidate != "init"]
    for rate in p["learning_rates"]:
        for seed in p["seeds"]:
            group = trained[(trained.rate == rate) & (trained.seed == seed)].set_index(["coordinate", "rule"]).value
            a0 = group.loc["physical", "exact_clip"]
            b0 = group.loc["physical", "straight_through"]
            a1 = group.loc["training_scaled", "exact_clip"]
            b1 = group.loc["training_scaled", "straight_through"]
            effects.append(dict(rate=rate, seed=seed, straight_through_in_physical_aud=b0-a0,
                coordinate_under_exact_clip_aud=a1-a0, interaction_aud=b1-b0-a1+a0,
                combined_minus_physical_exact_aud=b1-a0))
    pd.DataFrame(effects).to_csv(OUT / "factorial_effects.csv", index=False)
    result = dict(status="passed", fits=24, optimizer_updates_replayed=3744, common_teacher_calls=156,
        adversary_calls=3744, validation_runs=50, validation_intervals=100800, solver_records=104700,
        oracle_direction_replay_probes=len(oracle_probes), high_relative_gap_records_with_absolute_certificates=flags,
        initialization_matches_preserved_values=True, test_evaluations=0, selected_candidate=selected,
        no_best_seed_selection=True, scope="Separate optimizer/accounting audit on reused validation only; no independent holdout claim")
    (OUT / "verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
