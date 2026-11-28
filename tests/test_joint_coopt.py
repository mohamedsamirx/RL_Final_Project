"""Unit, physics, limiting-case, causality, and concavity tests for Joint Solar+Battery+FCAS (V50)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from solar_bidding.joint_coopt import (
    CHARGE_BANDS,
    DISCHARGE_BANDS,
    CoOptAction,
    CoOptPlant,
    clear_energy_bid,
    execute_coopt_step,
    extract_causal_energy_scenarios,
    generate_activations,
    pava_nonincreasing,
    run_coopt_episode,
    solve_horizon_joint_milp,
    solve_joint_bdu_fcas_lp,
)
from solar_bidding.sdp_adp import (
    CoOptConcaveCritic,
    extract_coopt_features,
    solve_hindsight_dp_targets,
)


def _synthetic_arrays(
    n: int = 360,
    rrp_vals: np.ndarray | None = None,
    fcas_val: float = 10.0,
    solar_vals: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    tod = np.arange(n, dtype=np.int32) % 288
    dow = (np.arange(n, dtype=np.int32) // 288) % 7
    if rrp_vals is None:
        rrp_vals = np.full(n, 75.0, dtype=float)
    if solar_vals is None:
        solar_vals = np.zeros(n, dtype=float)
    return {
        "rrp": rrp_vals.astype(float),
        "p_r6": np.full(n, fcas_val, dtype=float),
        "p_l6": np.full(n, fcas_val, dtype=float),
        "p_rreg": np.full(n, fcas_val, dtype=float),
        "p_lreg": np.full(n, fcas_val, dtype=float),
        "solar_mw": solar_vals.astype(float),
        "tod": tod,
        "dow": dow,
        "timestamps": np.array([f"t{i}" for i in range(n)]),
    }


def test_mutually_exclusive_bid_bands_all_prices():
    assert max(CHARGE_BANDS) < min(DISCHARGE_BANDS)
    q_dis = (2.0, 2.0, 2.0, 2.0, 1.0, 1.0)
    q_chg = (3.0, 3.0, 2.0, 2.0)
    for rrp in (-1000.0, -50.0, 0.0, 55.0, 65.0, 75.0, 300.0, 20000.0):
        d, c = clear_energy_bid(q_dis, q_chg, rrp)
        assert min(d, c) == 0.0


def test_exact_energy_balance_and_worst_case_fcas_sustainment():
    plant = CoOptPlant()
    knots = np.linspace(0.0, plant.e_max, 41)
    slopes = np.linspace(120.0, 20.0, 40)
    scenarios = np.array([-50.0, 40.0, 75.0, 350.0, 2000.0])
    weights = np.full(5, 0.2)

    for e_t in (0.2, 2.5, 10.0, 18.8, 19.9):
        act = solve_joint_bdu_fcas_lp(
            e_t=e_t,
            scenarios_rrp=scenarios,
            scenario_weights=weights,
            fcas_exp_prices=(12.0, 8.0, 15.0, 10.0),
            solar_exp_mw=19.0,
            value_knots_e=knots,
            value_slopes=slopes,
            plant=plant,
        )
        # Stress under BOTH extremal activations and max 20 MW solar
        for rrp in (-500.0, 10.0, 80.0, 15000.0):
            for act_tuple in ((1.0, 0.0, 1.0, 0.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0)):
                step = execute_coopt_step(
                    e_t=e_t,
                    action=act,
                    rrp=rrp,
                    p_r6=12.0,
                    p_l6=8.0,
                    p_rreg=15.0,
                    p_lreg=10.0,
                    solar_mw=20.0,
                    a_r6=act_tuple[0],
                    a_l6=act_tuple[1],
                    a_rreg=act_tuple[2],
                    a_lreg=act_tuple[3],
                    plant=plant,
                )
                assert step["max_violation"] <= 1e-7
                dt = plant.dt_hours
                expected_e = (
                    e_t
                    + plant.eta_c * dt * (step["c_mw"] + step["c_fcas_mw"])
                    - (dt / plant.eta_d) * (step["d_mw"] + step["d_fcas_mw"])
                )
                assert abs(step["e_next"] - expected_e) <= 1e-12


def test_negative_price_solar_curtailment_and_clipped_absorption():
    plant = CoOptPlant()
    # 1) Negative price: curtailing solar avoids negative revenue
    act_curt = CoOptAction(mode="direct", d_mw=0.0, c_mw=0.0, curtail_neg_solar=True)
    act_nocur = CoOptAction(mode="direct", d_mw=0.0, c_mw=0.0, curtail_neg_solar=False)
    s_curt = execute_coopt_step(10.0, act_curt, -100.0, 0, 0, 0, 0, 18.0, 0, 0, 0, 0, plant)
    s_nocur = execute_coopt_step(10.0, act_nocur, -100.0, 0, 0, 0, 0, 18.0, 0, 0, 0, 0, plant)
    assert s_curt["solar_used_mw"] == 0.0
    assert s_curt["net_cash_aud"] == 0.0
    assert s_nocur["net_cash_aud"] < -100.0

    # 2) Clipped solar absorption: 19 MW solar behind 15 MW limit, battery charges 4 MW
    act_abs = CoOptAction(mode="direct", d_mw=0.0, c_mw=4.0)
    s_abs = execute_coopt_step(10.0, act_abs, 80.0, 0, 0, 0, 0, 19.0, 0, 0, 0, 0, plant)
    assert abs(s_abs["solar_used_mw"] - 19.0) <= 1e-9
    assert abs(s_abs["net_grid_export_mw"] - 15.0) <= 1e-9
    assert s_abs["solar_clipped_recovered_mwh"] > 0.33
    assert s_abs["e_next"] > 10.3


def test_limiting_case_flat_price_zero_fcas_zero_arbitrage():
    plant = CoOptPlant()
    arr = _synthetic_arrays(n=312, rrp_vals=np.full(312, 80.0), fcas_val=0.0)
    acts = generate_activations(312, seed=7, plant=plant)
    knots = np.linspace(0.0, plant.e_max, 41)
    flat_slopes = np.full(40, 80.0)

    def lp_pol(t: int, e: float) -> CoOptAction:
        scen, w = extract_causal_energy_scenarios(arr["rrp"], t, window=24)
        return solve_joint_bdu_fcas_lp(
            e_t=e,
            scenarios_rrp=scen,
            scenario_weights=w,
            fcas_exp_prices=(0.0, 0.0, 0.0, 0.0),
            solar_exp_mw=0.0,
            value_knots_e=knots,
            value_slopes=flat_slopes,
            plant=plant,
        )

    res = run_coopt_episode(arr, lp_pol, acts, plant=plant, start_idx=288, terminal_mark_aud_mwh=80.0)
    assert abs(res["fcas_rev_aud"]) <= 1e-9
    assert res["net_total_aud"] <= 1e-6


def test_limiting_case_zero_fcas_price_yields_zero_enablement():
    plant = CoOptPlant()
    knots = np.linspace(0.0, plant.e_max, 41)
    slopes = np.full(40, 80.0)
    act = solve_joint_bdu_fcas_lp(
        e_t=10.0,
        scenarios_rrp=np.array([75.0, 80.0, 85.0]),
        scenario_weights=np.array([0.3, 0.4, 0.3]),
        fcas_exp_prices=(0.0, 0.0, 0.0, 0.0),
        solar_exp_mw=5.0,
        value_knots_e=knots,
        value_slopes=slopes,
        plant=plant,
    )
    assert max(act.r_r6, act.r_l6, act.r_rreg, act.r_lreg) <= 1e-8


def test_dp_vs_milp_1step_agreement_and_oracle_upper_bound():
    plant = CoOptPlant()
    rng = np.random.default_rng(123)
    n = 336  # 288 warmup + 48 eval steps (4 hours)
    rrp = np.where(np.arange(n) % 12 == 6, 400.0, 45.0) + rng.normal(0.0, 5.0, n)
    sol = np.maximum(0.0, 18.0 * np.sin(np.pi * (np.arange(n) % 288) / 288.0))
    arr = _synthetic_arrays(n=n, rrp_vals=rrp, fcas_val=15.0, solar_vals=sol)
    acts = generate_activations(n, seed=11, plant=plant)

    # 1) 1-step LP vs 1-step MILP on point scenario & linear terminal mark 75 AUD/MWh
    knots = np.linspace(0.0, plant.e_max, 41)
    lin_slopes = np.full(40, 75.0)
    act_lp = solve_joint_bdu_fcas_lp(
        e_t=10.0,
        scenarios_rrp=np.array([rrp[300]]),
        scenario_weights=np.array([1.0]),
        fcas_exp_prices=(15.0, 15.0, 15.0, 15.0),
        solar_exp_mw=sol[300],
        value_knots_e=knots,
        value_slopes=lin_slopes,
        plant=plant,
    )
    act_milp = solve_horizon_joint_milp(
        e_t=10.0,
        rrp_traj=np.array([rrp[300]]),
        fcas_traj=np.array([[15.0, 15.0, 15.0, 15.0]]),
        solar_traj=np.array([sol[300]]),
        plant=plant,
        terminal_price_aud_mwh=75.0,
    )["action"]
    s_lp = execute_coopt_step(10.0, act_lp, rrp[300], 15, 15, 15, 15, sol[300], 0.00125, 0.00125, 0.12, 0.12, plant)
    s_mi = execute_coopt_step(10.0, act_milp, rrp[300], 15, 15, 15, 15, sol[300], 0.00125, 0.00125, 0.12, 0.12, plant)
    val_lp = s_lp["net_cash_aud"] + 75.0 * (s_lp["e_next"] - 10.0)
    val_mi = s_mi["net_cash_aud"] + 75.0 * (s_mi["e_next"] - 10.0)
    assert abs(val_lp - val_mi) <= 1e-3

    # 2) Full 48-step Oracle >= Myopic
    oracle_res = solve_horizon_joint_milp(
        e_t=plant.e_init,
        rrp_traj=arr["rrp"][288:],
        fcas_traj=np.column_stack([arr[k][288:] for k in ("p_r6", "p_l6", "p_rreg", "p_lreg")]),
        solar_traj=arr["solar_mw"][288:],
        plant=plant,
        activations={k: v[288:] for k, v in acts.items()},
        terminal_price_aud_mwh=75.0,
        first_step_only=False,
    )
    sched = oracle_res["schedule"]

    def oracle_pol(t: int, e: float) -> CoOptAction:
        i = t - 288
        return CoOptAction(
            mode="direct",
            d_mw=sched["d_mw"][i],
            c_mw=sched["c_mw"][i],
            r_r6=sched["r_r6"][i],
            r_l6=sched["r_l6"][i],
            r_rreg=sched["r_rreg"][i],
            r_lreg=sched["r_lreg"][i],
        )

    def myopic_pol(t: int, e: float) -> CoOptAction:
        scen, w = extract_causal_energy_scenarios(arr["rrp"], t, window=24)
        return solve_joint_bdu_fcas_lp(
            e_t=e,
            scenarios_rrp=scen,
            scenario_weights=w,
            fcas_exp_prices=(15.0, 15.0, 15.0, 15.0),
            solar_exp_mw=float(arr["solar_mw"][t - 1]),
            value_knots_e=knots,
            value_slopes=np.zeros(40),
            plant=plant,
        )

    ep_oracle = run_coopt_episode(arr, oracle_pol, acts, plant=plant, start_idx=288)
    ep_myopic = run_coopt_episode(arr, myopic_pol, acts, plant=plant, start_idx=288)
    assert ep_oracle["n_violations"] == 0
    assert ep_myopic["n_violations"] == 0
    assert ep_oracle["net_total_aud"] >= ep_myopic["net_total_aud"] - 1e-4


def test_strict_causality_no_future_leakage_and_concave_critic():
    n = 350
    arr_orig = _synthetic_arrays(
        n=n,
        rrp_vals=np.linspace(20.0, 200.0, n),
        fcas_val=12.0,
        solar_vals=np.linspace(0.0, 18.0, n),
    )
    arr_mut = {k: v.copy() for k, v in arr_orig.items()}
    t_test = 300
    arr_mut["rrp"][t_test:] = 99999.0
    arr_mut["p_r6"][t_test:] = 8888.0
    arr_mut["p_rreg"][t_test:] = 7777.0
    arr_mut["solar_mw"][t_test:] = 0.0

    X_orig = extract_coopt_features(arr_orig)
    X_mut = extract_coopt_features(arr_mut)
    assert np.array_equal(X_orig[: t_test + 1], X_mut[: t_test + 1])

    scen_a, w_a = extract_causal_energy_scenarios(arr_orig["rrp"], t_test)
    scen_b, w_b = extract_causal_energy_scenarios(arr_mut["rrp"], t_test)
    assert np.array_equal(scen_a, scen_b) and np.array_equal(w_a, w_b)

    # Concavity-by-construction check on neural critic + backward DP output
    critic = CoOptConcaveCritic(in_dim=X_orig.shape[1], n_slopes=40)
    with torch.no_grad():
        slopes = critic(torch.from_numpy(X_orig[:16])).numpy()
    assert np.all(np.diff(slopes, axis=1) <= 1e-6)

    dp = solve_hindsight_dp_targets(arr_orig, n_grid=11, n_actions=9, gamma=0.9965)
    assert np.all(np.diff(dp["slopes"], axis=1) <= 1e-5)
    # Smoke test PAVA helper
    mono = pava_nonincreasing(np.array([10.0, 50.0, 20.0, 5.0]))
    assert np.all(np.diff(mono) <= 1e-12)


def test_v50_coopt_artifacts_and_website_surface():
    import csv
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    verif = json.loads((root / "website/downloads/v50_coopt_verification.json").read_text())
    assert verif["release"] == "V50.1"
    assert verif["events_total"] == 15
    assert verif["events_nsw1"] == 7
    assert verif["events_sa1"] == 8
    assert verif["total_eval_intervals"] == 29664
    for scope in ("all15", "nsw1_7", "sa1_8"):
        for pol in ("passive_solar", "myopic_coopt", "mpc_milp", "learned_mpc_vphi", "stationary_sdp", "neural_adp", "oracle_milp"):
            assert verif["summary"][scope][pol]["total_violations"] == 0
    assert verif["summary"]["nsw1_7"]["learned_mpc_vphi"]["pct_oracle_inc"] > 55.0

    with (root / "website/downloads/v50_coopt_events15.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 15

    html = (root / "website/index.html").read_text()
    for eid in (
        "cooptScope", "cooptMetric", "cooptLadderChart", "cooptPowerChart",
        "cooptReplayEvent", "cooptReplayPolicy", "cooptReplayZoom",
        "cooptSocChart", "cooptEventTable", "cooptAblationStrip",
    ):
        assert f'id="{eid}"' in html
    assert "v50_coopt.json" in (root / "website/v49.js").read_text()

    abl = json.loads((root / "reports/v50_coopt/v50_ablations.json").read_text())
    assert abl["forecast_vs_vphi"]["all15"]["total_violations"] == 0
    assert abl["forecast_vs_vphi"]["nsw1_7"]["vphi_gain_over_no_vphi"]["wins"] == 7
    assert abl["sa1_regional_adaptation"]["contrasts"]["sa1_adapted_nadp_vs_zero_shot_nadp"]["wins"] == 8
    for pol_k, pol_v in abl["sa1_regional_adaptation"]["adapted_sa1_8"].items():
        assert pol_v["total_violations"] == 0, pol_k

    # Verify KaTeX is bundled locally & referenced, and no visible V## version codes appear
    import re

    assert (root / "website/vendor/katex/katex.min.js").exists()
    assert (root / "website/vendor/katex/katex.min.css").exists()
    poster_html = (root / "reports/final/poster.html").read_text()
    for name, src_html in (("poster.html", poster_html), ("index.html", html)):
        assert "katex.min.css" in src_html, name
        stripped = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", src_html, flags=re.S | re.I)
        stripped = re.sub(r"<[^>]+>", " ", stripped)
        bad = re.findall(r"\bV\d{2}\b", stripped)
        assert not bad, f"Unexpected visible version code(s) in {name}: {bad}"
