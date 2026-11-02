"""V9 Research Milestone: Market-Consistent Bid Curves and Constraint-Safe Execution.

Clean Ablation Study across 3 NEM Market Regimes:
1. October 2026 (Calm Normal)
2. July 2025 (Winter Negative-Price)
3. December 2025 (Summer Extreme Spikes)

Ablation Policies:
1. Passive Solar Reference (economic floor)
2. Persistence MPC (point-forecast baseline)
3. LightGBM MPC (standard learned-forecast baseline)
4. LightGBM + Simple Price-Contingent Bid (2-Band: target dispatch + market-cap spike tier)
5. LightGBM + AEMO 20-Band Convex BDU Bid (10+10 bands, cross-direction convexity)
6. Uncertainty-Gated 20-Band BDU Bid (dispersion-adjusted dynamic hurdle)
7. Joint Reserve-Aware 20-Band BDU Bid (co-optimized FCAS with strict P_dis + R <= P_max)

Strict Constraint & Information Invariants:
- All actions executed via canonical execute_joint() with zero silent clipping.
- Bids constructed strictly from pre-dispatch causal information (zero future price leakage).
- AEMO cross-direction convexity (max P^c <= min P^d) strictly enforced.
- Physical SOC availability coupling: combined discharge + reserve <= inverter rating.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import solve_joint, execute_joint
from solar_bidding.forecast import DirectRidge, feature_matrix, LAGS
from solar_bidding.bdu_bidding import (
    construct_simple_contingent_bid,
    construct_multi_band_bdu_bid,
    clear_bdu_bid,
    MARKET_CAP_2025_AUD,
    MARKET_CAP_2026_AUD,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/v9_bidding_study"


def run_passive_solar(frame, b, test_start, horizon=2016):
    """Run baseline zero-action passive solar export."""
    part = frame.iloc[test_start : test_start + horizon].copy()
    export = np.minimum(part.solar_mw, b.connection_mw)
    curtailed = np.maximum(0.0, part.solar_mw - b.connection_mw)
    cash = part.RRP * export * DT
    
    rows = []
    for i in range(len(part)):
        rows.append(dict(
            energy_before_mwh=b.initial_mwh,
            energy_mwh=b.initial_mwh,
            charge_mw=0.0,
            discharge_mw=0.0,
            enabled_reserve_mw=0.0,
            curtail_fraction=curtailed.iloc[i] / part.solar_mw.iloc[i] if part.solar_mw.iloc[i] > 1e-6 else 0.0,
            curtailed_mw=curtailed.iloc[i],
            base_export_mw=export.iloc[i],
            mean_export_mw=export.iloc[i],
            peak_export_mw=export.iloc[i],
            price=part.RRP.iloc[i],
            reserve_price=part.RAISE6SECRRP.iloc[i],
            solar_mw=part.solar_mw.iloc[i],
            activation_fraction=0.0,
            activation_energy_mwh=0.0,
            base_energy_cash_aud=cash.iloc[i],
            activation_energy_cash_aud=0.0,
            capacity_cash_aud=0.0,
            degradation_aud=0.0,
            reward_aud=cash.iloc[i],
            timestamp=str(part.timestamp.iloc[i]),
        ))
    return pd.DataFrame(rows)


def train_lightgbm_cube(frame, train_end, test_start, horizon=72, test_len=2016):
    """Train multi-horizon LightGBM and generate test cube."""
    origins = np.arange(max(LAGS), train_end - horizon + 1)
    X = feature_matrix(frame, origins)
    
    persist_rrp = frame.RRP.to_numpy()[origins - 1][:, None]
    y_rrp = frame.RRP.to_numpy()[origins[:, None] + np.arange(horizon)] - persist_rrp
    y_r6 = frame.RAISE6SECRRP.to_numpy()[origins[:, None] + np.arange(horizon)]
    y_solar = frame.solar_mw.to_numpy()[origins[:, None] + np.arange(horizon)]
    
    rrp_models, r6_models, solar_models = [], [], []
    for h in range(horizon):
        m_p = lgb.LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.05, objective="regression", random_state=42, verbose=-1, n_jobs=-1)
        m_p.fit(X, y_rrp[:, h])
        rrp_models.append(m_p)
        
        m_q = lgb.LGBMRegressor(n_estimators=25, max_depth=3, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_q.fit(X, y_r6[:, h])
        r6_models.append(m_q)
        
        m_s = lgb.LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_s.fit(X, y_solar[:, h])
        solar_models.append(m_s)
        
    test_origins = np.arange(test_start, test_start + test_len)
    X_test = feature_matrix(frame, test_origins)
    persist_test = frame.RRP.to_numpy()[test_origins - 1][:, None]
    
    train_min_p = float(frame.RRP.iloc[:train_end].min())
    floor_p = max(-1000.0, train_min_p)
    
    cube = np.zeros((test_len, horizon, 3))
    for h in range(horizon):
        p_pred = persist_test[:, 0] + rrp_models[h].predict(X_test)
        cube[:, h, 0] = np.clip(p_pred, floor_p, 23200.0)
        cube[:, h, 1] = np.maximum(r6_models[h].predict(X_test), 0.0)
        cube[:, h, 2] = np.clip(solar_models[h].predict(X_test), 0.0, 20.0)
        
    return cube


def generate_persistence_cube(frame, test_start, horizon=72, test_len=2016, lam=0.98):
    cube = np.zeros((test_len, horizon, 3))
    terminal = float(frame.RRP.iloc[:test_start].median())
    h = np.arange(horizon)
    weights = lam ** h
    for i, t in enumerate(range(test_start, test_start + test_len)):
        prev_p = float(frame.RRP.iloc[t - 1])
        prev_q = float(frame.RAISE6SECRRP.iloc[t - 1])
        cube[i, :, 0] = weights * prev_p + (1.0 - weights) * terminal
        cube[i, :, 1] = max(0.0, prev_q)
        if t >= 288:
            cube[i, :, 2] = np.clip(frame.solar_mw.iloc[t - 288 : t - 288 + horizon].to_numpy(), 0, 20)
        else:
            cube[i, :, 2] = float(frame.solar_mw.iloc[t - 1])
    return cube


def run_deterministic_mpc(frame, points, b, terminal, activation, test_start, test_len=2016, reserve_limit=0.0):
    """Run standard point-forecast rolling MPC with recourse curtailment."""
    energy = b.initial_mwh
    rows = []
    infeasibility_count = 0
    
    for i in range(test_len):
        t = test_start + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        
        paths = points[i : i + 1, :72, :].copy()
        plan = solve_joint(b, energy, paths, terminal, reserve_limit=reserve_limit)
        control = plan.controls[0].copy()
        
        try:
            row = execute_joint(b, energy, control, actual_p, actual_q, actual_solar, act, recourse_curtailment=True)
            row["timestamp"] = str(frame.timestamp.iloc[t])
            row["infeasible"] = False
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError as e:
            infeasibility_count += 1
            # Infeasible action receives zero market revenue for the interval
            row = dict(
                energy_before_mwh=energy,
                energy_mwh=energy,
                charge_mw=0.0,
                discharge_mw=0.0,
                enabled_reserve_mw=0.0,
                curtail_fraction=1.0,
                curtailed_mw=actual_solar,
                base_export_mw=0.0,
                mean_export_mw=0.0,
                peak_export_mw=0.0,
                price=actual_p,
                reserve_price=actual_q,
                solar_mw=actual_solar,
                activation_fraction=act,
                activation_energy_mwh=0.0,
                base_energy_cash_aud=0.0,
                activation_energy_cash_aud=0.0,
                capacity_cash_aud=0.0,
                degradation_aud=0.0,
                reward_aud=0.0,
                timestamp=str(frame.timestamp.iloc[t]),
                infeasible=True,
            )
            rows.append(row)
            
    return pd.DataFrame(rows), infeasibility_count


def run_bidding_sim(
    frame,
    cand_cube,
    base_cube,
    b,
    terminal,
    activation,
    test_start,
    test_len=2016,
    bidding_mode="simple_contingent",  # "simple_contingent", "multiband_convex", "uncertainty_gated", "reserve_aware"
    reserve_limit=0.0,
    market_cap_aud=MARKET_CAP_2025_AUD,
):
    """Run price-contingent bidding simulation with strict causal timing and AEMO convexity."""
    energy = b.initial_mwh
    rows = []
    infeasibility_count = 0
    
    eta_rt = b.eta_charge * b.eta_discharge
    tau_0 = 2.0 * b.degradation_aud_mwh / eta_rt
    
    for i in range(test_len):
        t = test_start + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        
        cand_path = cand_cube[i : i + 1, :72, :].copy()
        pred_p = cand_path[0, :, 0]
        pred_p0 = float(pred_p[0])
        
        # 1. Causal Decision Planning (strictly pre-dispatch)
        plan_cand = solve_joint(b, energy, cand_path, terminal, reserve_limit=reserve_limit)
        cand_ctrl = plan_cand.controls[0].copy()
        
        target_c = cand_ctrl[0]
        target_d = cand_ctrl[1]
        target_r = cand_ctrl[5] if reserve_limit > 0 else 0.0
        
        # Dynamic Hurdle for uncertainty-aware modes
        prev_p = float(frame.RRP.iloc[t - 1])
        horizon_sigma = float(np.std(pred_p))
        disagreement = float(np.mean(np.abs(pred_p - prev_p)))
        dynamic_hurdle = tau_0 + 0.20 * disagreement + 0.15 * horizon_sigma
        
        if bidding_mode == "uncertainty_gated":
            pred_spread = float(np.max(pred_p)) * b.eta_discharge - float(np.min(pred_p)) / b.eta_charge
            if pred_spread < dynamic_hurdle:
                # Fall back to baseline plan (persistence)
                base_path = base_cube[i : i + 1, :72, :].copy()
                plan_base = solve_joint(b, energy, base_path, terminal, reserve_limit=reserve_limit)
                base_ctrl = plan_base.controls[0].copy()
                target_c = base_ctrl[0]
                target_d = base_ctrl[1]
                target_r = base_ctrl[5] if reserve_limit > 0 else 0.0

        # 2. Causal Bid Curve Construction (strictly pre-dispatch, ZERO knowledge of actual_p!)
        if bidding_mode == "simple_contingent":
            bid = construct_simple_contingent_bid(
                target_charge_mw=target_c,
                target_discharge_mw=target_d,
                predicted_price=pred_p0,
                current_energy_mwh=energy,
                reserve_mw=target_r,
                capacity_mwh=b.capacity_mwh,
                power_mw=b.power_mw,
                eta_charge=b.eta_charge,
                eta_discharge=b.eta_discharge,
                headroom_price_hurdle=tau_0,
                market_cap_aud=market_cap_aud,
            )
        else:
            bid = construct_multi_band_bdu_bid(
                target_charge_mw=target_c,
                target_discharge_mw=target_d,
                predicted_price=pred_p0,
                current_energy_mwh=energy,
                reserve_mw=target_r,
                capacity_mwh=b.capacity_mwh,
                power_mw=b.power_mw,
                eta_charge=b.eta_charge,
                eta_discharge=b.eta_discharge,
                headroom_price_hurdle=dynamic_hurdle if bidding_mode == "uncertainty_gated" else tau_0,
                market_cap_aud=market_cap_aud,
            )
            
        # 3. Market Clearing (Price-Triggered Proxy) against realized spot price
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)
        
        # 4. Assembled Control Vector
        control = np.array([cleared_c, cleared_d, cand_ctrl[2], energy, cand_ctrl[4], target_r])
        
        # 5. Strict Physical Execution Engine
        try:
            row = execute_joint(b, energy, control, actual_p, actual_q, actual_solar, act, recourse_curtailment=True)
            row["timestamp"] = str(frame.timestamp.iloc[t])
            row["infeasible"] = False
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError as e:
            infeasibility_count += 1
            # Physical violation: zero revenue penalty
            row = dict(
                energy_before_mwh=energy,
                energy_mwh=energy,
                charge_mw=0.0,
                discharge_mw=0.0,
                enabled_reserve_mw=0.0,
                curtail_fraction=1.0,
                curtailed_mw=actual_solar,
                base_export_mw=0.0,
                mean_export_mw=0.0,
                peak_export_mw=0.0,
                price=actual_p,
                reserve_price=actual_q,
                solar_mw=actual_solar,
                activation_fraction=act,
                activation_energy_mwh=0.0,
                base_energy_cash_aud=0.0,
                activation_energy_cash_aud=0.0,
                capacity_cash_aud=0.0,
                degradation_aud=0.0,
                reward_aud=0.0,
                timestamp=str(frame.timestamp.iloc[t]),
                infeasible=True,
            )
            rows.append(row)
            
    return pd.DataFrame(rows), infeasibility_count


def summarize(tr, b, terminal):
    cash = float(tr.reward_aud.sum())
    end_energy = float(tr.energy_mwh.iloc[-1])
    mark = terminal * (end_energy - b.initial_mwh)
    net_val = cash + mark
    
    curtailed = float((tr.curtailed_mw * DT).sum())
    charge_mwh = float((tr.charge_mw * DT).sum())
    discharge_mwh = float((tr.discharge_mw * DT).sum())
    act_mwh = float(tr.activation_energy_mwh.sum())
    efc = (charge_mwh + discharge_mwh + act_mwh) / (2.0 * b.capacity_mwh)
    wear = float(tr.degradation_aud.sum())
    
    # Spike intervals (price >= $1,000/MWh) discharge capture
    spike_mask = tr.price >= 1000.0
    spike_count = int(spike_mask.sum())
    if spike_count > 0:
        spike_dis_mwh = float((tr.loc[spike_mask, "discharge_mw"] * DT).sum())
        max_possible_spike_mwh = float(spike_count * b.power_mw * DT)
        spike_capture_pct = (spike_dis_mwh / max_possible_spike_mwh) * 100.0 if max_possible_spike_mwh > 0 else 0.0
    else:
        spike_dis_mwh = 0.0
        spike_capture_pct = 0.0
        
    return dict(
        net_value=net_val,
        cash=cash,
        mark=mark,
        curtailed_mwh=curtailed,
        efc=efc,
        wear_aud=wear,
        spike_dis_mwh=spike_dis_mwh,
        spike_capture_pct=spike_capture_pct,
    )


def evaluate_regime(name, market_file, train_end, test_start, market_cap):
    print(f"\n=======================================================", flush=True)
    print(f"EVALUATING REGIME: {name.upper()}", flush=True)
    print(f"=======================================================", flush=True)
    frame = pd.read_csv(market_file)
    frame.timestamp = pd.to_datetime(frame.timestamp)
    terminal = float(frame.RRP.iloc[:train_end].median())
    
    rng = np.random.default_rng(1701)
    activation = (rng.uniform(size=2016) < 0.010416666666666666).astype(float)
    b = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    
    # 1. Passive Solar
    tr_passive = run_passive_solar(frame, b, test_start)
    res_passive = summarize(tr_passive, b, terminal)
    passive_val = res_passive["net_value"]
    print(f"Passive Solar Value: AUD {passive_val:,.2f}", flush=True)
    
    # 2. Predictive Cubes
    print("Generating Persistence cube...", flush=True)
    persist_cube = generate_persistence_cube(frame, test_start)
    print("Training LightGBM...", flush=True)
    lgb_cube = train_lightgbm_cube(frame, train_end, test_start)
    
    # 3. Simulate Ablation Policies
    print("Simulating clean ablation policies...", flush=True)
    
    # A. Deterministic Baselines
    tr_persist, inf_persist = run_deterministic_mpc(frame, persist_cube, b, terminal, activation, test_start, reserve_limit=0.0)
    tr_lgb, inf_lgb = run_deterministic_mpc(frame, lgb_cube, b, terminal, activation, test_start, reserve_limit=0.0)
    
    # B. Simple 2-Band Price-Contingent Bidding
    tr_simple, inf_simple = run_bidding_sim(
        frame, lgb_cube, persist_cube, b, terminal, activation, test_start,
        bidding_mode="simple_contingent", reserve_limit=0.0, market_cap_aud=market_cap
    )
    
    # C. AEMO 20-Band Convex BDU Bidding
    tr_multiband, inf_multi = run_bidding_sim(
        frame, lgb_cube, persist_cube, b, terminal, activation, test_start,
        bidding_mode="multiband_convex", reserve_limit=0.0, market_cap_aud=market_cap
    )
    
    # D. Uncertainty-Gated 20-Band BDU Bidding
    tr_ugated, inf_ugated = run_bidding_sim(
        frame, lgb_cube, persist_cube, b, terminal, activation, test_start,
        bidding_mode="uncertainty_gated", reserve_limit=0.0, market_cap_aud=market_cap
    )
    
    # E. Joint Reserve-Aware 20-Band BDU Bidding (co-optimized R6 <= 4 MW)
    tr_joint, inf_joint = run_bidding_sim(
        frame, lgb_cube, persist_cube, b, terminal, activation, test_start,
        bidding_mode="multiband_convex", reserve_limit=4.0, market_cap_aud=market_cap
    )
    
    res_simple = summarize(tr_simple, b, terminal)
    simple_val = res_simple["net_value"]
    
    policies = [
        ("Passive Solar Reference", tr_passive, 0),
        ("Persistence MPC (Point Forecast)", tr_persist, inf_persist),
        ("LightGBM MPC (Point Forecast)", tr_lgb, inf_lgb),
        ("LightGBM + Simple 2-Band Bid", tr_simple, inf_simple),
        ("LightGBM + AEMO 20-Band BDU", tr_multiband, inf_multi),
        ("Uncertainty-Gated 20-Band BDU", tr_ugated, inf_ugated),
        ("Joint Reserve-Aware 20-Band BDU", tr_joint, inf_joint),
    ]
    
    records = []
    for label, tr, infeas in policies:
        res = summarize(tr, b, terminal)
        gap_passive = res["net_value"] - passive_val
        gap_simple = res["net_value"] - simple_val
        print(
            f"{label:34s} | Net: AUD {res['net_value']:10,.2f} | Gap vs Pass: AUD {gap_passive:10,.2f} | "
            f"vs Simple: AUD {gap_simple:9,.2f} | Cycles: {res['efc']:4.2f} | Spike Cap: {res['spike_capture_pct']:4.1f}% | Infeas: {infeas}",
            flush=True,
        )
        records.append(dict(
            Regime=name,
            Method=label,
            Net_Value_AUD=res["net_value"],
            Gap_vs_Passive_AUD=gap_passive,
            Gap_vs_Simple_Bid_AUD=gap_simple,
            Cash_AUD=res["cash"],
            Inventory_Mark_AUD=res["mark"],
            Total_Curtail_MWh=res["curtailed_mwh"],
            Full_Cycles=res["efc"],
            Wear_Cost_AUD=res["wear_aud"],
            Spike_Discharge_MWh=res["spike_dis_mwh"],
            Spike_Capture_Pct=res["spike_capture_pct"],
            Infeasibility_Count=infeas,
        ))
        
    return records


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    
    # 1. October 2026 (Calm Normal) - Cap 23,200 AUD/MWh
    r1 = evaluate_regime(
        "October 2026 (Calm)",
        ROOT / "reports/mechanism_replication/calendar_01/market.csv",
        train_end=4032,
        test_start=6048,
        market_cap=MARKET_CAP_2026_AUD,
    )
    all_results.extend(r1)
    
    # 2. July 2025 (Winter Negative) - Cap 20,300 AUD/MWh
    r2 = evaluate_regime(
        "July 2025 (Winter Negative)",
        ROOT / "data/expanded/reserve_validation_2025_07/market.csv",
        train_end=4032,
        test_start=6048,
        market_cap=MARKET_CAP_2025_AUD,
    )
    all_results.extend(r2)
    
    # 3. December 2025 (Extreme Spikes) - Cap 20,300 AUD/MWh
    r3 = evaluate_regime(
        "December 2025 (Extreme Spikes)",
        ROOT / "data/expanded/december_stress/market.csv",
        train_end=4032,
        test_start=8064,
        market_cap=MARKET_CAP_2025_AUD,
    )
    all_results.extend(r3)
    
    df_all = pd.DataFrame(all_results)
    df_all.to_csv(OUT_DIR / "v9_bidding_ablation_table.csv", index=False)
    with open(OUT_DIR / "v9_bidding_ablation_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
        
    print(f"\nAll results saved to {OUT_DIR / 'v9_bidding_ablation_table.csv'}")


if __name__ == "__main__":
    main()
