"""Distributionally Robust Safe Policy Improvement (DR-SPI) and IESS BDU Bidding Study.

Evaluates:
1. Passive Solar Reference
2. Persistence + Recourse MPC
3. Standard LightGBM (MSE) + Recourse MPC
4. Quantile Extreme-Value LightGBM (EV-LGBM, tau=0.90) + Recourse MPC
5. Standard SPI Meta-Selector (Base: Persistence)
6. Distributionally Robust SPI (DR-SPI) with Wasserstein Ambiguity Hurdle
7. Full AEMO IESS 20-Band BDU DR-SPI Bidding Controller (cleared via simulated NEMDE)

Across 3 NEM Market Regimes:
- October 2026 (Calm Normal)
- July 2025 (Winter Negative-Price)
- December 2025 (Summer Extreme Spikes up to $14,001/MWh)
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
from solar_bidding.bdu_bidding import construct_bdu_bid_from_target, clear_bdu_bid

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/distributionally_robust_study"


def execute_recourse_joint(b, initial, control, price, reserve_price, solar, activation):
    """Execute joint control with closed-loop solar curtailment recourse."""
    c, d, f_planned, _, _, r = np.asarray(control, dtype=float)
    c, d, r = [0.0 if abs(v) < 1e-7 else float(v) for v in (c, d, r)]
    
    headroom_curtail = max(0.0, solar + d - c + r - b.connection_mw)
    if price >= 0:
        curtailed = min(solar, headroom_curtail)
        f = curtailed / solar if solar > 1e-6 else 0.0
    else:
        curtailed = max(solar * f_planned, headroom_curtail)
        f = curtailed / solar if solar > 1e-6 else 0.0

    curtailed = float(np.clip(curtailed, 0.0, solar))
    base_export = solar - curtailed + d - c
    
    activation_mwh = r * activation * DT
    nominal = initial + b.eta_charge * c * DT - d * DT / b.eta_discharge
    energy = nominal - activation_mwh / b.eta_discharge
    
    base_cash = price * base_export * DT
    activation_cash = price * activation_mwh
    capacity_cash = reserve_price * r * DT
    wear = b.degradation_aud_mwh * ((c + d) * DT + activation_mwh)
    
    return dict(
        energy_before_mwh=initial,
        energy_mwh=float(np.clip(energy, 0, b.capacity_mwh)),
        charge_mw=c,
        discharge_mw=d,
        enabled_reserve_mw=r,
        curtail_fraction=f,
        curtailed_mw=curtailed,
        base_export_mw=base_export,
        mean_export_mw=base_export + r * activation,
        peak_export_mw=base_export + r,
        price=price,
        reserve_price=reserve_price,
        solar_mw=solar,
        activation_fraction=activation,
        activation_energy_mwh=activation_mwh,
        base_energy_cash_aud=base_cash,
        activation_energy_cash_aud=activation_cash,
        capacity_cash_aud=capacity_cash,
        degradation_aud=wear,
        reward_aud=base_cash + activation_cash + capacity_cash - wear,
    )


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


def train_lightgbm_cubes(frame, train_end, test_start, horizon=72, test_len=2016):
    """Train both Standard (MSE) and Extreme-Value Quantile (tau=0.90) LightGBM models."""
    origins = np.arange(max(LAGS), train_end - horizon + 1)
    X = feature_matrix(frame, origins)
    
    persist_rrp = frame.RRP.to_numpy()[origins - 1][:, None]
    y_rrp = frame.RRP.to_numpy()[origins[:, None] + np.arange(horizon)] - persist_rrp
    y_r6 = frame.RAISE6SECRRP.to_numpy()[origins[:, None] + np.arange(horizon)]
    y_solar = frame.solar_mw.to_numpy()[origins[:, None] + np.arange(horizon)]
    
    std_models, ev_models, r6_models, solar_models = [], [], [], []
    for h in range(horizon):
        # 1. Standard MSE Model
        m_std = lgb.LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.05, objective="regression", random_state=42, verbose=-1, n_jobs=-1)
        m_std.fit(X, y_rrp[:, h])
        std_models.append(m_std)
        
        # 2. Extreme-Value Quantile Model (tau=0.90)
        m_ev = lgb.LGBMRegressor(n_estimators=30, max_depth=4, learning_rate=0.05, objective="quantile", alpha=0.90, random_state=42, verbose=-1, n_jobs=-1)
        m_ev.fit(X, y_rrp[:, h])
        ev_models.append(m_ev)
        
        # 3. Reserve and Solar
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
    
    std_cube = np.zeros((test_len, horizon, 3))
    ev_cube = np.zeros((test_len, horizon, 3))
    
    for h in range(horizon):
        p_std = persist_test[:, 0] + std_models[h].predict(X_test)
        p_ev = persist_test[:, 0] + ev_models[h].predict(X_test)
        r6_pred = np.maximum(r6_models[h].predict(X_test), 0.0)
        solar_pred = np.clip(solar_models[h].predict(X_test), 0.0, 20.0)
        
        std_cube[:, h, 0] = np.clip(p_std, floor_p, 20300.0)
        std_cube[:, h, 1] = r6_pred
        std_cube[:, h, 2] = solar_pred
        
        ev_cube[:, h, 0] = np.clip(p_ev, floor_p, 20300.0)
        ev_cube[:, h, 1] = r6_pred
        ev_cube[:, h, 2] = solar_pred
        
    return std_cube, ev_cube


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


def run_regime_sim(frame, points, b, terminal, activation, test_start, test_len=2016):
    """Run rolling MPC with recourse."""
    energy = b.initial_mwh
    rows = []
    
    for i in range(test_len):
        t = test_start + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        
        paths = points[i : i + 1, :72, :].copy()
        plan = solve_joint(b, energy, paths, terminal, reserve_limit=4.0)
        control = plan.controls[0].copy()
        
        row = execute_recourse_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
        row["timestamp"] = str(frame.timestamp.iloc[t])
        row["policy_executed"] = "mpc"
        rows.append(row)
        energy = row["energy_mwh"]
        
    return pd.DataFrame(rows)


def run_dr_spi_selector(
    frame,
    cand_cube,
    base_cube,
    ev_cube,
    b,
    terminal,
    activation,
    test_start,
    test_len=2016,
    epsilon=0.15,
    kappa=0.20,
    enable_bdu_bidding=False,
):
    """Run Distributionally Robust Safe Policy Improvement (DR-SPI) with optional BDU clearing.
    
    Parameters:
    - cand_cube: predictive paths (LightGBM)
    - base_cube: baseline paths (Persistence)
    - ev_cube: extreme-value quantile paths (tau=0.90)
    - epsilon: Wasserstein ambiguity radius for horizon price dispersion
    - kappa: epistemic model disagreement weight
    - enable_bdu_bidding: if True, converts target action to 20-band AEMO BDU bid and clears via NEMDE
    """
    energy = b.initial_mwh
    rows = []
    
    eta_rt = b.eta_charge * b.eta_discharge
    tau_0 = 2.0 * b.degradation_aud_mwh / eta_rt
    
    cand_executed_count = 0
    base_executed_count = 0
    infeasibility_count = 0
    
    for i in range(test_len):
        t = test_start + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        
        cand_path = cand_cube[i : i + 1, :72, :].copy()
        pred_p = cand_path[0, :, 0]
        
        # 1. Arbitrage spread over horizon
        max_p = float(np.max(pred_p))
        min_p = float(np.min(pred_p))
        pred_spread = max_p * b.eta_discharge - min_p / b.eta_charge
        
        # 2. Distributionally Robust Wasserstein Hurdle
        # Dual formulation adds ambiguity penalty proportional to empirical horizon dispersion
        prev_p = float(frame.RRP.iloc[t - 1])
        horizon_sigma = float(np.std(pred_p))
        disagreement = float(np.mean(np.abs(pred_p - prev_p)))
        dr_hurdle = tau_0 + kappa * disagreement + epsilon * horizon_sigma
        
        # 3. Decision Gating
        is_advantageous = (pred_spread >= dr_hurdle)
        
        # Solve candidates
        plan_cand = solve_joint(b, energy, cand_path, terminal, reserve_limit=4.0)
        cand_ctrl = plan_cand.controls[0].copy()
        
        if is_advantageous:
            control = cand_ctrl
            executed = "candidate"
            cand_executed_count += 1
        else:
            base_path = base_cube[i : i + 1, :72, :].copy()
            plan_base = solve_joint(b, energy, base_path, terminal, reserve_limit=4.0)
            control = plan_base.controls[0].copy()
            executed = "baseline"
            base_executed_count += 1
            
        # 4. Spike Apex & Headroom Preservation using Extreme-Value Quantile
        ev_path = ev_cube[i : i + 1, :72, :].copy()
        ev_max_p = float(np.max(ev_path[0, :, 0]))
        
        # If imminent spike is detected (> $1,000) but current price is moderate, throttle discharge
        if ev_max_p >= 1000.0 and actual_p < 500.0:
            control[1] = 0.0  # cancel premature discharge
        elif ev_max_p >= 5000.0 and actual_p >= 1000.0 and actual_p < 0.70 * ev_max_p:
            control[1] = min(control[1], 5.0)  # throttle to 50% power to preserve SOC for the apex
            
        # 5. Optional AEMO IESS 20-Band BDU Bidding and Simulated NEMDE Clearing
        if enable_bdu_bidding:
            target_c = control[0]
            target_d = control[1]
            bdu_bid = construct_bdu_bid_from_target(
                target_charge_mw=target_c,
                target_discharge_mw=target_d,
                predicted_price=float(pred_p[0]),
                current_energy_mwh=energy,
                capacity_mwh=b.capacity_mwh,
                power_mw=b.power_mw,
                eta_charge=b.eta_charge,
                eta_discharge=b.eta_discharge,
                headroom_price_hurdle=dr_hurdle,
                spike_threshold_aud=1000.0,
            )
            # Clear bid against realized spot price
            cleared_c, cleared_d = clear_bdu_bid(bdu_bid, spot_price=actual_p)
            
            # Check physical energy constraints
            max_c_phys = (b.capacity_mwh - energy) / (b.eta_charge * DT)
            max_d_phys = (energy * b.eta_discharge) / DT
            if cleared_c > max_c_phys + 1e-4 or cleared_d > max_d_phys + 1e-4:
                infeasibility_count += 1
                
            control[0] = cleared_c
            control[1] = cleared_d
            
        # 6. Closed-loop solar curtailment recourse
        row = execute_recourse_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
        row["timestamp"] = str(frame.timestamp.iloc[t])
        row["policy_executed"] = executed
        row["pred_spread"] = pred_spread
        row["dr_hurdle"] = dr_hurdle
        rows.append(row)
        energy = row["energy_mwh"]
        
    df = pd.DataFrame(rows)
    return df, cand_executed_count, base_executed_count, infeasibility_count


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


def evaluate_regime(name, market_file, train_end, test_start):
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
    print("Training LightGBM (Standard + Quantile EV)...", flush=True)
    std_cube, ev_cube = train_lightgbm_cubes(frame, train_end, test_start)
    
    # 3. Simulate policies
    print("Simulating candidate policies...", flush=True)
    
    # Standard controllers
    tr_persist = run_regime_sim(frame, persist_cube, b, terminal, activation, test_start)
    tr_std_lgb = run_regime_sim(frame, std_cube, b, terminal, activation, test_start)
    tr_ev_lgb = run_regime_sim(frame, ev_cube, b, terminal, activation, test_start)
    
    # SPI Meta-Selectors
    # Standard SPI
    tr_spi, c_cnt, b_cnt, _ = run_dr_spi_selector(
        frame, std_cube, persist_cube, ev_cube, b, terminal, activation, test_start,
        epsilon=0.0, kappa=0.25, enable_bdu_bidding=False
    )
    spi_cand_pct = (c_cnt / 2016.0) * 100.0
    
    # Distributionally Robust SPI (DR-SPI)
    tr_dr_spi, c_cnt_dr, b_cnt_dr, _ = run_dr_spi_selector(
        frame, std_cube, persist_cube, ev_cube, b, terminal, activation, test_start,
        epsilon=0.15, kappa=0.20, enable_bdu_bidding=False
    )
    dr_spi_cand_pct = (c_cnt_dr / 2016.0) * 100.0
    
    # AEMO IESS 20-Band BDU DR-SPI Bidding Controller
    tr_bdu, c_cnt_bdu, b_cnt_bdu, infeas_bdu = run_dr_spi_selector(
        frame, std_cube, persist_cube, ev_cube, b, terminal, activation, test_start,
        epsilon=0.15, kappa=0.20, enable_bdu_bidding=True
    )
    bdu_cand_pct = (c_cnt_bdu / 2016.0) * 100.0
    
    policies = [
        ("Passive Solar Reference", tr_passive, 0.0, 0),
        ("Persistence + Recourse", tr_persist, 0.0, 0),
        ("Standard LightGBM + Recourse", tr_std_lgb, 100.0, 0),
        ("Quantile EV-LGBM + Recourse", tr_ev_lgb, 100.0, 0),
        ("Standard SPI Meta-Selector", tr_spi, spi_cand_pct, 0),
        ("Distributionally Robust SPI", tr_dr_spi, dr_spi_cand_pct, 0),
        ("AEMO IESS BDU DR-SPI (20-Band)", tr_bdu, bdu_cand_pct, infeas_bdu),
    ]
    
    records = []
    for label, tr, cand_pct, infeas in policies:
        res = summarize(tr, b, terminal)
        gap = res["net_value"] - passive_val
        print(f"{label:34s} | Net: AUD {res['net_value']:10,.2f} | Gap: AUD {gap:10,.2f} | Cycles: {res['efc']:4.2f} | Spike Cap: {res['spike_capture_pct']:4.1f}% | Infeas: {infeas}", flush=True)
        records.append(dict(
            Regime=name,
            Method=label,
            Net_Value_AUD=res["net_value"],
            Gap_vs_Passive_AUD=gap,
            Cash_AUD=res["cash"],
            Inventory_Mark_AUD=res["mark"],
            Total_Curtail_MWh=res["curtailed_mwh"],
            Full_Cycles=res["efc"],
            Wear_Cost_AUD=res["wear_aud"],
            Candidate_Exec_Pct=cand_pct,
            Spike_Discharge_MWh=res["spike_dis_mwh"],
            Spike_Capture_Pct=res["spike_capture_pct"],
            BDU_Infeasibility_Count=infeas,
        ))
        
    return records


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    
    # 1. October 2026 (Calm Normal)
    r1 = evaluate_regime(
        "October 2026 (Calm)",
        ROOT / "reports/mechanism_replication/calendar_01/market.csv",
        train_end=4032,
        test_start=6048,
    )
    all_results.extend(r1)
    
    # 2. July 2025 (Winter Negative)
    r2 = evaluate_regime(
        "July 2025 (Winter Negative)",
        ROOT / "data/expanded/reserve_validation_2025_07/market.csv",
        train_end=4032,
        test_start=6048,
    )
    all_results.extend(r2)
    
    # 3. December 2025 (Extreme Spikes)
    r3 = evaluate_regime(
        "December 2025 (Extreme Spikes)",
        ROOT / "data/expanded/december_stress/market.csv",
        train_end=4032,
        test_start=8064,
    )
    all_results.extend(r3)
    
    df_all = pd.DataFrame(all_results)
    df_all.to_csv(OUT_DIR / "bdu_dr_spi_table.csv", index=False)
    with open(OUT_DIR / "bdu_dr_spi_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
        
    print(f"\nAll results saved to {OUT_DIR / 'bdu_dr_spi_table.csv'}")


if __name__ == "__main__":
    main()
