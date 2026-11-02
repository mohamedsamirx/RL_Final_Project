"""Comprehensive research investigation and method enhancements study.

Evaluates:
1. Passive solar baseline.
2. Original Joint MPC (Ridge + open-loop curtailment + $1 wear).
3. Ridge with Closed-Loop Recourse Curtailment.
4. Persistence with Closed-Loop Recourse Curtailment.
5. LightGBM (Floor-Aware GBDT) with Open-Loop Curtailment.
6. LightGBM with Closed-Loop Recourse Curtailment.
7. LightGBM + Recourse + Calibrated Degradation ($15/MWh).
8. Safe Policy Improvement (Passive-Solar-Guarded MPC).
"""
import time
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import solve_joint, execute_joint
from solar_bidding.forecast import feature_matrix, LAGS

ROOT = Path(__file__).resolve().parents[1]
MARKET_CSV = ROOT / "reports/mechanism_replication/calendar_01/market.csv"
FORECAST_NPZ = ROOT / "reports/mechanism_replication/calendar_01/forecast.npz"
ACTIVATION_CSV = ROOT / "reports/mechanism_replication/calendar_01/activation_paths.csv"
OUT_DIR = ROOT / "reports/research_enhancements"


def execute_recourse_joint(b, initial, control, price, reserve_price, solar, activation):
    """Execute joint decision with closed-loop solar curtailment recourse.
    
    Battery charging, discharging, and reserve commitment are strictly executed as planned.
    Solar curtailment is adjusted as real-time recourse:
    - If price >= 0: curtail only as necessary to enforce connection headroom (no voluntary solar dumping).
    - If price < 0: allow economic curtailment to avoid paying negative price penalties.
    """
    c, d, f_planned, _, _, r = np.asarray(control, dtype=float)
    c, d, r = [0.0 if abs(v) < 1e-7 else float(v) for v in (c, d, r)]
    
    # Recourse rule for curtailment:
    headroom_curtail = max(0.0, solar + d - c + r - b.connection_mw)
    if price >= 0:
        curtailed = min(solar, headroom_curtail)
        f = curtailed / solar if solar > 1e-6 else 0.0
    else:
        # At negative prices, economic curtailment is beneficial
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


def train_lightgbm_forecaster(frame, train_end=4032, horizon=72):
    """Fit multi-horizon LightGBM regressors for RRP (delta), RAISE6, and solar."""
    print("Fitting multi-horizon LightGBM models on training window...", flush=True)
    t0 = time.perf_counter()
    origins = np.arange(max(LAGS), train_end - horizon + 1)
    X = feature_matrix(frame, origins)
    
    # RRP delta over persistence
    persist_rrp = frame.RRP.to_numpy()[origins - 1][:, None]
    y_rrp = frame.RRP.to_numpy()[origins[:, None] + np.arange(horizon)] - persist_rrp
    
    # RAISE6 and solar direct
    y_r6 = frame.RAISE6SECRRP.to_numpy()[origins[:, None] + np.arange(horizon)]
    y_solar = frame.solar_mw.to_numpy()[origins[:, None] + np.arange(horizon)]
    
    rrp_models, r6_models, solar_models = [], [], []
    for h in range(horizon):
        m_p = lgb.LGBMRegressor(n_estimators=40, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_p.fit(X, y_rrp[:, h])
        rrp_models.append(m_p)
        
        m_q = lgb.LGBMRegressor(n_estimators=30, max_depth=3, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_q.fit(X, y_r6[:, h])
        r6_models.append(m_q)
        
        m_s = lgb.LGBMRegressor(n_estimators=40, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_s.fit(X, y_solar[:, h])
        solar_models.append(m_s)
        
    print(f"LightGBM models fitted in {time.perf_counter() - t0:.2f}s", flush=True)
    return rrp_models, r6_models, solar_models


def generate_lgbm_cube(frame, rrp_models, r6_models, solar_models, start=6048, horizon=72):
    """Generate forecast cube for evaluation intervals."""
    test_origins = np.arange(start, len(frame))
    X_test = feature_matrix(frame, test_origins)
    persist_rrp = frame.RRP.to_numpy()[test_origins - 1][:, None]
    
    cube = np.zeros((len(test_origins), horizon, 3))
    for h in range(horizon):
        # Predict price delta, add persistence, enforce non-negative floor
        p_pred = persist_rrp[:, 0] + rrp_models[h].predict(X_test)
        cube[:, h, 0] = np.maximum(p_pred, 0.0)
        
        # Reserve price
        q_pred = r6_models[h].predict(X_test)
        cube[:, h, 1] = np.maximum(q_pred, 0.0)
        
        # Solar
        s_pred = solar_models[h].predict(X_test)
        cube[:, h, 2] = np.clip(s_pred, 0.0, 20.0)
        
    return cube


def generate_persistence_cube(frame, start=6048, horizon=72):
    """Generate persistence forecast cube."""
    test_origins = np.arange(start, len(frame))
    cube = np.zeros((len(test_origins), horizon, 3))
    for i, t in enumerate(test_origins):
        prev_p = max(0.0, float(frame.RRP.iloc[t - 1]))
        prev_q = max(0.0, float(frame.RAISE6SECRRP.iloc[t - 1]))
        cube[i, :, 0] = prev_p
        cube[i, :, 1] = prev_q
        # Solar diurnal: use t-288 if available, else recent
        if t >= 288:
            cube[i, :, 2] = np.clip(frame.solar_mw.iloc[t - 288 : t - 288 + horizon].to_numpy(), 0, 20)
        else:
            cube[i, :, 2] = float(frame.solar_mw.iloc[t - 1])
    return cube


def run_simulation(frame, points, b, terminal, activation, mode="openloop", reserve_limit=4.0, passive_guard=False):
    """Simulate rolling MPC over test week."""
    start = 6048
    n_intervals = len(frame) - start
    energy = b.initial_mwh
    rows = []
    
    for i in range(n_intervals):
        t = start + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        
        paths = points[i : i + 1, :72, :].copy()
        
        # Solve rolling MPC
        plan = solve_joint(b, energy, paths, terminal, reserve_limit=reserve_limit)
        control = plan.controls[0].copy()
        
        # Passive guard check: if passive guard enabled, verify if planned action beats passive
        if passive_guard:
            # Check if expected arbitrage spread clears hurdle:
            min_p = paths[0, :, 0].min()
            max_p = paths[0, :, 0].max()
            hurdle = 2.0 * b.degradation_aud_mwh / (b.eta_charge * b.eta_discharge)
            if max_p - min_p < hurdle:
                # Spread doesn't cover degradation and round-trip efficiency: idle the battery
                control[0] = 0.0  # charge
                control[1] = 0.0  # discharge
                control[5] = 0.0  # reserve
        
        # Execute action
        if mode == "openloop":
            row = execute_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
        elif mode == "recourse":
            row = execute_recourse_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
        else:
            raise ValueError(f"Unknown mode: {mode}")
            
        row["timestamp"] = str(frame.timestamp.iloc[t])
        rows.append(row)
        energy = row["energy_mwh"]
        
    tr = pd.DataFrame(rows)
    return tr


def run_passive_solar(frame, b, terminal):
    """Calculate exact passive solar baseline."""
    start = 6048
    part = frame.iloc[start:].copy()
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


def summarize_trajectory(tr, b, terminal):
    """Reconcile all cash and marked value metrics."""
    cash = float(tr.reward_aud.sum())
    end_energy = float(tr.energy_mwh.iloc[-1])
    mark = terminal * (end_energy - b.initial_mwh)
    net_value = cash + mark
    
    # Solar accounting
    total_solar = float((tr.solar_mw * DT).sum())
    total_curtailed = float((tr.curtailed_mw * DT).sum())
    total_export = float((tr.base_export_mw * DT).sum())
    
    # Headroom vs planned curtailment
    headroom_needed = np.maximum(0.0, tr.solar_mw + tr.discharge_mw - tr.charge_mw + tr.enabled_reserve_mw - b.connection_mw)
    headroom_mwh = float((headroom_needed * DT).sum())
    extra_curtail_mwh = max(0.0, total_curtailed - headroom_mwh)
    
    # Battery throughput & cycling
    charge_mwh = float((tr.charge_mw * DT).sum())
    discharge_mwh = float((tr.discharge_mw * DT).sum())
    act_mwh = float(tr.activation_energy_mwh.sum())
    total_throughput = charge_mwh + discharge_mwh + act_mwh
    efc = total_throughput / (2.0 * b.capacity_mwh)
    
    wear = float(tr.degradation_aud.sum())
    base_cash = float(tr.base_energy_cash_aud.sum())
    cap_cash = float(tr.capacity_cash_aud.sum())
    act_cash = float(tr.activation_energy_cash_aud.sum())
    
    return dict(
        net_value_aud=net_value,
        cash_aud=cash,
        inventory_mark_aud=mark,
        base_cash_aud=base_cash,
        capacity_cash_aud=cap_cash,
        activation_cash_aud=act_cash,
        degradation_aud=wear,
        final_energy_mwh=end_energy,
        total_solar_mwh=total_solar,
        total_export_mwh=total_export,
        total_curtailed_mwh=total_curtailed,
        headroom_curtailed_mwh=headroom_mwh,
        extra_curtailed_mwh=extra_curtail_mwh,
        battery_throughput_mwh=total_throughput,
        equivalent_full_cycles=efc,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(MARKET_CSV)
    frame.timestamp = pd.to_datetime(frame.timestamp)
    terminal = float(frame.RRP.iloc[:4032].median())
    
    with np.load(FORECAST_NPZ) as z:
        ridge_points = z["points"].copy()
        
    act_df = pd.read_csv(ACTIVATION_CSV)
    activation_1701 = act_df["iid_1701"].to_numpy()
    
    b_standard = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    b_wear15 = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=15.0, connection_mw=15.0)
    b_wear25 = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=25.0, connection_mw=15.0)

    # 1. Passive solar baseline
    print("\n--- 1. Passive Solar Reference ---")
    tr_passive = run_passive_solar(frame, b_standard, terminal)
    res_passive = summarize_trajectory(tr_passive, b_standard, terminal)
    passive_val = res_passive["net_value_aud"]
    print(f"Passive Solar Value: AUD {passive_val:,.2f}")
    
    # 2. Original Baseline Joint MPC (Ridge + open-loop)
    print("\n--- 2. Original Joint MPC (Ridge + Open-Loop Curtailment) ---")
    tr_joint_orig = run_simulation(frame, ridge_points, b_standard, terminal, activation_1701, mode="openloop")
    res_joint_orig = summarize_trajectory(tr_joint_orig, b_standard, terminal)
    print(f"Original Joint MPC Value: AUD {res_joint_orig['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_joint_orig['net_value_aud'] - passive_val:,.2f})")
    
    # 3. Ridge + Recourse Curtailment
    print("\n--- 3. Ridge + Closed-Loop Recourse Curtailment ---")
    tr_ridge_rec = run_simulation(frame, ridge_points, b_standard, terminal, activation_1701, mode="recourse")
    res_ridge_rec = summarize_trajectory(tr_ridge_rec, b_standard, terminal)
    print(f"Ridge Recourse MPC Value: AUD {res_ridge_rec['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_ridge_rec['net_value_aud'] - passive_val:,.2f})")
    
    # 4. Persistence Forecast + Recourse Curtailment
    print("\n--- 4. Persistence Forecast + Recourse Curtailment ---")
    persist_points = generate_persistence_cube(frame)
    tr_persist_rec = run_simulation(frame, persist_points, b_standard, terminal, activation_1701, mode="recourse")
    res_persist_rec = summarize_trajectory(tr_persist_rec, b_standard, terminal)
    print(f"Persistence Recourse MPC Value: AUD {res_persist_rec['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_persist_rec['net_value_aud'] - passive_val:,.2f})")
    
    # 5. Train LightGBM Forecaster & Generate Cube
    print("\n--- 5. Training LightGBM Forecaster ---")
    p_m, q_m, s_m = train_lightgbm_forecaster(frame)
    lgb_points = generate_lgbm_cube(frame, p_m, q_m, s_m)
    
    # 5a. LightGBM + Open-Loop Curtailment
    print("\n--- 5a. LightGBM + Open-Loop Curtailment ---")
    tr_lgb_open = run_simulation(frame, lgb_points, b_standard, terminal, activation_1701, mode="openloop")
    res_lgb_open = summarize_trajectory(tr_lgb_open, b_standard, terminal)
    print(f"LightGBM Open-Loop Value: AUD {res_lgb_open['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_lgb_open['net_value_aud'] - passive_val:,.2f})")
    
    # 5b. LightGBM + Recourse Curtailment
    print("\n--- 5b. LightGBM + Closed-Loop Recourse Curtailment ---")
    tr_lgb_rec = run_simulation(frame, lgb_points, b_standard, terminal, activation_1701, mode="recourse")
    res_lgb_rec = summarize_trajectory(tr_lgb_rec, b_standard, terminal)
    print(f"LightGBM Recourse Value: AUD {res_lgb_rec['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_lgb_rec['net_value_aud'] - passive_val:,.2f})")
    
    # 6. LightGBM + Recourse + Calibrated Wear ($15/MWh)
    print("\n--- 6. LightGBM + Recourse + Calibrated Wear ($15/MWh) ---")
    tr_lgb_w15 = run_simulation(frame, lgb_points, b_wear15, terminal, activation_1701, mode="recourse")
    res_lgb_w15 = summarize_trajectory(tr_lgb_w15, b_wear15, terminal)
    print(f"LightGBM Wear$15 Value: AUD {res_lgb_w15['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_lgb_w15['net_value_aud'] - passive_val:,.2f})")

    # 7. LightGBM + Recourse + Calibrated Wear ($25/MWh)
    print("\n--- 7. LightGBM + Recourse + Calibrated Wear ($25/MWh) ---")
    tr_lgb_w25 = run_simulation(frame, lgb_points, b_wear25, terminal, activation_1701, mode="recourse")
    res_lgb_w25 = summarize_trajectory(tr_lgb_w25, b_wear25, terminal)
    print(f"LightGBM Wear$25 Value: AUD {res_lgb_w25['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_lgb_w25['net_value_aud'] - passive_val:,.2f})")

    # 8. Safe Policy Improvement (Passive-Solar-Guarded MPC) with LightGBM
    print("\n--- 8. Safe Passive-Guarded MPC with LightGBM ---")
    tr_lgb_guard = run_simulation(frame, lgb_points, b_wear15, terminal, activation_1701, mode="recourse", passive_guard=True)
    res_lgb_guard = summarize_trajectory(tr_lgb_guard, b_wear15, terminal)
    print(f"Passive-Guarded MPC Value: AUD {res_lgb_guard['net_value_aud']:,.2f} (Gap vs Passive: AUD {res_lgb_guard['net_value_aud'] - passive_val:,.2f})")

    # Compile Comparison Table
    experiments = [
        ("Passive Solar Reference", res_passive),
        ("Original Joint MPC (Ridge, open-loop)", res_joint_orig),
        ("Ridge + Recourse Curtailment", res_ridge_rec),
        ("Persistence + Recourse Curtailment", res_persist_rec),
        ("LightGBM + Open-Loop Curtailment", res_lgb_open),
        ("LightGBM + Recourse Curtailment", res_lgb_rec),
        ("LightGBM + Recourse + Wear $15", res_lgb_w15),
        ("LightGBM + Recourse + Wear $25", res_lgb_w25),
        ("Safe Passive-Guarded MPC (Wear $15)", res_lgb_guard),
    ]
    
    rows_comp = []
    for name, r in experiments:
        gap = r["net_value_aud"] - passive_val
        rows_comp.append(dict(
            Method=name,
            Net_Value_AUD=r["net_value_aud"],
            Gap_vs_Passive_AUD=gap,
            Cash_AUD=r["cash_aud"],
            Inventory_Mark_AUD=r["inventory_mark_aud"],
            Extra_Curtail_MWh=r["extra_curtailed_mwh"],
            Total_Curtail_MWh=r["total_curtailed_mwh"],
            Full_Cycles=r["equivalent_full_cycles"],
            Wear_Cost_AUD=r["degradation_aud"],
        ))
        
    df_comp = pd.DataFrame(rows_comp)
    df_comp.to_csv(OUT_DIR / "comparison_table.csv", index=False)
    
    print("\n================ FINAL COMPARISON SUMMARY ================")
    print(df_comp[["Method", "Net_Value_AUD", "Gap_vs_Passive_AUD", "Extra_Curtail_MWh", "Full_Cycles", "Wear_Cost_AUD"]].to_string(index=False))
    
    # Save JSON manifest
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(rows_comp, f, indent=2)
    print(f"\nResults successfully written to {OUT_DIR / 'comparison_table.csv'}")


if __name__ == "__main__":
    main()
