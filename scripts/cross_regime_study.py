"""Cross-regime evaluation of forecasting and control enhancements.

Evaluates 3 distinct market regimes:
1. October 2026: Calm, all-positive prices (max 202 AUD/MWh, min 0.01 AUD/MWh).
2. July 2025: Winter negative-price regime (77 negative price intervals down to -21 AUD/MWh, max 301 AUD/MWh).
3. December 2025: Extreme spike stress (12 intervals > $1,000/MWh, max 14,001 AUD/MWh, 206 negative intervals down to -$1,000/MWh).

Methods compared in each regime:
- Passive Solar Reference
- Original Joint MPC (Ridge + open-loop curtailment)
- Ridge + Closed-Loop Recourse Curtailment
- Persistence + Recourse Curtailment
- LightGBM + Recourse Curtailment
- Safe Passive-Guarded MPC (Wear $15/MWh)
"""
import time
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import solve_joint, execute_joint
from solar_bidding.forecast import DirectRidge, feature_matrix, LAGS

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/cross_regime_study"


def execute_recourse_joint(b, initial, control, price, reserve_price, solar, activation):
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


def train_lightgbm_cube(frame, train_end, test_start, horizon=72):
    """Train multi-horizon LightGBM and generate test cube."""
    origins = np.arange(max(LAGS), train_end - horizon + 1)
    X = feature_matrix(frame, origins)
    
    persist_rrp = frame.RRP.to_numpy()[origins - 1][:, None]
    y_rrp = frame.RRP.to_numpy()[origins[:, None] + np.arange(horizon)] - persist_rrp
    y_r6 = frame.RAISE6SECRRP.to_numpy()[origins[:, None] + np.arange(horizon)]
    y_solar = frame.solar_mw.to_numpy()[origins[:, None] + np.arange(horizon)]
    
    rrp_models, r6_models, solar_models = [], [], []
    for h in range(horizon):
        m_p = lgb.LGBMRegressor(n_estimators=35, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_p.fit(X, y_rrp[:, h])
        rrp_models.append(m_p)
        
        m_q = lgb.LGBMRegressor(n_estimators=25, max_depth=3, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_q.fit(X, y_r6[:, h])
        r6_models.append(m_q)
        
        m_s = lgb.LGBMRegressor(n_estimators=35, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_s.fit(X, y_solar[:, h])
        solar_models.append(m_s)
        
    test_origins = np.arange(test_start, test_start + 2016)
    X_test = feature_matrix(frame, test_origins)
    persist_test = frame.RRP.to_numpy()[test_origins - 1][:, None]
    
    # Observe training price floor
    train_min_p = float(frame.RRP.iloc[:train_end].min())
    floor_p = max(-1000.0, train_min_p)
    
    cube = np.zeros((len(test_origins), horizon, 3))
    for h in range(horizon):
        p_pred = persist_test[:, 0] + rrp_models[h].predict(X_test)
        cube[:, h, 0] = np.clip(p_pred, floor_p, 20300.0)
        cube[:, h, 1] = np.maximum(r6_models[h].predict(X_test), 0.0)
        cube[:, h, 2] = np.clip(solar_models[h].predict(X_test), 0.0, 20.0)
        
    return cube


def generate_persistence_cube(frame, test_start, horizon=72, lam=0.98):
    cube = np.zeros((2016, horizon, 3))
    terminal = float(frame.RRP.iloc[:test_start].median())
    h = np.arange(horizon)
    weights = lam ** h
    for i, t in enumerate(range(test_start, test_start + 2016)):
        prev_p = float(frame.RRP.iloc[t - 1])
        prev_q = float(frame.RAISE6SECRRP.iloc[t - 1])
        cube[i, :, 0] = weights * prev_p + (1.0 - weights) * terminal
        cube[i, :, 1] = max(0.0, prev_q)
        if t >= 288:
            cube[i, :, 2] = np.clip(frame.solar_mw.iloc[t - 288 : t - 288 + horizon].to_numpy(), 0, 20)
        else:
            cube[i, :, 2] = float(frame.solar_mw.iloc[t - 1])
    return cube


def generate_ridge_cube(frame, train_end, test_start, horizon=72):
    ridge = DirectRidge(horizon, alpha=100.0).fit(frame, train_end)
    cube = np.zeros((2016, horizon, 3))
    for i, t in enumerate(range(test_start, test_start + 2016)):
        pred = ridge.predict(frame, t, horizon)
        cube[i] = pred
    return cube


def run_regime_sim(frame, points, b, terminal, activation, test_start, mode="openloop", passive_guard=False):
    energy = b.initial_mwh
    rows = []
    
    for i in range(2016):
        t = test_start + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        
        paths = points[i : i + 1, :72, :].copy()
        plan = solve_joint(b, energy, paths, terminal, reserve_limit=4.0)
        control = plan.controls[0].copy()
        
        if passive_guard:
            min_p = paths[0, :, 0].min()
            max_p = paths[0, :, 0].max()
            hurdle = 2.0 * b.degradation_aud_mwh / (b.eta_charge * b.eta_discharge)
            if max_p - min_p < hurdle:
                control[0] = 0.0
                control[1] = 0.0
                control[5] = 0.0
                
        if mode == "openloop":
            row = execute_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
        elif mode == "recourse":
            row = execute_recourse_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
            
        row["timestamp"] = str(frame.timestamp.iloc[t])
        rows.append(row)
        energy = row["energy_mwh"]
        
    return pd.DataFrame(rows)


def run_passive_solar(frame, b, test_start):
    part = frame.iloc[test_start : test_start + 2016].copy()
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
            price=part.RRP.iloc[i],
            reserve_price=part.RAISE6SECRRP.iloc[i],
            solar_mw=part.solar_mw.iloc[i],
            activation_energy_mwh=0.0,
            degradation_aud=0.0,
            reward_aud=cash.iloc[i],
            timestamp=str(part.timestamp.iloc[i]),
        ))
    return pd.DataFrame(rows)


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
    
    return dict(
        net_value=net_val,
        cash=cash,
        mark=mark,
        curtailed_mwh=curtailed,
        efc=efc,
        wear_aud=wear,
    )


def evaluate_regime(name, market_file, train_end, test_start):
    print(f"\n=======================================================", flush=True)
    print(f"EVALUATING REGIME: {name.upper()}", flush=True)
    print(f"=======================================================", flush=True)
    frame = pd.read_csv(market_file)
    frame.timestamp = pd.to_datetime(frame.timestamp)
    terminal = float(frame.RRP.iloc[:train_end].median())
    
    # Deterministic IID activation path (seed 1701)
    rng = np.random.default_rng(1701)
    activation = (rng.uniform(size=2016) < 0.010416666666666666).astype(float)
    
    b_std = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    b_w15 = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=15.0, connection_mw=15.0)
    
    # 1. Passive Solar
    tr_passive = run_passive_solar(frame, b_std, test_start)
    res_passive = summarize(tr_passive, b_std, terminal)
    passive_val = res_passive["net_value"]
    print(f"Passive Solar Value: AUD {passive_val:,.2f}", flush=True)
    
    # 2. Forecasters
    print("Generating Ridge cube...", flush=True)
    ridge_cube = generate_ridge_cube(frame, train_end, test_start)
    print("Generating Persistence cube...", flush=True)
    persist_cube = generate_persistence_cube(frame, test_start)
    print("Training LightGBM & generating cube...", flush=True)
    lgb_cube = train_lightgbm_cube(frame, train_end, test_start)
    
    # 3. Simulate policies
    print("Simulating policies...", flush=True)
    policies = [
        ("Passive Solar Reference", tr_passive, b_std),
        ("Ridge (Open-Loop Baseline)", run_regime_sim(frame, ridge_cube, b_std, terminal, activation, test_start, mode="openloop"), b_std),
        ("Ridge + Recourse", run_regime_sim(frame, ridge_cube, b_std, terminal, activation, test_start, mode="recourse"), b_std),
        ("Persistence + Recourse", run_regime_sim(frame, persist_cube, b_std, terminal, activation, test_start, mode="recourse"), b_std),
        ("LightGBM + Recourse", run_regime_sim(frame, lgb_cube, b_std, terminal, activation, test_start, mode="recourse"), b_std),
        ("Safe Guarded (Wear $15)", run_regime_sim(frame, lgb_cube, b_w15, terminal, activation, test_start, mode="recourse", passive_guard=True), b_w15),
    ]
    
    records = []
    for label, tr, b in policies:
        res = summarize(tr, b, terminal)
        gap = res["net_value"] - passive_val
        print(f"{label:32s} | Net Value: AUD {res['net_value']:10,.2f} | Gap vs Passive: AUD {gap:10,.2f} | Cycles: {res['efc']:5.2f}", flush=True)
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
        ))
        
    return records


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    
    # Regime 1: October 2026 (Calm Normal)
    r1 = evaluate_regime(
        "October 2026 (Calm)",
        ROOT / "reports/mechanism_replication/calendar_01/market.csv",
        train_end=4032,
        test_start=6048,
    )
    all_results.extend(r1)
    
    # Regime 2: July 2025 (Winter Negative-Price)
    r2 = evaluate_regime(
        "July 2025 (Winter Negative)",
        ROOT / "data/expanded/reserve_validation_2025_07/market.csv",
        train_end=4032,
        test_start=6048,
    )
    all_results.extend(r2)
    
    # Regime 3: December 2025 (Extreme Spike Stress)
    r3 = evaluate_regime(
        "December 2025 (Extreme Spikes)",
        ROOT / "data/expanded/december_stress/market.csv",
        train_end=4032,
        test_start=8064,
    )
    all_results.extend(r3)
    
    df_all = pd.DataFrame(all_results)
    df_all.to_csv(OUT_DIR / "cross_regime_table.csv", index=False)
    with open(OUT_DIR / "cross_regime_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
        
    print(f"\nAll results saved to {OUT_DIR / 'cross_regime_table.csv'}")


if __name__ == "__main__":
    main()
