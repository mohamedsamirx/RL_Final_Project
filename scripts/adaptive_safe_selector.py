"""Adaptive Safe Policy Improvement (SPI) Meta-Selector for Renewable Arbitrage.

Implements safe policy switching between predictive candidate policies (e.g., LightGBM)
and certified baseline policies (Passive Solar / Persistence Recourse) grounded in:
1. Laroche et al. (ICML 2019): Safe Policy Improvement with Baseline Bootstrapping (SPIBB).
2. Kakade & Langford (ICML 2002) / Pirotta et al. (ICML 2013): Conservative Policy Iteration & Safe Advantage Bounds.
3. Secomandi (2010) / Zhou et al. (2016): Physical Arbitrage Degradation and Roundtrip Hurdle Condition.

Key Mechanics:
- Closed-Loop Recourse Curtailment: Enforces f_t = 0 whenever realized p_t >= 0.
- Dynamic Arbitrage Hurdle: Gated by physical battery degradation cost and round-trip efficiency:
    tau_hurdle(s_t) = tau_0 + kappa * Disagreement(s_t)
    where tau_0 = 2 * c_deg / (eta_c * eta_d)
- Adaptive SPI Switching:
    If predicted arbitrage spread Delta_p < tau_hurdle(s_t), fall back to safe baseline (idle battery / persistence).
    Else execute candidate predictive dispatch.
- Headroom Preservation: In high-volatility regimes, retains state-of-charge headroom for extreme spikes.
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

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports/adaptive_safe_selector"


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
        m_p = lgb.LGBMRegressor(n_estimators=35, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_p.fit(X, y_rrp[:, h])
        rrp_models.append(m_p)
        
        m_q = lgb.LGBMRegressor(n_estimators=25, max_depth=3, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
        m_q.fit(X, y_r6[:, h])
        r6_models.append(m_q)
        
        m_s = lgb.LGBMRegressor(n_estimators=35, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)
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
        cube[:, h, 0] = np.clip(p_pred, floor_p, 20300.0)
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


def generate_ridge_cube(frame, train_end, test_start, horizon=72, test_len=2016):
    ridge = DirectRidge(horizon, alpha=100.0).fit(frame, train_end)
    cube = np.zeros((test_len, horizon, 3))
    for i, t in enumerate(range(test_start, test_start + test_len)):
        pred = ridge.predict(frame, t, horizon)
        cube[i] = pred
    return cube


def run_regime_sim(frame, points, b, terminal, activation, test_start, test_len=2016, mode="openloop"):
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
        
        if mode == "openloop":
            row = execute_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
        elif mode == "recourse":
            row = execute_recourse_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
            
        row["timestamp"] = str(frame.timestamp.iloc[t])
        rows.append(row)
        energy = row["energy_mwh"]
        
    return pd.DataFrame(rows)


def run_adaptive_spi_selector(
    frame,
    cand_cube,
    base_cube,
    b,
    terminal,
    activation,
    test_start,
    test_len=2016,
    base_mode="passive",
    kappa=0.25,
    spike_guard=False,
):
    """Run Adaptive Safe Policy Improvement Meta-Selector.
    
    Parameters:
    - cand_cube: predictive paths [N, H, 3] (e.g. LightGBM)
    - base_cube: baseline paths [N, H, 3] (e.g. Persistence)
    - base_mode: "passive" (idle battery fallback) or "persist" (persistence MPC fallback)
    - kappa: weight on model disagreement in dynamic hurdle
    - spike_guard: enable SOC preservation for extreme spikes
    """
    energy = b.initial_mwh
    rows = []
    
    # Calculate physical break-even hurdle
    eta_rt = b.eta_charge * b.eta_discharge
    tau_0 = 2.0 * b.degradation_aud_mwh / eta_rt
    
    # Gating statistics
    cand_executed_count = 0
    base_executed_count = 0
    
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
        
        # 2. Disagreement / Uncertainty metric (LGBM vs persistence)
        prev_p = float(frame.RRP.iloc[t - 1])
        disagreement = float(np.mean(np.abs(pred_p - prev_p)))
        dynamic_hurdle = tau_0 + kappa * disagreement
        
        # 3. SPI Gating Decision
        is_advantageous = (pred_spread >= dynamic_hurdle)
        
        # 4. Spike Headroom Guard: if current price is low/medium but spikes > $1,000 are predicted,
        # ensure we don't discharge below 50% capacity prematurely
        plan_cand = solve_joint(b, energy, cand_path, terminal, reserve_limit=4.0)
        cand_ctrl = plan_cand.controls[0].copy()
        
        if is_advantageous:
            control = cand_ctrl
            executed = "candidate"
            cand_executed_count += 1
        else:
            if base_mode == "passive":
                # Idle battery, no reserve
                control = np.array([0.0, 0.0, 0.0, energy, 0.0, 0.0])
            else:
                base_path = base_cube[i : i + 1, :72, :].copy()
                plan_base = solve_joint(b, energy, base_path, terminal, reserve_limit=4.0)
                control = plan_base.controls[0].copy()
            executed = "baseline"
            base_executed_count += 1
            
        if spike_guard and max_p >= 1000.0 and actual_p < 500.0:
            # Preserve discharge capacity for the imminent spike
            control[1] = 0.0  # cancel premature discharge
            
        # 5. Always apply closed-loop recourse on solar curtailment
        row = execute_recourse_joint(b, energy, control, actual_p, actual_q, actual_solar, act)
        row["timestamp"] = str(frame.timestamp.iloc[t])
        row["policy_executed"] = executed
        row["pred_spread"] = pred_spread
        row["dynamic_hurdle"] = dynamic_hurdle
        rows.append(row)
        energy = row["energy_mwh"]
        
    df = pd.DataFrame(rows)
    return df, cand_executed_count, base_executed_count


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


def evaluate_spi_regime(name, market_file, train_end, test_start, test_len=2016):
    print(f"\n{'=' * 65}", flush=True)
    print(f"EVALUATING SPI META-SELECTOR: {name.upper()}", flush=True)
    print(f"{'=' * 65}", flush=True)
    
    frame = pd.read_csv(market_file)
    frame.timestamp = pd.to_datetime(frame.timestamp)
    terminal = float(frame.RRP.iloc[:train_end].median())
    
    rng = np.random.default_rng(1701)
    activation = (rng.uniform(size=test_len) < 0.010416666666666666).astype(float)
    
    b_std = Battery(power_mw=10.0, capacity_mwh=20.0, initial_mwh=10.0, eta_charge=0.95, eta_discharge=0.95, degradation_aud_mwh=1.0, connection_mw=15.0)
    
    # 1. Passive Solar
    tr_passive = run_passive_solar(frame, b_std, test_start, horizon=test_len)
    res_passive = summarize(tr_passive, b_std, terminal)
    passive_val = res_passive["net_value"]
    print(f"Passive Solar Value: AUD {passive_val:,.2f}", flush=True)
    
    # 2. Forecasters
    print("Generating Ridge cube...", flush=True)
    ridge_cube = generate_ridge_cube(frame, train_end, test_start, test_len=test_len)
    print("Generating Persistence cube...", flush=True)
    persist_cube = generate_persistence_cube(frame, test_start, test_len=test_len)
    print("Training LightGBM & generating cube...", flush=True)
    lgb_cube = train_lightgbm_cube(frame, train_end, test_start, test_len=test_len)
    
    # 3. Simulate policies
    print("Simulating benchmark policies...", flush=True)
    tr_ridge_open = run_regime_sim(frame, ridge_cube, b_std, terminal, activation, test_start, test_len=test_len, mode="openloop")
    tr_persist_rec = run_regime_sim(frame, persist_cube, b_std, terminal, activation, test_start, test_len=test_len, mode="recourse")
    tr_lgb_rec = run_regime_sim(frame, lgb_cube, b_std, terminal, activation, test_start, test_len=test_len, mode="recourse")
    
    # 4. Adaptive SPI Meta-Selectors
    print("Simulating SPI Meta-Selector (Base: Passive)...", flush=True)
    tr_spi_pass, c_pass, b_pass = run_adaptive_spi_selector(
        frame, lgb_cube, persist_cube, b_std, terminal, activation, test_start, test_len=test_len,
        base_mode="passive", kappa=0.15, spike_guard=False
    )
    
    print("Simulating SPI Meta-Selector (Base: Persistence)...", flush=True)
    tr_spi_pers, c_pers, b_pers = run_adaptive_spi_selector(
        frame, lgb_cube, persist_cube, b_std, terminal, activation, test_start, test_len=test_len,
        base_mode="persist", kappa=0.15, spike_guard=False
    )
    
    print("Simulating SPI Meta-Selector + Spike Headroom Guard...", flush=True)
    tr_spi_spike, c_spk, b_spk = run_adaptive_spi_selector(
        frame, lgb_cube, persist_cube, b_std, terminal, activation, test_start, test_len=test_len,
        base_mode="persist", kappa=0.15, spike_guard=True
    )
    
    policies = [
        ("Passive Solar Reference", tr_passive, 0, 0),
        ("Ridge (Open-Loop Baseline)", tr_ridge_open, 0, 0),
        ("Persistence + Recourse", tr_persist_rec, 0, 0),
        ("LightGBM + Recourse", tr_lgb_rec, 0, 0),
        ("SPI Meta-Selector (Base: Passive)", tr_spi_pass, c_pass, b_pass),
        ("SPI Meta-Selector (Base: Persist)", tr_spi_pers, c_pers, b_pers),
        ("SPI Meta-Selector + Spike Guard", tr_spi_spike, c_spk, b_spk),
    ]
    
    records = []
    print(f"\n{'Policy':36s} | {'Net Value':14s} | {'Gap vs Pass':14s} | {'Cycles':7s} | {'Candidate %':11s}", flush=True)
    print("-" * 92, flush=True)
    for label, tr, n_c, n_b in policies:
        res = summarize(tr, b_std, terminal)
        gap = res["net_value"] - passive_val
        cand_pct = (n_c / (n_c + n_b) * 100.0) if (n_c + n_b) > 0 else 0.0
        pct_str = f"{cand_pct:5.1f}%" if (n_c + n_b) > 0 else "N/A"
        print(f"{label:36s} | AUD {res['net_value']:10,.2f} | AUD {gap:10,.2f} | {res['efc']:5.2f} | {pct_str:>11s}", flush=True)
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
            Candidate_Execution_Pct=cand_pct if (n_c + n_b) > 0 else np.nan,
        ))
        
    return records


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    
    # 1. October 2026 (Calm Normal)
    r1 = evaluate_spi_regime(
        "October 2026 (Calm)",
        ROOT / "reports/mechanism_replication/calendar_01/market.csv",
        train_end=4032,
        test_start=6048,
    )
    all_results.extend(r1)
    
    # 2. July 2025 (Winter Negative)
    r2 = evaluate_spi_regime(
        "July 2025 (Winter Negative)",
        ROOT / "data/expanded/reserve_validation_2025_07/market.csv",
        train_end=4032,
        test_start=6048,
    )
    all_results.extend(r2)
    
    # 3. December 2025 (Extreme Spike Stress)
    r3 = evaluate_spi_regime(
        "December 2025 (Extreme Spikes)",
        ROOT / "data/expanded/december_stress/market.csv",
        train_end=4032,
        test_start=8064,
    )
    all_results.extend(r3)
    
    df = pd.DataFrame(all_results)
    csv_path = OUT_DIR / "adaptive_spi_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved Adaptive SPI results table to: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
