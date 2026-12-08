"""V10 Mechanism Falsification Benchmark.

Rigorous ablation addressing the central question posed in the V10 spike-attribution audit:
'Did DAB-Net learn a sophisticated state-dependent bidding strategy,
or did it effectively learn a nearly static high-price discharge threshold?'

Evaluates 7 competing bidding mechanisms across all 3 Australian NEM regimes:
1. Fixed $500/MWh Sell Threshold
2. Fixed $1,000/MWh Sell Threshold
3. Fixed $2,000/MWh Sell Threshold
4. Dynamic SOC-dependent Hurdle (Hurdle = 200 + 800 * (1 - SoC))
5. Simple 2-Band BDU (Arbitrage + Super-Peak tiers)
6. Trailing-Quantile Bidding Heuristic (Approx. Wang & Udell 2026)
7. Scenario Mean-CVaR LP (Wang & Udell 2026 Exact Linear Program)
7. DAB-Net (Differentiable Adaptive BDU Network)

All policies export validated AEMO BDUBid dataclasses and clear through
the identical price-triggered clearing proxy and execute under canonical execute_joint().
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import execute_joint
from solar_bidding.bdu_bidding import (
    BDUBand,
    BDUBid,
    clear_bdu_bid,
    MARKET_CAP_2025_AUD,
    MARKET_CAP_2026_AUD,
)
from solar_bidding.dab_net import DABNet, extract_causal_features, get_market_cap_for_timestamp
from solar_bidding.scenario_lp import build_scenario_lp_bid

OUT_DIR = ROOT / "reports/v10_falsification"


def build_fixed_threshold_bid(
    energy: float,
    battery: Battery,
    sell_threshold_aud: float,
    buy_threshold_aud: float = 30.0,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
) -> BDUBid:
    """Fixed-threshold BDU bid."""
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)

    c_bands = [BDUBand(1, avail_c, buy_threshold_aud)] if avail_c > 1e-5 else []
    d_bands = [BDUBand(1, avail_d, sell_threshold_aud)] if avail_d > 1e-5 else []

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_soc_hurdle_bid(
    energy: float,
    battery: Battery,
    buy_threshold_aud: float = 30.0,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
) -> BDUBid:
    """Dynamic SOC-dependent hurdle: Hurdle = 200 + 800 * (1 - SoC)."""
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)

    soc = float(np.clip(energy / battery.capacity_mwh, 0.0, 1.0))
    hurdle = 200.0 + 800.0 * (1.0 - soc)  # $200 at SoC=1, $1000 at SoC=0

    c_bands = [BDUBand(1, avail_c, buy_threshold_aud)] if avail_c > 1e-5 else []
    d_bands = [BDUBand(1, avail_d, hurdle)] if avail_d > 1e-5 else []

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_two_band_bid(
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
) -> BDUBid:
    """2-Band BDU: 50% daily peak arbitrage ($300), 50% super-peak contingency ($5,000)."""
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)

    c_bands = []
    if avail_c > 1e-5:
        c_bands = [
            BDUBand(1, 0.5 * avail_c, 0.0),      # Solar sponge / negative absorption
            BDUBand(2, 0.5 * avail_c, 35.0),     # Regular off-peak grid charging
        ]

    d_bands = []
    if avail_d > 1e-5:
        d_bands = [
            BDUBand(1, 0.5 * avail_d, 300.0),    # Peak commercial arbitrage
            BDUBand(2, 0.5 * avail_d, 5000.0),   # Super-spike contingency reserve
        ]

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def build_trailing_quantile_heuristic_bid(
    frame: pd.DataFrame,
    t: int,
    energy: float,
    battery: Battery,
    market_cap_aud: float = MARKET_CAP_2025_AUD,
) -> BDUBid:
    """Trailing-Quantile Bidding Heuristic (Approx. Wang & Udell 2026).
    
    Partitions empirical distribution of trailing prices into progressive risk bands:
    - Generation: 30% at q75, 40% at q90, 30% at q99.
    - Consumption: 50% at min(0, q10), 50% at min(35, q25).
    """
    avail_c = min(battery.power_mw, (battery.capacity_mwh - energy) / (battery.eta_charge * DT))
    avail_d = min(battery.power_mw, energy * battery.eta_discharge / DT)

    hist_len = min(t, 288)  # Trailing 24 hours
    if hist_len > 12:
        trailing = frame.RRP.iloc[t - hist_len : t].to_numpy()
        q10, q25, q75, q90, q99 = np.percentile(trailing, [10, 25, 75, 90, 99])
    else:
        q10, q25, q75, q90, q99 = -50.0, 20.0, 150.0, 500.0, 2000.0

    p_c1 = min(0.0, float(q10))
    p_c2 = min(35.0, max(p_c1 + 1.0, float(q25)))
    
    p_d1 = max(p_c2 + 10.0, max(120.0, float(q75)))
    p_d2 = max(p_d1 + 10.0, max(500.0, float(q90)))
    p_d3 = max(p_d2 + 50.0, min(market_cap_aud, max(2000.0, float(q99))))

    c_bands = []
    if avail_c > 1e-5:
        c_bands = [
            BDUBand(1, 0.5 * avail_c, p_c1),
            BDUBand(2, 0.5 * avail_c, p_c2),
        ]

    d_bands = []
    if avail_d > 1e-5:
        d_bands = [
            BDUBand(1, 0.3 * avail_d, p_d1),
            BDUBand(2, 0.4 * avail_d, p_d2),
            BDUBand(3, 0.3 * avail_d, p_d3),
        ]

    bid = BDUBid(consumption_bands=c_bands, generation_bands=d_bands)
    bid.validate(avail_c, avail_d, market_cap_aud=market_cap_aud)
    return bid


def evaluate_policy(
    policy_name: str,
    policy_fn,
    frame: pd.DataFrame,
    start_idx: int,
    test_len: int,
    battery: Battery,
    regime_name: str,
) -> dict:
    """Execute certified evaluation of a bidding policy."""
    terminal = float(frame.RRP.iloc[:4032].median())
    rng = np.random.default_rng(1701)
    activation = (rng.uniform(size=test_len) < 0.010416666666666666).astype(float)

    energy = battery.initial_mwh
    rows = []
    infeasibility_count = 0

    for i in range(test_len):
        t = start_idx + i
        actual_p = float(frame.RRP.iloc[t])
        actual_q = float(frame.RAISE6SECRRP.iloc[t])
        actual_solar = float(frame.solar_mw.iloc[t])
        act = float(activation[i])
        ts = pd.to_datetime(frame.timestamp.iloc[t])
        market_cap = get_market_cap_for_timestamp(ts)

        # 1. Get validated AEMO BDU bid
        bid = policy_fn(frame, t, energy, battery, market_cap)

        # 2. Price-triggered proxy clearing
        cleared_c, cleared_d = clear_bdu_bid(bid, spot_price=actual_p)

        # 3. Control vector
        ctrl = np.array([cleared_c, cleared_d, 0.0, energy, 0.0, 0.0])

        # 4. Strict physical execution
        try:
            row = execute_joint(battery, energy, ctrl, actual_p, actual_q, actual_solar, act, recourse_curtailment=True)
            row["timestamp"] = str(ts)
            row["infeasible"] = False
            rows.append(row)
            energy = row["energy_mwh"]
        except ValueError:
            infeasibility_count += 1
            rows.append(dict(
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
                timestamp=str(ts),
                infeasible=True,
            ))

    df_res = pd.DataFrame(rows)
    cash = float(df_res.reward_aud.sum())
    end_energy = float(df_res.energy_mwh.iloc[-1])
    mark = terminal * (end_energy - battery.initial_mwh)
    net_val = cash + mark

    curtailed = float((df_res.curtailed_mw * DT).sum())
    charge_mwh = float((df_res.charge_mw * DT).sum())
    discharge_mwh = float((df_res.discharge_mw * DT).sum())
    throughput_mwh = charge_mwh + discharge_mwh
    efc = throughput_mwh / (2.0 * battery.capacity_mwh)
    wear = float(df_res.degradation_aud.sum())

    # Spike capture analysis (intervals where spot price >= $1,000/MWh)
    spike_mask = df_res.price >= 1000.0
    spike_count = int(spike_mask.sum())
    if spike_count > 0:
        spike_dis = float((df_res.loc[spike_mask, "discharge_mw"] * DT).sum())
        max_possible_spike_mwh = float(spike_count * battery.power_mw * DT)
        spike_capture_pct = (spike_dis / max_possible_spike_mwh) * 100.0 if max_possible_spike_mwh > 0 else 0.0
    else:
        spike_dis = 0.0
        spike_capture_pct = 0.0

    capital_efficiency = net_val / max(0.1, throughput_mwh)
    passive_solar_aud = float((df_res.price * np.minimum(df_res.solar_mw, battery.connection_mw) * DT).sum())
    incremental_value_aud = net_val - passive_solar_aud
    incremental_cap_eff = incremental_value_aud / max(0.1, throughput_mwh)

    return dict(
        Regime=regime_name,
        Policy=policy_name,
        Net_Value_AUD=net_val,
        Cash_AUD=cash,
        Inventory_Mark_AUD=mark,
        Passive_Solar_AUD=passive_solar_aud,
        Incremental_Value_AUD=incremental_value_aud,
        Total_Curtail_MWh=curtailed,
        Full_Cycles=efc,
        Wear_Cost_AUD=wear,
        Throughput_MWh=throughput_mwh,
        Capital_Efficiency_AUD_MWh=capital_efficiency,
        Incremental_Capital_Efficiency_AUD_MWh=incremental_cap_eff,
        Spike_Discharge_MWh=spike_dis,
        Spike_Capture_Pct=spike_capture_pct,
        Infeasibility_Count=infeasibility_count,
    )


def run_benchmark():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running V10 Falsification Benchmark on {device}...")

    battery = Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )

    # Load pre-trained DAB-Net
    model = DABNet(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    weights_path = ROOT / "reports/dab_net_benchmark/dab_net_weights.pt"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print("Loaded trained DAB-Net weights.")
    else:
        print("Warning: DAB-Net weights not found at default path.")
    model.eval()

    def dab_net_policy(frame, t, energy, battery, market_cap):
        feat = extract_causal_features(frame, t)
        feat[0] = energy / battery.capacity_mwh
        return model.export_bdu_bid(feat, energy, battery, market_cap_aud=market_cap, device=device)

    policies = [
        ("Fixed $500 Sell Threshold", lambda f, t, e, b, cap: build_fixed_threshold_bid(e, b, 500.0, 30.0, cap)),
        ("Fixed $1000 Sell Threshold", lambda f, t, e, b, cap: build_fixed_threshold_bid(e, b, 1000.0, 30.0, cap)),
        ("Fixed $2000 Sell Threshold", lambda f, t, e, b, cap: build_fixed_threshold_bid(e, b, 2000.0, 30.0, cap)),
        ("SOC-Dependent Hurdle", lambda f, t, e, b, cap: build_soc_hurdle_bid(e, b, 30.0, cap)),
        ("Simple 2-Band BDU", lambda f, t, e, b, cap: build_two_band_bid(e, b, cap)),
        ("Trailing-Quantile Heuristic (Approx. Wang & Udell 2026)", lambda f, t, e, b, cap: build_trailing_quantile_heuristic_bid(f, t, e, b, cap)),
        ("Scenario Mean-CVaR LP (Wang & Udell 2026)", lambda f, t, e, b, cap: build_scenario_lp_bid(f, t, e, b, cap)),
        ("DAB-Net (Neuro-Symbolic BDU)", dab_net_policy),
    ]

    regimes = [
        ("October 2026 (Calm)", ROOT / "reports/mechanism_replication/calendar_01/market.csv", 6048),
        ("July 2025 (Winter Negative)", ROOT / "data/expanded/reserve_validation_2025_07/market.csv", 6048),
        ("December 2025 (Extreme Spikes)", ROOT / "data/expanded/december_stress/market.csv", 8064),
    ]

    results = []
    for reg_name, path, start_idx in regimes:
        frame = pd.read_csv(path)
        frame.timestamp = pd.to_datetime(frame.timestamp)
        print(f"\n==========================================")
        print(f"Regime: {reg_name.upper()}")
        print(f"==========================================")

        for pol_name, pol_fn in policies:
            res = evaluate_policy(pol_name, pol_fn, frame, start_idx, 2016, battery, reg_name)
            results.append(res)
            print(
                f"{pol_name:32s} | Net: AUD {res['Net_Value_AUD']:10,.2f} | "
                f"Cycles: {res['Full_Cycles']:4.2f} | "
                f"CapEff: AUD {res['Capital_Efficiency_AUD_MWh']:6.1f}/MWh | "
                f"SpikeCap: {res['Spike_Capture_Pct']:4.1f}% | "
                f"Infeas: {res['Infeasibility_Count']}"
            )

    df_res = pd.DataFrame(results)
    out_csv = OUT_DIR / "v10_mechanism_falsification_table.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nAll falsification results saved to {out_csv}")
    return df_res


if __name__ == "__main__":
    run_benchmark()
