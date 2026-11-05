"""
Empirical Execution Traces: Anatomy of an Extreme Price Spike ($20,300/MWh).

Generates publication-quality figures directly from actual executed simulator ledgers
and model checkpoints on the historical December 2025 scarcity event:
1. Tier 1: Single-Period Scenario LP Surrogate (inspired by Wang & Udell 2026) -> Column dominance collapse.
2. Tier 2: Sliced Linear Scenario LP -> Capacity-constrained bid diversification.
3. Exact Hypograph Continuation LP -> Exact piecewise-linear cutting planes.
4. DAB-Net V2 Full (Tail-Preserving Simplex) -> Neuro-symbolic concave Bellman grounded multi-band supply curves.

Outputs:
- reports/v14_definitive_study/figures/figure_spike_anatomy.png
- reports/v14_definitive_study/figures/figure_spike_anatomy.svg
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Ensure package imports work
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from solar_bidding.model import Battery
from solar_bidding.bdu_bidding import clear_bdu_bid, BDUBid
from solar_bidding.fcas import execute_joint
from solar_bidding.scenario_lp import (
    build_scenario_lp_bid,
    build_sliced_linear_scenario_lp_bid,
    solve_hypograph_continuation_scenario_lp_bid,
)
from solar_bidding.dab_net import extract_causal_features, get_market_cap_for_timestamp
from solar_bidding.dab_net_v2 import DABNetV2

# Configure publication aesthetics
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 15

OUT_DIR = Path("reports/v14_definitive_study/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_empirical_spike_simulation():
    print("Loading December stress market data...")
    market_path = Path("data/expanded/december_stress/market.csv")
    if not market_path.exists():
        raise FileNotFoundError(f"Market file not found: {market_path}")

    frame = pd.read_csv(market_path)
    frame.timestamp = pd.to_datetime(frame.timestamp)

    # Load DAB-Net V2 pre-trained model (Seed 42)
    device = torch.device("cpu")
    ck_path = Path("reports/v14_definitive_study/dab_net_v2_cvar_seed_42.pt")
    if not ck_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ck_path}")

    model = DABNetV2(obs_dim=10, hidden_dim=128).to(device)
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    model.load_state_dict(ck)
    model.eval()

    # Peak interval is at index 1860 (RRP = $20,300/MWh)
    # Define window covering 30 intervals (2.5 hours): 1845 to 1875
    start_t = 1845
    end_t = 1875
    sub_frame = frame.iloc[start_t:end_t].copy().reset_index(drop=True)
    time_minutes = np.arange(len(sub_frame)) * 5.0
    peak_idx = 1860 - start_t

    def simulate_policy(name, policy_fn):
        b = Battery(capacity_mwh=10.0, power_mw=5.0, initial_mwh=8.0)
        energy = b.initial_mwh
        rows = []
        bids = {}
        for idx in range(len(sub_frame)):
            t = start_t + idx
            actual_p = float(frame.RRP.iloc[t])
            actual_q = float(frame.RAISE6SECRRP.iloc[t])
            actual_solar = float(frame.solar_mw.iloc[t])
            ts = frame.timestamp.iloc[t]
            cap = get_market_cap_for_timestamp(ts)

            bid = policy_fn(frame, t, energy, b, cap)
            if t == 1859:
                bids["pre_spike"] = bid

            c_mw, d_mw = clear_bdu_bid(bid, actual_p)
            ctrl = np.array([c_mw, d_mw, 0.0, energy, 0.0, 0.0])
            row = execute_joint(b, energy, ctrl, actual_p, actual_q, actual_solar, 0.0, recourse_curtailment=True)
            energy = row["energy_mwh"]
            rows.append(row)
        return pd.DataFrame(rows), bids.get("pre_spike")

    print("Simulating Tier 1 (Scenario LP Surrogate inspired by Wang & Udell 2026)...")
    df_t1, bid_t1 = simulate_policy("Tier 1", lambda f, t, e, b, cap: build_scenario_lp_bid(f, t, e, b, cap, beta_cvar=0.05))

    print("Simulating Tier 2 (Sliced Linear Scenario LP)...")
    df_t2, bid_t2 = simulate_policy("Tier 2", lambda f, t, e, b, cap: build_sliced_linear_scenario_lp_bid(f, t, e, b, cap, terminal_val_aud_mwh=60.0, beta_cvar=0.05))

    print("Simulating Exact Hypograph Continuation LP...")
    df_hypo, bid_hypo = simulate_policy("Hypograph LP", lambda f, t, e, b, cap: solve_hypograph_continuation_scenario_lp_bid(f, t, e, b, cap, critic=model.critic, device=device, beta_cvar=0.05))

    print("Simulating DAB-Net V2 Full (Tail-Preserving Simplex)...")
    def dab_fn(f, t, e, b, cap):
        feat = extract_causal_features(f, t)
        feat[0] = e / b.capacity_mwh
        return model.export_bdu_bid(feat, e, b, market_cap_aud=cap, tail_preserving=True, device=device)

    df_dab, bid_dab = simulate_policy("DAB-Net V2", dab_fn)

    # Compute actual cumulative cash flows
    cum_cash_t1 = df_t1.reward_aud.cumsum().values
    cum_cash_t2 = df_t2.reward_aud.cumsum().values
    cum_cash_hypo = df_hypo.reward_aud.cumsum().values
    cum_cash_dab = df_dab.reward_aud.cumsum().values

    soc_t1 = (df_t1.energy_mwh / 10.0 * 100.0).values
    soc_t2 = (df_t2.energy_mwh / 10.0 * 100.0).values
    soc_hypo = (df_hypo.energy_mwh / 10.0 * 100.0).values
    soc_dab = (df_dab.energy_mwh / 10.0 * 100.0).values

    prices = sub_frame.RRP.values

    # Helper function to construct step supply curve from BDUBid
    def bid_to_curve(bid: BDUBid):
        # Sort bands by price
        sorted_bands = sorted(bid.generation_bands, key=lambda x: x.price_aud_mwh)
        p_list = [0.0]
        q_list = [0.0]
        cum_q = 0.0
        for b in sorted_bands:
            if b.mw > 1e-4:
                cum_q += b.mw
                p_list.append(b.price_aud_mwh)
                q_list.append(cum_q)
        p_list.append(25000.0)
        q_list.append(cum_q)
        return p_list, q_list

    p_curve_t1, q_curve_t1 = bid_to_curve(bid_t1)
    p_curve_t2, q_curve_t2 = bid_to_curve(bid_t2)
    p_curve_hypo, q_curve_hypo = bid_to_curve(bid_hypo)
    p_curve_dab, q_curve_dab = bid_to_curve(bid_dab)

    # Build Publication Figure
    fig = plt.figure(figsize=(15, 11), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.2, 0.8], hspace=0.32, wspace=0.25)

    # Panel A: Real Spot Price & Real Battery Discharge
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(time_minutes, prices, color='#2b2d42', lw=2.2, label='NEM Spot Price (RRP, $/MWh)')
    ax1.set_yscale('log')
    ax1.set_ylabel('Spot Price [AUD/MWh] (Log Scale)', color='#2b2d42')
    ax1.set_xlabel('Elapsed Time [Minutes]')
    ax1.set_title('Panel A: Empirical Scarcity Event Timeline — Real Spot Price Reaching $20,300/MWh (Nov 26, 2025)', fontweight='bold')
    ax1.axvline(time_minutes[peak_idx], color='#d90429', ls='--', alpha=0.8, label=f'Peak Spike ($20,300/MWh at t={time_minutes[peak_idx]}m)')
    ax1.grid(True, which="both", ls=":", alpha=0.6)

    # Secondary axis for actual executed discharge MW
    ax1_twin = ax1.twinx()
    ax1_twin.step(time_minutes, df_t1.discharge_mw, color='#8d99ae', lw=1.8, ls=':', label='Tier 1 (Wang & Udell Surrogate) Discharge MW')
    ax1_twin.step(time_minutes, df_t2.discharge_mw, color='#3a86ff', lw=1.8, ls='--', label='Tier 2 (Sliced Linear LP) Discharge MW')
    ax1_twin.step(time_minutes, df_hypo.discharge_mw, color='#2a9d8f', lw=2.0, ls='-.', label='Exact Hypograph LP Discharge MW')
    ax1_twin.step(time_minutes, df_dab.discharge_mw, color='#e76f51', lw=2.2, label='DAB-Net V2 Discharge MW')
    ax1_twin.set_ylabel('Executed Battery Discharge [MW]', color='#e76f51')
    ax1_twin.set_ylim(-0.2, 5.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)

    # Panel B: Real Emitted Bid Supply Curves at Pre-Spike Dispatch (t=1859)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.step(p_curve_t1, q_curve_t1, where='post', color='#8d99ae', lw=2.2, ls=':', label='Tier 1 (Wang & Udell Surrogate): Single-Band Collapse ($85/MWh)')
    ax2.step(p_curve_t2, q_curve_t2, where='post', color='#3a86ff', lw=2.0, ls='--', label='Tier 2 (Sliced LP): Capacity Diversification')
    ax2.step(p_curve_hypo, q_curve_hypo, where='post', color='#2a9d8f', lw=2.2, ls='-.', label='Exact Hypograph LP: Cutting Plane Reserve')
    ax2.step(p_curve_dab, q_curve_dab, where='post', color='#e76f51', lw=2.5, label='DAB-Net V2: Bellman-Grounded Supply Curve')

    ax2.set_xscale('log')
    ax2.set_xlim(10.0, 25000.0)
    ax2.set_ylim(-0.2, 5.5)
    ax2.set_xlabel('Bid Price [AUD/MWh] (Log Scale)')
    ax2.set_ylabel('Cumulative Offered Power [MW]')
    ax2.set_title('Panel B: Actual Emitted BDU Supply Curves at Pre-Spike Dispatch (t=1859)', fontweight='bold')
    ax2.axvline(prices[peak_idx], color='#d90429', ls='--', alpha=0.7, label=f'Realized Price (${prices[peak_idx]:,.0f}/MWh)')
    ax2.legend(loc='lower right', framealpha=0.9)
    ax2.grid(True, which="both", ls=":", alpha=0.6)

    # Panel C: Real Battery State-of-Charge & Cumulative Ledger Value
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(time_minutes, soc_t1, color='#8d99ae', lw=2.0, ls=':', label='Tier 1 (Wang & Udell Surrogate)')
    ax3.plot(time_minutes, soc_t2, color='#3a86ff', lw=2.0, ls='--', label='Tier 2 (Sliced LP)')
    ax3.plot(time_minutes, soc_hypo, color='#2a9d8f', lw=2.2, ls='-.', label='Exact Hypograph LP')
    ax3.plot(time_minutes, soc_dab, color='#e76f51', lw=2.4, label='DAB-Net V2')

    ax3.set_ylabel('Battery State-of-Charge [%]')
    ax3.set_xlabel('Elapsed Time [Minutes]')
    ax3.set_ylim(-2, 105)
    ax3.set_title('Panel C: Measured Battery Headroom & Ledger Value', fontweight='bold')
    ax3.axvline(time_minutes[peak_idx], color='#d90429', ls='--', alpha=0.7)

    textstr = '\n'.join((
        r'$\mathbf{Measured\ Window\ Revenue:}$',
        f'Tier 1 (Surrogate): AUD ${cum_cash_t1[-1]:,.2f}',
        f'Tier 2 (Sliced LP): AUD ${cum_cash_t2[-1]:,.2f}',
        f'Exact Hypo LP: AUD ${cum_cash_hypo[-1]:,.2f}',
        f'DAB-Net V2: AUD ${cum_cash_dab[-1]:,.2f}',
        f'DAB Net Advantage: +AUD ${cum_cash_dab[-1] - cum_cash_t2[-1]:,.2f}',
    ))
    props = dict(boxstyle='round,pad=0.6', facecolor='#f8f9fa', edgecolor='#ced4da', alpha=0.95)
    ax3.text(0.04, 0.42, textstr, transform=ax3.transAxes, fontsize=9.5, verticalalignment='top', bbox=props)
    ax3.legend(loc='upper right', framealpha=0.9)
    ax3.grid(True, ls=":", alpha=0.6)

    png_path = OUT_DIR / "figure_spike_anatomy.png"
    svg_path = OUT_DIR / "figure_spike_anatomy.svg"
    plt.savefig(png_path, bbox_inches='tight', dpi=300)
    plt.savefig(svg_path, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated empirical execution figures to {png_path} and {svg_path}")


if __name__ == "__main__":
    run_empirical_spike_simulation()
