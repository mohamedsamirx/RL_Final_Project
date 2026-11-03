"""Inspect and Visualize Learned DAB-Net BDU Curves Across State Dimensions.

V10 Mechanism Audit Stage 2b:
Inspects whether DAB-Net actually shifts its 20-band bid curves across:
1. Battery State of Charge (SoC = 10%, 50%, 90%)
2. Trailing Price Volatility (std_p = $10, $50, $200)
3. Solar Availability (solar = 0 MW, 10 MW, 18 MW)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solar_bidding.model import Battery
from solar_bidding.dab_net import DABNet, PRICE_NORM, SOLAR_NORM

OUT_DIR = ROOT / "reports/v10_falsification"


def inspect_curves():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    battery = Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )

    model = DABNet(obs_dim=10, hidden_dim=128, num_bands=10).to(device)
    weights_path = ROOT / "reports/dab_net_benchmark/dab_net_weights.pt"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print("Loaded trained DAB-Net weights.")
    model.eval()

    # 1. State of Charge Sweep (10%, 50%, 90%)
    soc_levels = [0.10, 0.50, 0.90]
    records = []

    print("\n========================================================")
    print("DAB-Net Curve Inspection Across State of Charge (SoC)")
    print("========================================================")
    for soc in soc_levels:
        energy = soc * battery.capacity_mwh
        # Base state: midday, moderate price, calm
        obs = np.array([
            soc,               # SoC
            50.0 / PRICE_NORM, # prev_p
            10.0 / PRICE_NORM, # prev_q
            10.0 / SOLAR_NORM, # solar
            0.0, 1.0,          # midday (hour 12)
            0.0, 1.0,          # weekday
            50.0 / PRICE_NORM, # mean_p
            15.0 / PRICE_NORM, # std_p
        ], dtype=np.float32)

        bid = model.export_bdu_bid(obs, energy, battery, device=device)
        
        c_vols = [b.mw for b in bid.consumption_bands]
        c_prices = [b.price_aud_mwh for b in bid.consumption_bands]
        d_vols = [b.mw for b in bid.generation_bands]
        d_prices = [b.price_aud_mwh for b in bid.generation_bands]

        total_c = sum(c_vols)
        min_p_c = min(c_prices) if c_prices else 0.0
        max_p_c = max(c_prices) if c_prices else 0.0

        total_d = sum(d_vols)
        min_p_d = min(d_prices) if d_prices else 0.0
        max_p_d = max(d_prices) if d_prices else 0.0

        print(
            f"SoC: {soc*100:2.0f}% | "
            f"Charge: {total_c:5.2f} MW in [{min_p_c:7.1f}, {max_p_c:7.1f}] AUD | "
            f"Discharge: {total_d:5.2f} MW in [{min_p_d:7.1f}, {max_p_d:7.1f}] AUD"
        )

        for b in bid.consumption_bands:
            records.append(dict(Dimension="SoC", Value=soc, Type="Consumption", Band=b.band_id, MW=b.mw, Price=b.price_aud_mwh))
        for b in bid.generation_bands:
            records.append(dict(Dimension="SoC", Value=soc, Type="Generation", Band=b.band_id, MW=b.mw, Price=b.price_aud_mwh))

    # 2. Volatility Sweep (std_p = $10, $50, $200)
    vol_levels = [10.0, 50.0, 200.0]
    print("\n========================================================")
    print("DAB-Net Curve Inspection Across Price Volatility (std_p)")
    print("========================================================")
    for vol in vol_levels:
        energy = 10.0  # 50% SoC
        obs = np.array([
            0.50,              # SoC
            80.0 / PRICE_NORM, # prev_p
            10.0 / PRICE_NORM, # prev_q
            10.0 / SOLAR_NORM, # solar
            0.0, 1.0,          # midday
            0.0, 1.0,          # weekday
            80.0 / PRICE_NORM, # mean_p
            vol / PRICE_NORM,  # std_p
        ], dtype=np.float32)

        bid = model.export_bdu_bid(obs, energy, battery, device=device)
        total_c = sum(b.mw for b in bid.consumption_bands)
        total_d = sum(b.mw for b in bid.generation_bands)
        min_p_d = min(b.price_aud_mwh for b in bid.generation_bands) if bid.generation_bands else 0.0
        max_p_d = max(b.price_aud_mwh for b in bid.generation_bands) if bid.generation_bands else 0.0

        print(
            f"Vol: AUD {vol:3.0f} | "
            f"Charge: {total_c:5.2f} MW | "
            f"Discharge: {total_d:5.2f} MW in [{min_p_d:7.1f}, {max_p_d:7.1f}] AUD"
        )

        for b in bid.consumption_bands:
            records.append(dict(Dimension="Volatility", Value=vol, Type="Consumption", Band=b.band_id, MW=b.mw, Price=b.price_aud_mwh))
        for b in bid.generation_bands:
            records.append(dict(Dimension="Volatility", Value=vol, Type="Generation", Band=b.band_id, MW=b.mw, Price=b.price_aud_mwh))

    # 3. Solar Sweep (solar = 0 MW, 8 MW, 18 MW)
    solar_levels = [0.0, 8.0, 18.0]
    print("\n========================================================")
    print("DAB-Net Curve Inspection Across Solar Telemetry (MW)")
    print("========================================================")
    for sol in solar_levels:
        energy = 10.0
        obs = np.array([
            0.50,               # SoC
            50.0 / PRICE_NORM,  # prev_p
            10.0 / PRICE_NORM,  # prev_q
            sol / SOLAR_NORM,   # solar
            0.0, 1.0,           # midday
            0.0, 1.0,           # weekday
            50.0 / PRICE_NORM,  # mean_p
            20.0 / PRICE_NORM,  # std_p
        ], dtype=np.float32)

        bid = model.export_bdu_bid(obs, energy, battery, device=device)
        total_c = sum(b.mw for b in bid.consumption_bands)
        total_d = sum(b.mw for b in bid.generation_bands)
        min_p_d = min(b.price_aud_mwh for b in bid.generation_bands) if bid.generation_bands else 0.0
        max_p_d = max(b.price_aud_mwh for b in bid.generation_bands) if bid.generation_bands else 0.0

        print(
            f"Solar: {sol:4.1f} MW | "
            f"Charge: {total_c:5.2f} MW | "
            f"Discharge: {total_d:5.2f} MW in [{min_p_d:7.1f}, {max_p_d:7.1f}] AUD"
        )

        for b in bid.consumption_bands:
            records.append(dict(Dimension="Solar", Value=sol, Type="Consumption", Band=b.band_id, MW=b.mw, Price=b.price_aud_mwh))
        for b in bid.generation_bands:
            records.append(dict(Dimension="Solar", Value=sol, Type="Generation", Band=b.band_id, MW=b.mw, Price=b.price_aud_mwh))

    df = pd.DataFrame(records)
    out_file = OUT_DIR / "dab_net_inspected_curves.csv"
    df.to_csv(out_file, index=False)
    print(f"\nAll curve details saved to {out_file}")


if __name__ == "__main__":
    inspect_curves()
