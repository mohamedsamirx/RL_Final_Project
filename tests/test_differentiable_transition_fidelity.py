"""Test Differentiable Transition Fidelity vs Exact Discrete Execution.

V10 Correctness Audit Stage 1b:
For 1,000 representative states (E, s, p), compares:
1. Differentiable training transition: (Q_c, P_c, Q_d, P_d) -> soft clearing -> energy update
2. Exact discrete execution transition: export_bdu_bid() -> clear_bdu_bid() -> execute_joint()

Verifies:
- Discrepancy |E_{t+1}^train(tau) - E_{t+1}^test| converges to 0 as temperature tau decreases.
- Measures and characterizes gradient-smoothing behavior near bid price boundaries.
"""
import numpy as np
import pytest
import torch

from solar_bidding.model import Battery, DT
from solar_bidding.fcas import execute_joint
from solar_bidding.bdu_bidding import clear_bdu_bid
from solar_bidding.dab_net import DABNet
from solar_bidding.dab_net_v2 import DABNetV2


@pytest.fixture
def battery():
    return Battery(
        power_mw=10.0,
        capacity_mwh=20.0,
        initial_mwh=10.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        degradation_aud_mwh=1.0,
        connection_mw=15.0,
    )


def test_transition_fidelity_temperature_convergence(battery):
    """Verify that differentiable energy transitions converge to discrete transitions as tau -> 0."""
    torch.manual_seed(42)
    np.random.seed(42)

    model = DABNet(obs_dim=10, hidden_dim=64, num_bands=10)
    model.eval()

    n_samples = 1000
    energies = np.random.uniform(2.0, 18.0, size=n_samples)
    solar_mws = np.random.uniform(0.0, 18.0, size=n_samples)
    # Log-uniform and uniform spread across negative, calm, and spike prices
    prices = np.concatenate([
        np.random.uniform(-500.0, 0.0, size=200),
        np.random.uniform(0.0, 300.0, size=500),
        np.random.uniform(300.0, 5000.0, size=200),
        np.random.uniform(5000.0, 15000.0, size=100),
    ])
    np.random.shuffle(prices)

    # 1. Fixed observation matrix for exact reproducibility
    obs_list = []
    for i in range(n_samples):
        feat = np.array([
            energies[i] / battery.capacity_mwh,
            0.4,
            0.1,
            solar_mws[i] / 20.0,
            0.5,
            -0.5,
            0.2,
            0.8,
            0.3,
            0.1,
        ], dtype=np.float32)
        obs_list.append(feat)
    obs_matrix = np.array(obs_list)

    # 1. Compute discrete ground truth for all samples
    discrete_next_energies = np.zeros(n_samples)
    discrete_cleared_c = np.zeros(n_samples)
    discrete_cleared_d = np.zeros(n_samples)
    discrete_cash = np.zeros(n_samples)
    bid_prices_list = []

    for i in range(n_samples):
        e = energies[i]
        s = solar_mws[i]
        p = prices[i]
        obs = obs_matrix[i]

        bid = model.export_bdu_bid(obs, e, battery)
        all_bps = [b.price_aud_mwh for b in bid.consumption_bands + bid.generation_bands]
        bid_prices_list.append(all_bps)

        c_disc, d_disc = clear_bdu_bid(bid, spot_price=p)
        discrete_cleared_c[i] = c_disc
        discrete_cleared_d[i] = d_disc

        ctrl = np.array([c_disc, d_disc, 0.0, e, 0.0, 0.0])
        row = execute_joint(battery, e, ctrl, p, 0.0, s, 0.0, recourse_curtailment=True)
        discrete_next_energies[i] = row["energy_mwh"]
        discrete_cash[i] = row["reward_aud"]

    # 2. Test differentiable transitions across temperature sweep
    temperatures = [30.0, 20.0, 10.0, 5.0, 1.0]
    mean_errors = {}
    mean_away_errors = {}

    obs_tensor = torch.tensor(obs_matrix, dtype=torch.float32)
    e_tensor = torch.tensor(energies, dtype=torch.float32).unsqueeze(-1)
    p_tensor = torch.tensor(prices, dtype=torch.float32).unsqueeze(-1)
    s_tensor = torch.tensor(solar_mws, dtype=torch.float32).unsqueeze(-1)

    with torch.no_grad():
        Q_c, P_c, Q_d, P_d = model(obs_tensor, e_tensor, battery_power_mw=battery.power_mw, battery_capacity_mwh=battery.capacity_mwh)

        for tau in temperatures:
            c_soft, d_soft = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_tensor, tau=tau)
            c_soft = c_soft.unsqueeze(-1)
            d_soft = d_soft.unsqueeze(-1)

            # Differentiable transition
            next_e_soft = e_tensor + battery.eta_charge * c_soft * DT - (d_soft * DT) / battery.eta_discharge
            next_e_soft = torch.clamp(next_e_soft, 0.0, battery.capacity_mwh).squeeze(-1).numpy()

            err = np.abs(next_e_soft - discrete_next_energies)
            mean_errors[tau] = float(np.mean(err))

            # Filter for points away from price boundaries (> 50 AUD/MWh distance to nearest band)
            away_mask = []
            for i in range(n_samples):
                min_dist = min([abs(prices[i] - bp) for bp in bid_prices_list[i]]) if bid_prices_list[i] else 999.0
                away_mask.append(min_dist > 50.0)
            away_mask = np.array(away_mask)

            away_err = float(np.mean(err[away_mask])) if np.any(away_mask) else 0.0
            mean_away_errors[tau] = away_err

    # Assertions:
    # 1. As tau decreases, error away from boundary strictly decreases
    assert mean_away_errors[1.0] < mean_away_errors[5.0]
    assert mean_away_errors[5.0] < mean_away_errors[10.0]
    assert mean_away_errors[10.0] < mean_away_errors[30.0]

    # 2. At low tau (1.0), the error away from thresholds is negligible (< 0.05 MWh)
    assert mean_away_errors[1.0] < 0.05, f"Expected < 0.05 MWh error at tau=1, got {mean_away_errors[1.0]}"

    # 3. Overall error at tau=1 is under 0.15 MWh (< 0.75% of battery capacity)
    assert mean_errors[1.0] < 0.15, f"Expected < 0.15 MWh overall error, got {mean_errors[1.0]}"


def test_transition_fidelity_temperature_convergence_v2(battery):
    """Verify that DAB-Net V2 differentiable transitions converge to discrete transitions as tau -> 0."""
    torch.manual_seed(42)
    np.random.seed(42)

    model = DABNetV2(obs_dim=10, hidden_dim=64, num_bands=10)
    model.eval()

    n_samples = 1000
    energies = np.random.uniform(2.0, 18.0, size=n_samples)
    solar_mws = np.random.uniform(0.0, 18.0, size=n_samples)
    prices = np.concatenate([
        np.random.uniform(-500.0, 0.0, size=200),
        np.random.uniform(0.0, 300.0, size=500),
        np.random.uniform(300.0, 5000.0, size=200),
        np.random.uniform(5000.0, 15000.0, size=100),
    ])
    np.random.shuffle(prices)

    obs_list = []
    for i in range(n_samples):
        feat = np.array([
            energies[i] / battery.capacity_mwh,
            0.4,
            0.1,
            solar_mws[i] / 20.0,
            0.5,
            -0.5,
            0.2,
            0.8,
            0.3,
            0.1,
        ], dtype=np.float32)
        obs_list.append(feat)
    obs_matrix = np.array(obs_list)

    discrete_next_energies = np.zeros(n_samples)
    bid_prices_list = []

    for i in range(n_samples):
        e = energies[i]
        s = solar_mws[i]
        p = prices[i]
        obs = obs_matrix[i]

        bid = model.export_bdu_bid(obs, e, battery)
        all_bps = [b.price_aud_mwh for b in bid.consumption_bands + bid.generation_bands]
        bid_prices_list.append(all_bps)

        c_disc, d_disc = clear_bdu_bid(bid, spot_price=p)
        ctrl = np.array([c_disc, d_disc, 0.0, e, 0.0, 0.0])
        row = execute_joint(battery, e, ctrl, p, 0.0, s, 0.0, recourse_curtailment=True)
        discrete_next_energies[i] = row["energy_mwh"]

    temperatures = [30.0, 20.0, 10.0, 5.0, 1.0]
    mean_errors = {}
    mean_away_errors = {}

    obs_tensor = torch.tensor(obs_matrix, dtype=torch.float32)
    e_tensor = torch.tensor(energies, dtype=torch.float32).unsqueeze(-1)
    p_tensor = torch.tensor(prices, dtype=torch.float32).unsqueeze(-1)

    with torch.no_grad():
        Q_c, P_c, Q_d, P_d, _, _ = model(obs_tensor, e_tensor, battery_power_mw=battery.power_mw, battery_capacity_mwh=battery.capacity_mwh)

        for tau in temperatures:
            c_soft, d_soft = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_tensor, tau=tau)
            c_soft = c_soft.unsqueeze(-1)
            d_soft = d_soft.unsqueeze(-1)

            next_e_soft = e_tensor + battery.eta_charge * c_soft * DT - (d_soft * DT) / battery.eta_discharge
            next_e_soft = torch.clamp(next_e_soft, 0.0, battery.capacity_mwh).squeeze(-1).numpy()

            err = np.abs(next_e_soft - discrete_next_energies)
            mean_errors[tau] = float(np.mean(err))

            away_mask = []
            for i in range(n_samples):
                min_dist = min([abs(prices[i] - bp) for bp in bid_prices_list[i]]) if bid_prices_list[i] else 999.0
                away_mask.append(min_dist > 50.0)
            away_mask = np.array(away_mask)

            away_err = float(np.mean(err[away_mask])) if np.any(away_mask) else 0.0
            mean_away_errors[tau] = away_err

    assert mean_away_errors[1.0] < mean_away_errors[5.0]
    assert mean_away_errors[5.0] < mean_away_errors[10.0]
    assert mean_away_errors[1.0] < 0.05
    assert mean_errors[1.0] < 0.15

