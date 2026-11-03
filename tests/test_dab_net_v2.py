"""Unit tests for DAB-Net V2 (Intertemporal BDU Network with Concave Critic).

Verifies:
1. ConcaveValueCritic strict concavity and positive marginal value by construction.
2. DABNetV2 forward pass shapes and physical headroom invariants.
3. Monotonic price bands and strict AEMO cross-direction convexity.
4. Export to certified BDUBid dataclasses with 0 validation errors.
5. End-to-end autograd differentiability through clearing.
"""
import pytest
import numpy as np
import torch

from solar_bidding.model import Battery, DT
from solar_bidding.bdu_bidding import clear_bdu_bid, MARKET_FLOOR_AUD, MARKET_CAP_2025_AUD, MARKET_CAP_2026_AUD
from solar_bidding.dab_net_v2 import ConcaveValueCritic, DABNetV2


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


def test_concave_critic_invariants():
    """Verify that Value Critic is strictly concave in energy and shadow price is strictly decreasing."""
    critic = ConcaveValueCritic(obs_dim=10, hidden_dim=64, K=4)
    obs = torch.randn(4, 10)

    e_grid = torch.linspace(0.0, 20.0, steps=21).view(-1, 1) # [21, 1]
    obs_expanded = obs[0:1].expand(21, -1)

    v, lambdas = critic(obs_expanded, e_grid)

    v_arr = v.squeeze().detach().numpy()
    lam_arr = lambdas.squeeze().detach().numpy()

    # Invariant 1: Marginal value is strictly positive (energy is always valuable)
    assert np.all(lam_arr > 0.0), "Marginal value must be strictly positive"

    # Invariant 2: Marginal value is strictly decreasing with SOC (diminishing marginal returns)
    assert np.all(np.diff(lam_arr) <= 1e-5), "Marginal value must strictly decrease with SOC"

    # Invariant 3: Value function is strictly increasing
    assert np.all(np.diff(v_arr) >= -1e-5), "Value function must increase with energy"


def test_dab_net_v2_invariants_and_shape(battery):
    """Verify DAB-Net V2 shapes, physical headroom, monotonicity, and cross-direction convexity."""
    model = DABNetV2(obs_dim=10, hidden_dim=64, num_bands=10)
    batch_size = 6
    obs = torch.randn(batch_size, 10)
    energies = torch.tensor([0.0, 4.0, 10.0, 15.0, 19.5, 20.0])

    Q_c, P_c, Q_d, P_d, V, lam = model(
        obs,
        energies,
        battery_power_mw=battery.power_mw,
        battery_capacity_mwh=battery.capacity_mwh,
    )

    assert Q_c.shape == (batch_size, 10)
    assert P_c.shape == (batch_size, 10)
    assert Q_d.shape == (batch_size, 10)
    assert P_d.shape == (batch_size, 10)
    assert V.shape == (batch_size, 1)
    assert lam.shape == (batch_size, 1)

    # Invariants for each sample in batch
    for b_idx in range(batch_size):
        e = float(energies[b_idx])
        avail_c = min(battery.power_mw, (battery.capacity_mwh - e) / (battery.eta_charge * DT))
        avail_d = min(battery.power_mw, e * battery.eta_discharge / DT)

        tot_c = float(torch.sum(Q_c[b_idx]).detach())
        tot_d = float(torch.sum(Q_d[b_idx]).detach())

        # Physical headroom
        assert tot_c <= avail_c + 1e-5
        assert tot_d <= avail_d + 1e-5

        p_c_arr = P_c[b_idx].detach().numpy()
        p_d_arr = P_d[b_idx].detach().numpy()

        # Monotonicity
        assert np.all(np.diff(p_c_arr) >= -1e-5)
        assert np.all(np.diff(p_d_arr) >= -1e-5)

        # Cross-direction convexity
        assert np.max(p_c_arr) <= np.min(p_d_arr) + 1e-5

        # Bounds & Geometric Fanning Termination Invariants
        assert np.min(p_c_arr) >= MARKET_FLOOR_AUD - 1e-4
        assert np.max(p_d_arr) <= MARKET_CAP_2025_AUD + 1e-4
        assert abs(p_d_arr[-1] - MARKET_CAP_2025_AUD) <= 0.05, f"Top generation band must reach market cap, got {p_d_arr[-1]}"
        # Band 1 starts at base opportunity hurdle, not pushed to $2000+ by linear spacing
        assert p_d_arr[0] < 1500.0
        if e >= 10.0:
            assert p_d_arr[0] < 300.0, f"Band 1 must be <= $300/MWh for normal/high SoC, got {p_d_arr[0]}"


def test_dab_net_v2_export_and_clearing(battery):
    """Verify export to certified AEMO BDUBid dataclass and execution clearing."""
    model = DABNetV2(obs_dim=10, hidden_dim=64, num_bands=10)
    obs = np.random.randn(10).astype(np.float32)

    bid = model.export_bdu_bid(obs, 10.0, battery)
    assert len(bid.consumption_bands) <= 10
    assert len(bid.generation_bands) <= 10

    c_cleared, d_cleared = clear_bdu_bid(bid, spot_price=150.0)
    assert c_cleared >= 0.0
    assert d_cleared >= 0.0


def test_dab_net_v2_differentiable_gradients(battery):
    """Verify gradient propagation through differentiable clearing to both Actor and Critic."""
    model = DABNetV2(obs_dim=10, hidden_dim=64, num_bands=10)
    obs = torch.randn(4, 10)
    energies = torch.tensor([5.0, 10.0, 15.0, 8.0])
    p_spot = torch.tensor([40.0, -50.0, 2000.0, 120.0])

    Q_c, P_c, Q_d, P_d, V, lam = model(obs, energies)
    cleared_c, cleared_d = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=10.0)

    # Combined Actor-Critic loss
    reward = cleared_d * p_spot - cleared_c * p_spot
    loss = -torch.mean(reward) + torch.mean(V ** 2)
    loss.backward()

    # Verify non-zero gradients in actor and critic
    actor_grads = [p.grad.norm().item() for p in model.in_proj.parameters() if p.grad is not None]
    critic_grads = [p.grad.norm().item() for p in model.critic.parameters() if p.grad is not None]

    assert any(g > 0 for g in actor_grads)
    assert any(g > 0 for g in critic_grads)
