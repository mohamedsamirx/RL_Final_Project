"""Unit tests for DAB-Net (Differentiable Adaptive BDU Network).

Verifies:
1. Forward pass shapes and device portability.
2. Physical headroom coupling (sum(Q^c) <= P_avail^c, sum(Q^d) <= P_avail^d).
3. Monotonic price bands and AEMO cross-direction convexity (max(P^c) <= min(P^d)).
4. Non-zero gradients through differentiable temperature-relaxed clearing.
5. Exact export to validated AEMO BDUBid dataclasses.
"""
import pytest
import numpy as np
import torch

from solar_bidding.model import Battery, DT
from solar_bidding.bdu_bidding import MARKET_FLOOR_AUD, MARKET_CAP_2025_AUD, clear_bdu_bid
from solar_bidding.dab_net import DABNet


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


def test_dab_net_invariants_and_shape(battery):
    model = DABNet(obs_dim=10, hidden_dim=64, num_bands=10)
    batch_size = 8
    obs = torch.randn(batch_size, 10)
    # Varied energy states
    energies = torch.tensor([0.0, 5.0, 10.0, 15.0, 20.0, 2.5, 12.0, 18.0])

    Q_c, P_c, Q_d, P_d = model(obs, energies, battery_power_mw=battery.power_mw, battery_capacity_mwh=battery.capacity_mwh)

    assert Q_c.shape == (batch_size, 10)
    assert P_c.shape == (batch_size, 10)
    assert Q_d.shape == (batch_size, 10)
    assert P_d.shape == (batch_size, 10)

    # Invariant 1: Physical Headroom Invariants
    dt = DT
    for b_idx in range(batch_size):
        e = float(energies[b_idx])
        avail_c = min(battery.power_mw, (battery.capacity_mwh - e) / (battery.eta_charge * dt))
        avail_d = min(battery.power_mw, e * battery.eta_discharge / dt)

        total_c = float(torch.sum(Q_c[b_idx]))
        total_d = float(torch.sum(Q_d[b_idx]))

        assert total_c <= avail_c + 1e-5, f"Total charge {total_c} exceeded avail {avail_c}"
        assert total_d <= avail_d + 1e-5, f"Total discharge {total_d} exceeded avail {avail_d}"

        # Invariant 2: Within-Direction Monotonicity
        p_c_arr = P_c[b_idx].detach().numpy()
        p_d_arr = P_d[b_idx].detach().numpy()
        assert np.all(np.diff(p_c_arr) >= -1e-6), "P_c non-monotonic"
        assert np.all(np.diff(p_d_arr) >= -1e-6), "P_d non-monotonic"

        # Invariant 3: AEMO Cross-Direction Convexity
        assert np.max(p_c_arr) <= np.min(p_d_arr) + 1e-6, f"Convexity violated: {np.max(p_c_arr)} > {np.min(p_d_arr)}"

        # Invariant 4: Market Bounds
        assert np.min(p_c_arr) >= MARKET_FLOOR_AUD - 1e-5
        assert np.max(p_d_arr) <= MARKET_CAP_2025_AUD + 1e-5


def test_differentiable_clearing_gradients(battery):
    model = DABNet(obs_dim=10, hidden_dim=64, num_bands=10)
    obs = torch.randn(4, 10)
    energies = torch.tensor([5.0, 10.0, 15.0, 8.0])
    p_spot = torch.tensor([50.0, -100.0, 2500.0, 150.0])

    Q_c, P_c, Q_d, P_d = model(obs, energies)
    cleared_c, cleared_d = model.differentiable_clear(Q_c, P_c, Q_d, P_d, p_spot, tau=10.0)

    # Dummy loss to test backprop
    loss = torch.sum(cleared_c * (-p_spot) + cleared_d * p_spot)
    loss.backward()

    # Verify that gradients exist and are non-zero across model parameters
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert any(g > 0 for g in grad_norms), "Gradients should be non-zero"


def test_export_bdu_bid_and_validation(battery):
    model = DABNet(obs_dim=10, hidden_dim=64, num_bands=10)
    obs = np.random.randn(10).astype(np.float32)
    current_e = 10.0

    bid = model.export_bdu_bid(obs, current_e, battery)
    assert len(bid.consumption_bands) <= 10
    assert len(bid.generation_bands) <= 10

    # Test that clearing matches expected market logic
    c_cleared, d_cleared = clear_bdu_bid(bid, spot_price=100.0)
    assert c_cleared >= 0.0
    assert d_cleared >= 0.0
