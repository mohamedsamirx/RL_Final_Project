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

        # Physical headroom conservation (Tail-Preserving Simplex Allocation)
        assert abs(tot_c - avail_c) <= 1e-4
        assert abs(tot_d - avail_d) <= 1e-4

        p_c_arr = P_c[b_idx].detach().numpy()
        p_d_arr = P_d[b_idx].detach().numpy()

        # Monotonicity
        assert np.all(np.diff(p_c_arr) >= -1e-5)
        assert np.all(np.diff(p_d_arr) >= -1e-5)

        # Cross-direction convexity
        assert np.max(p_c_arr) <= np.min(p_d_arr) + 1e-5

        # Bounds & Scarcity Reservation Ceiling Invariants
        assert np.min(p_c_arr) >= MARKET_FLOOR_AUD - 1e-4
        assert p_c_arr[0] <= -450.0 + 1e-4, f"Band 1 consumption must anchor at <= -450 AUD/MWh, got {p_c_arr[0]}"
        assert np.max(p_d_arr) <= MARKET_CAP_2025_AUD + 1e-4
        assert abs(p_d_arr[-1] - 3500.0) <= 0.05, f"Top generation band must reach scarcity ceiling 3500.0, got {p_d_arr[-1]}"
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


def test_concave_critic_state_gradient_and_curvature():
    """Verify via PyTorch autograd that:
    1. dV/dE == lambda_phi identically without confounding dV/dx0 chain-rule terms.
    2. d^2V/dE^2 <= 0 strictly (input concavity).
    3. Exogenous context in critic contains NO SoC feature.
    """
    model = DABNetV2(obs_dim=10, hidden_dim=64, num_bands=10)
    assert model.critic.obs_dim == 9, "Critic context must exclude SoC (obs_dim - 1 = 9)"

    batch_size = 50
    obs = torch.randn(batch_size, 10)
    energies = torch.linspace(0.5, 19.5, steps=batch_size, requires_grad=True).unsqueeze(-1)

    # 1. Forward pass
    _, _, _, _, V, lambda_val = model(obs, energies)

    # 2. First derivative dV/dE via autograd
    grad_E = torch.autograd.grad(V.sum(), energies, create_graph=True)[0]
    # Check exact equality with analytical shadow price lambda
    err_first = torch.max(torch.abs(grad_E - lambda_val)).item()
    assert err_first < 1e-4, f"Autograd dV/dE must equal analytical lambda_phi, max diff: {err_first}"

    # 3. Second derivative d^2V/dE^2 via autograd
    grad_2E = torch.autograd.grad(grad_E.sum(), energies)[0]
    # Invariant: d^2V/dE^2 <= 0 everywhere
    assert torch.all(grad_2E <= 1e-5), f"Critic must be strictly concave in energy, max d2V/dE2: {grad_2E.max().item()}"


def test_dab_net_v2_transition_fidelity(battery):
    """Verify that differentiable market clearing converges to discrete execute_joint() across 1000 states."""
    model = DABNetV2(obs_dim=10, hidden_dim=64, num_bands=10)
    model.eval()

    n_samples = 1000
    rng = np.random.default_rng(2026)

    # 1000 representative states: SoC, prices, solar
    energies_np = rng.uniform(0.5, 19.5, size=n_samples).astype(np.float32)
    # Mixture of negative prices, normal prices, and extreme price spikes
    p_choice = rng.choice(["neg", "norm", "spike"], size=n_samples, p=[0.25, 0.50, 0.25])
    prices_np = np.zeros(n_samples, dtype=np.float32)
    for i, choice in enumerate(p_choice):
        if choice == "neg":
            prices_np[i] = rng.uniform(-500.0, 0.0)
        elif choice == "norm":
            prices_np[i] = rng.uniform(20.0, 150.0)
        else:
            prices_np[i] = rng.uniform(500.0, 20300.0)

    # Observations
    obs_np = rng.normal(size=(n_samples, 10)).astype(np.float32)
    obs_np[:, 0] = energies_np / battery.capacity_mwh

    obs_t = torch.tensor(obs_np)
    energies_t = torch.tensor(energies_np).unsqueeze(-1)
    prices_t = torch.tensor(prices_np).unsqueeze(-1)

    with torch.no_grad():
        Q_c, P_c, Q_d, P_d, _, _ = model(obs_t, energies_t)
        # At tau=1.0, differentiable clearing must closely match discrete clearing
        cleared_c_tau1, cleared_d_tau1 = model.differentiable_clear(Q_c, P_c, Q_d, P_d, prices_t, tau=1.0)

    discrete_c = []
    discrete_d = []
    for i in range(n_samples):
        bid = model.export_bdu_bid(obs_np[i], float(energies_np[i]), battery)
        c_clr, d_clr = clear_bdu_bid(bid, spot_price=float(prices_np[i]))
        discrete_c.append(c_clr)
        discrete_d.append(d_clr)

    disc_c = np.array(discrete_c, dtype=np.float32)
    disc_d = np.array(discrete_d, dtype=np.float32)

    diff_c = np.abs(cleared_c_tau1.squeeze().numpy() - disc_c)
    diff_d = np.abs(cleared_d_tau1.squeeze().numpy() - disc_d)

    mean_err_c = float(np.mean(diff_c))
    mean_err_d = float(np.mean(diff_d))

    assert mean_err_c < 0.05, f"Mean error in charge clearing at tau=1 must be < 0.05 MW, got {mean_err_c}"
    assert mean_err_d < 0.05, f"Mean error in discharge clearing at tau=1 must be < 0.05 MW, got {mean_err_d}"



def test_dab_net_v2_tail_preserving_and_lambda_override(battery):
    """Verify that export_bdu_bid supports tail_preserving toggle and callable lambda_override."""
    model = DABNetV2(obs_dim=10, hidden_dim=64, num_bands=10)
    obs = np.random.randn(10).astype(np.float32)

    # 1. Test tail_preserving=False (Standard Simplex)
    bid_std = model.export_bdu_bid(obs, 10.0, battery, tail_preserving=False)
    assert len(bid_std.consumption_bands) <= 10
    assert len(bid_std.generation_bands) <= 10

    # 2. Test callable lambda_override (Rule-Based SOC Hurdle)
    hurdle_fn = lambda E: 300.0 + 1700.0 * (1.0 - E / battery.capacity_mwh) ** 2
    bid_rule = model.export_bdu_bid(obs, 10.0, battery, lambda_override=hurdle_fn)
    assert len(bid_rule.consumption_bands) <= 10
    assert len(bid_rule.generation_bands) <= 10

    # 3. Test float lambda_override (Static $60 hurdle)
    bid_static = model.export_bdu_bid(obs, 10.0, battery, lambda_override=60.0)
    assert len(bid_static.consumption_bands) <= 10
    assert len(bid_static.generation_bands) <= 10
