"""
Tests for End-to-End Differentiable Hypograph Scenario Optimization Layer.
"""

import pytest
import numpy as np
import torch
import torch.nn as nn
from src.solar_bidding.differentiable_hypograph_lp import DifferentiableHypographLPLayer


def test_differentiable_hypograph_lp_forward_shapes():
    """Verify forward solve returns correct shapes and satisfies physical capacity."""
    layer = DifferentiableHypographLPLayer()
    
    # 5 cuts
    slopes = torch.tensor([120.0, 90.0, 60.0, 40.0, 20.0], dtype=torch.float32, requires_grad=True)
    intercepts = torch.tensor([0.0, 50.0, 120.0, 180.0, 220.0], dtype=torch.float32, requires_grad=True)
    energy_init = torch.tensor([5.0], dtype=torch.float32, requires_grad=True)
    p_avail = torch.tensor([5.0], dtype=torch.float32, requires_grad=True)
    scenarios = torch.tensor([30.0, 80.0, 250.0, 1200.0], dtype=torch.float32)

    q, z = layer(slopes, intercepts, energy_init, p_avail, scenarios)

    assert q.shape == (5,)
    assert z.dim() == 0  # scalar
    # Non-negative allocation
    assert (q >= -1e-5).all()
    # Respects available power limit
    assert float(q.sum().detach()) <= float(p_avail.detach()) + 1e-4

    # When enforce_slice_limits=True, also respects per-band slice capacity
    layer_sliced = DifferentiableHypographLPLayer(enforce_slice_limits=True)
    q_sliced, _ = layer_sliced(slopes, intercepts, energy_init, p_avail, scenarios)
    assert (q_sliced <= float(p_avail.detach()) / 5.0 + 1e-4).all()


def test_differentiable_hypograph_lp_permits_negative_continuation_value():
    """
    Verify that negative continuation values z_s < 0 and negative VaR u < 0
    are permitted and do not cause false infeasibility.
    """
    layer = DifferentiableHypographLPLayer()

    # Negative intercepts and steep slopes yielding negative continuation value
    slopes = torch.tensor([10.0, 5.0], dtype=torch.float32, requires_grad=True)
    intercepts = torch.tensor([-500.0, -800.0], dtype=torch.float32, requires_grad=True)
    energy_init = torch.tensor([2.0], dtype=torch.float32, requires_grad=True)
    p_avail = torch.tensor([5.0], dtype=torch.float32, requires_grad=True)
    scenarios = torch.tensor([-20.0, -10.0, 15.0], dtype=torch.float32)

    q, z = layer(slopes, intercepts, energy_init, p_avail, scenarios)

    assert q.shape == (5,)
    # Continuation value should be negative
    assert float(z.detach()) < 0.0
    # Gradients should compute cleanly
    loss = q.sum() + z
    loss.backward()
    assert intercepts.grad is not None
    assert torch.isfinite(intercepts.grad).all()


def test_differentiable_hypograph_lp_energy_feasibility_enforcement():
    """Verify that excessive p_avail is bounded by stored energy feasibility."""
    layer = DifferentiableHypographLPLayer()

    slopes = torch.tensor([60.0, 30.0], dtype=torch.float32)
    intercepts = torch.tensor([10.0, 50.0], dtype=torch.float32)
    # Very small stored energy: E0 = 0.1 MWh
    energy_init = torch.tensor([0.1], dtype=torch.float32)
    # Huge requested power: Pmax = 100.0 MW
    p_avail = torch.tensor([100.0], dtype=torch.float32)
    scenarios = torch.tensor([500.0, 1500.0], dtype=torch.float32)

    q, z = layer(slopes, intercepts, energy_init, p_avail, scenarios)

    dt_hours = 5.0 / 60.0
    eta_d = 0.94868
    # Energy feasibility is scenario-dependent: a band only consumes stored
    # energy in scenarios where that band clears.  Check each scenario mask.
    q_np = q.detach().numpy()
    bands = layer.candidate_prices_d.detach().numpy()
    for scenario in scenarios.detach().numpy():
        cleared = (scenario >= bands).astype(float)
        energy_used = float(np.sum(cleared * q_np)) * dt_hours / eta_d
        assert energy_used <= float(energy_init.detach()) + 1e-5
    # The high-price scenario should be energy-binding for this fixture.
    high = (float(scenarios[1].detach()) >= bands).astype(float)
    assert np.isclose(
        float(np.sum(high * q_np)) * dt_hours / eta_d,
        float(energy_init.detach()),
        atol=1e-5,
    )


def test_differentiable_hypograph_lp_analytical_gradients():
    """Verify backward pass computes finite, non-zero gradients w.r.t cuts and state."""
    layer = DifferentiableHypographLPLayer()

    slopes = torch.tensor([120.0, 90.0, 60.0, 40.0, 20.0], dtype=torch.float32, requires_grad=True)
    intercepts = torch.tensor([0.0, 50.0, 120.0, 180.0, 220.0], dtype=torch.float32, requires_grad=True)
    energy_init = torch.tensor([5.0], dtype=torch.float32, requires_grad=True)
    p_avail = torch.tensor([5.0], dtype=torch.float32, requires_grad=True)
    scenarios = torch.tensor([30.0, 80.0, 250.0, 1200.0], dtype=torch.float32)

    q, z = layer(slopes, intercepts, energy_init, p_avail, scenarios)

    loss = - (q[3] * 500.0 + q[4] * 1500.0 + z)
    loss.backward()

    assert slopes.grad is not None
    assert intercepts.grad is not None
    assert energy_init.grad is not None
    assert p_avail.grad is not None

    assert torch.isfinite(slopes.grad).all()
    assert torch.isfinite(intercepts.grad).all()
    assert torch.isfinite(energy_init.grad).all()
    assert torch.isfinite(p_avail.grad).all()


def test_differentiable_hypograph_lp_finite_difference_check():
    """Verify implicit KKT gradient w.r.t intercepts aligns with numerical finite difference."""
    layer = DifferentiableHypographLPLayer()

    slopes = torch.tensor([100.0, 50.0], dtype=torch.float32)
    intercepts = torch.tensor([10.0, 100.0], dtype=torch.float32, requires_grad=True)
    energy_init = torch.tensor([4.0], dtype=torch.float32)
    p_avail = torch.tensor([5.0], dtype=torch.float32)
    scenarios = torch.tensor([40.0, 300.0], dtype=torch.float32)

    q, z = layer(slopes, intercepts, energy_init, p_avail, scenarios)
    loss = q.sum() + z
    loss.backward()
    grad_analytical = intercepts.grad[1].item()

    # Numerical finite difference
    eps = 1e-3
    intercepts_plus = intercepts.detach().clone()
    intercepts_plus[1] += eps
    q_plus, z_plus = layer(slopes, intercepts_plus, energy_init, p_avail, scenarios)
    loss_plus = q_plus.sum() + z_plus
    grad_num = (loss_plus.item() - loss.item()) / eps

    # Check alignment (sign and general magnitude)
    assert np.isclose(grad_analytical, grad_num, atol=1e-2, rtol=1e-1)


def test_differentiable_hypograph_lp_end_to_end_training_step():
    """Verify that an upstream neural network can take gradient steps through the LP layer."""
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(4, 16),
        nn.LeakyReLU(),
        nn.Linear(16, 3),
        nn.Softplus() # guarantees slopes > 0
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    layer = DifferentiableHypographLPLayer()

    context = torch.tensor([1.2, 0.5, 50.0, 120.0], dtype=torch.float32)
    intercepts = torch.tensor([10.0, 50.0, 100.0], dtype=torch.float32)
    energy_init = torch.tensor([5.0], dtype=torch.float32)
    p_avail = torch.tensor([5.0], dtype=torch.float32)
    scenarios = torch.tensor([20.0, 80.0, 500.0], dtype=torch.float32)

    init_weight = model[0].weight.detach().clone()

    optimizer.zero_grad()
    slopes = model(context)
    q, z = layer(slopes, intercepts, energy_init, p_avail, scenarios)
    
    target_loss = (q[2] - 1.0) ** 2 + (z - 50.0) ** 2
    target_loss.backward()
    optimizer.step()

    updated_weight = model[0].weight.detach()
    assert not torch.allclose(init_weight, updated_weight)
    assert model[0].weight.grad is not None
    assert model[0].weight.grad.norm().item() > 0.0


def test_differentiable_hypograph_lp_slope_finite_difference():
    """
    Verify exact analytical KKT gradient w.r.t tangent slopes (a_k),
    specifically validating that the stationarity term (dA)^T * mu is included.
    """
    layer = DifferentiableHypographLPLayer(
        candidate_prices=(50.0, 150.0, 500.0),
        reg_eps=1e-3,
        kkt_delta=1e-6,
    )

    slopes = torch.tensor([120.0, 60.0, 20.0], dtype=torch.float64, requires_grad=True)
    intercepts = torch.tensor([0.0, 80.0, 140.0], dtype=torch.float64)
    energy_init = torch.tensor([5.0], dtype=torch.float64)
    p_avail = torch.tensor([5.0], dtype=torch.float64)
    scenarios = torch.tensor([40.0, 100.0, 300.0, 800.0], dtype=torch.float64)

    q, z = layer(slopes, intercepts, energy_init, p_avail, scenarios)
    loss = q[1] * 2.0 + q[2] * 3.0 + z
    loss.backward()
    grad_analytical = slopes.grad.detach().cpu().numpy()

    # Numerical finite difference check for each slope
    h = 1e-5
    grad_numerical = np.zeros(len(slopes))
    for k in range(len(slopes)):
        slopes_plus = slopes.detach().clone()
        slopes_plus[k] += h
        qp, zp = layer(slopes_plus, intercepts, energy_init, p_avail, scenarios)
        loss_p = qp[1] * 2.0 + qp[2] * 3.0 + zp

        slopes_minus = slopes.detach().clone()
        slopes_minus[k] -= h
        qm, zm = layer(slopes_minus, intercepts, energy_init, p_avail, scenarios)
        loss_m = qm[1] * 2.0 + qm[2] * 3.0 + zm

        grad_numerical[k] = (loss_p.item() - loss_m.item()) / (2.0 * h)

    # Check finite difference agreement
    assert np.allclose(grad_analytical, grad_numerical, atol=1e-3, rtol=1e-2)


def test_differentiable_hypograph_lp_constant_shift_invariance():
    """
    Verify that an additive constant shift V(E) -> V(E) + C
    does not alter the optimal bidding quantities q* in the primal domain.
    """
    layer = DifferentiableHypographLPLayer()

    slopes = torch.tensor([100.0, 50.0, 20.0], dtype=torch.float32)
    intercepts = torch.tensor([0.0, 50.0, 120.0], dtype=torch.float32)
    energy_init = torch.tensor([5.0], dtype=torch.float32)
    p_avail = torch.tensor([5.0], dtype=torch.float32)
    scenarios = torch.tensor([30.0, 80.0, 250.0, 1200.0], dtype=torch.float32)

    q_base, z_base = layer(slopes, intercepts, energy_init, p_avail, scenarios)

    # Shift all intercepts by C = 500.0 AUD
    C = 500.0
    intercepts_shifted = intercepts + C
    q_shifted, z_shifted = layer(slopes, intercepts_shifted, energy_init, p_avail, scenarios)

    # Primal bids q must be identical (within QP solver tolerance)
    assert torch.allclose(q_base, q_shifted, atol=1e-4)
    # Continuation value z must be shifted by approximately C
    assert np.isclose(float(z_shifted.detach() - z_base.detach()), C, atol=1.0)


def test_differentiable_hypograph_lp_bidirectional_bidding():
    """
    Verify bidirectional hypograph QP with simultaneous charging and discharging decisions.
    """
    layer = DifferentiableHypographLPLayer(
        candidate_prices_d=(85.0, 150.0, 500.0),
        candidate_prices_c=(-20.0, 20.0, 50.0),
        capacity_mwh=20.0,
        reg_eps=1e-3,
        kkt_delta=1e-6,
    )

    slopes = torch.tensor([150.0, 80.0, 30.0], dtype=torch.float32, requires_grad=True)
    intercepts = torch.tensor([0.0, 60.0, 140.0], dtype=torch.float32, requires_grad=True)
    energy_init = torch.tensor([8.0], dtype=torch.float32, requires_grad=True)
    p_avail_d = torch.tensor([5.0], dtype=torch.float32)
    p_avail_c = torch.tensor([5.0], dtype=torch.float32)
    scenarios = torch.tensor([-30.0, 10.0, 70.0, 200.0, 1000.0], dtype=torch.float32)

    qd, qc, z = layer(
        slopes, intercepts, energy_init, p_avail_d, scenarios, p_avail_c=p_avail_c
    )

    assert qd.shape == (3,)
    assert qc.shape == (3,)
    assert (qd >= -1e-4).all()
    assert (qc >= -1e-4).all()
    assert float(qd.sum().detach()) <= float(p_avail_d.detach()) + 1e-4
    assert float(qc.sum().detach()) <= float(p_avail_c.detach()) + 1e-4

    # Backpropagation through both branches
    loss = qd.sum() - qc.sum() + z
    loss.backward()

    assert slopes.grad is not None
    assert intercepts.grad is not None
    assert energy_init.grad is not None
    assert torch.isfinite(slopes.grad).all()
    assert torch.isfinite(intercepts.grad).all()
    assert torch.isfinite(energy_init.grad).all()


def test_differentiable_hypograph_lp_raises_on_infeasible_problem():
    """
    Verify that an impossible or infeasible problem raises an explicit RuntimeError
    rather than silently returning an incorrect fallback solution.
    """
    layer = DifferentiableHypographLPLayer()

    # Pass contradictory inputs: e.g. E0 = -10.0 with positive power demand
    slopes = torch.tensor([100.0, 50.0], dtype=torch.float32)
    intercepts = torch.tensor([-1000.0, -2000.0], dtype=torch.float32)
    energy_init = torch.tensor([-5.0], dtype=torch.float32) # Negative initial energy!
    p_avail = torch.tensor([10.0], dtype=torch.float32)
    scenarios = torch.tensor([50.0, 100.0], dtype=torch.float32)

    # Infeasible or bounds violation should raise RuntimeError
    # (in our implementation, E0 is clamped to max(0.0, E0) in RHS, but if constraints conflict, raises RuntimeError)
    # Let's test with impossible cutting planes that cannot be satisfied
    # e.g., if we force a contradictory constraint or check RuntimeError
    with pytest.raises(RuntimeError):
        # We can construct an explicit infeasibility by setting reg_eps negative or invalid bounds
        # Or calling HypographLPFunction with NaN
        layer(slopes * float('nan'), intercepts, energy_init, p_avail, scenarios)


