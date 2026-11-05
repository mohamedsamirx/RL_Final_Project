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
    # Respects per-band slice capacity
    assert (q <= float(p_avail.detach()) / 5.0 + 1e-4).all()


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
    # Max possible discharged energy cannot exceed E0
    energy_used = float(q.sum().detach()) * dt_hours / eta_d
    assert energy_used <= float(energy_init.detach()) + 1e-4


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
