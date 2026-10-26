import sys
from pathlib import Path
import numpy as np
import pytest
from solar_bidding.model import Battery
from solar_bidding.fcas import solve_joint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from inventory_value_core import absolute_inventory_value, choose_reserve, reserve_gain, curve_for  # noqa: E402


def test_initial_inventory_mark_is_restored_before_learning():
    b = Battery()
    for e in [0., 2., 10., 20.]:
        # Inside the no-arbitrage band, holding energy gives solver return
        # zero but absolute marked continuation 80*e.
        paths = np.zeros((1,2,3))
        paths[:,:,0] = 80.
        plan = solve_joint(b, e, paths, 80., 0.)
        np.testing.assert_allclose(absolute_inventory_value(plan.returns[0], e, 80), 80*e, atol=1e-6)


def test_activation_opportunity_cost_reverses_capacity_only_decision():
    b, grid = Battery(), np.arange(21)
    action = np.array([0,0,0,20,0,0], dtype=float)
    capacity = choose_reserve(b, 20, action, 0, 12, 0, 0, grid, 80*grid)[0]
    valued = choose_reserve(b, 20, action, 0, 12, 0, 57/300, grid, 80*grid)[0]
    assert capacity == 4 and valued == 0


@pytest.mark.parametrize('seed', range(8))
def test_piecewise_filter_dominates_dense_reserve_grid(seed):
    rng, b, grid = np.random.default_rng(seed), Battery(), np.arange(21)
    energy = rng.uniform(.1, 20)
    discharge = min(rng.uniform(0,10),energy*.95/DT)
    nominal = energy-discharge/(12*.95)
    action = np.array([0,discharge,rng.uniform(),nominal,0,0])
    curve = rng.normal(size=21).cumsum()*50
    p,q,z,prob = rng.uniform(-100,200),rng.uniform(0,10),rng.uniform(0,20),rng.uniform(0,1)
    r,value,candidates,_ = choose_reserve(b,energy,action,p,q,z,prob,grid,curve)
    dense = np.linspace(0,candidates.max(),301)
    assert value >= max(reserve_gain(b,energy,action,v,p,q,z,prob,grid,curve) for v in dense)-1e-8
    assert 0<=r<=4


DT=1/12


def test_charging_excludes_reserve_and_flat_zero_cash_prefers_zero():
    b,grid=Battery(),np.arange(21)
    assert choose_reserve(b,10,[1,0,0,10+.95/12,1,0],10,100,0,.1,grid,np.zeros(21))[0]==0
    assert choose_reserve(b,10,[0,0,0,10,0,0],0,0,0,0,grid,np.zeros(21))[0]==0


def test_scalar_and_curve_controls_separate_shape_from_context():
    grid=np.arange(21)
    a,b=grid**2,3*grid**2
    np.testing.assert_allclose(curve_for('context_linear',grid,b,a,80),60*(grid-10))
    np.testing.assert_array_equal(curve_for('mean_curve',grid,b,a,80),a)
    np.testing.assert_array_equal(curve_for('context_curve',grid,b,a,80),b)


def test_invalid_probability_rejected():
    with pytest.raises(ValueError):
        choose_reserve(Battery(),10,[0,0,0,10,0,0],1,1,0,2,np.arange(21),np.zeros(21))


def test_linear_ridge_value_and_adjacent_slope_targets_commute():
    from sklearn.linear_model import Ridge
    rng=np.random.default_rng(5)
    x,y,test=rng.normal(size=(51,18)),rng.normal(size=(51,21)),rng.normal(size=(12,18))
    value=Ridge(alpha=100).fit(x,y).predict(test)
    slopes=Ridge(alpha=100).fit(x,np.diff(y,axis=1)).predict(test)
    np.testing.assert_allclose(np.diff(value,axis=1),slopes,atol=1e-12)
