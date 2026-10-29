import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from signed_advantage_core import SuffixGraph, stage, advantage


def test_delayed_cost_reverses_short_proxy():
    def step(t, e, path):
        return (0., e, 0) if t == 0 else (5.*e, e, 1)
    g = SuffixGraph(2, step)
    b0, b1, end = g.get(0, 1., 7), g.get(1, 0., 7), g.get(2, 0., 7)
    a = [advantage(g, b0, b1, 2.), advantage(g, b1, end, 0.)]
    assert sum(a) == -3.
    short = advantage(g, b0, b1, 2., 1)
    assert short == 2.
    assert advantage(g, b0, b1, 2., 2) == a[0]
    assert a[0] - short == -5.
    assert g.prefix(b0, 10) == 5.
    assert g.get(0, 1., 7) == b0
    assert g.get(0, 1., 8) != b0
    with pytest.raises(ValueError):
        g.prefix(b0, -1)


def test_mark_and_iterative_long_graph():
    assert stage(3., 12., 2., 1., 2., 5., 15.) == 6.
    g = SuffixGraph(2500, lambda t, e, p: (1., e, t))
    assert g.value(g.get(0, 1., 1)) == 2500.
    assert g.get(2500, 99., 1) == -1
    assert g.key(1, 1., 1) != g.key(1, 1.0000000000000002, 1)
