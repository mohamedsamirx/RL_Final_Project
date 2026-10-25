import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest


def module(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "confirmatory_test_runner", directory / "run_confirmatory.py"
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_original_solver_telemetry_preserves_result_and_explains_near_zero_gap(
    monkeypatch,
):
    m = module(monkeypatch)
    returned = SimpleNamespace(
        fun=7e-17, mip_dual_bound=0.0, mip_gap=1.0, success=True, status=0
    )

    def solve(*args, **kwargs):
        return returned

    monkeypatch.setattr(m.physics, "milp", solve)
    with m.solver_telemetry() as rows:
        assert m.physics.milp("unchanged argument") is returned
    assert m.physics.milp is solve
    assert len(rows) == 1 and rows[0]["relative_gap"] == 1
    assert rows[0]["absolute_gap_aud"] == 7e-17


def test_original_solver_restored_after_exception(monkeypatch):
    m = module(monkeypatch)
    original = m.physics.milp
    with pytest.raises(RuntimeError, match="interrupted"):
        with m.solver_telemetry():
            raise RuntimeError("interrupted")
    assert m.physics.milp is original
