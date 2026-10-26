"""Execute all pre-specified V4 mechanism cells without altering old results."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import scipy
import run_fcas
from mechanism_core import solve_components, statistics
from solar_bidding.fcas_learning import JointEnsemble

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mechanism"
BANK = ROOT / "data/mechanism"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CachedPaths:
    def __init__(self, paths, start):
        self.bank, self.start = paths, start

    def point_cube(self, frame, start, end):
        assert start == self.start and len(self.bank) == end - start
        return np.zeros((end - start, 1))

    def paths(self, point, t, stamp, horizon):
        return self.bank[t - self.start, :, :horizon]


@contextmanager
def component_solver(settings):
    original = run_fcas.solve_joint
    diagnostics = []

    def solve(b, energy, paths, terminal, limit, risk, alpha):
        assert risk == 0
        result = solve_components(b, energy, paths, terminal, limit, **settings)
        diagnostics.append(result.certificate)
        return result

    run_fcas.solve_joint = solve
    try:
        yield diagnostics
    finally:
        run_fcas.solve_joint = original


def shared_bank(frame, c, window, start, end):
    path = BANK / f"{window}_paths.npz"
    model = JointEnsemble(frame, c, c["fixed_selection"]["scenario_variant"])
    with np.load(ROOT / "reports/confirmatory" / window / "local_model_weights.npz") as saved:
        np.testing.assert_array_equal(model.initial_weights, saved["A_initial"])
    if path.exists():
        return np.load(path)["paths"]
    raw = model.point_cube(frame, start, end)
    bank = np.zeros((end - start, c["scenarios"], c["horizon"], 3))
    moments = []
    for t in range(start, end):
        h = min(c["horizon"], end - t)
        paths = model.paths(raw[t - start], t, frame.timestamp.iloc[t], h)
        bank[t - start, :, :h] = paths
        stats = statistics(paths)
        moments.append(dict(decision_index=t, horizon=h,
                            mean_abs_price_solar_covariance=float(np.abs(stats["pz"] - stats["p"] * stats["z"]).mean()),
                            mean_solar_envelope_width_mw=float((stats["high"] - stats["low"]).mean())))
    # Prove this reconstructed bank follows the original deterministic generator
    # and its maturity/issued-bound trace, not a newly fitted ensemble selector.
    trace = pd.DataFrame(model.trace)
    reference = pd.read_csv(ROOT / "reports/confirmatory" / window / "B_scenario_on_synthetic_stress_maturity.csv")
    for col in trace.select_dtypes(include="number"):
        np.testing.assert_allclose(trace[col], reference[col], atol=1e-9, rtol=1e-10)
    assert trace.variant.equals(reference.variant)
    folder = OUT / window
    trace.to_csv(folder / "shared_maturity.csv", index=False)
    pd.DataFrame(moments).to_csv(folder / "forecast_moments.csv", index=False)
    np.savez_compressed(path, paths=bank)
    return bank


def main():
    OUT.mkdir(exist_ok=True)
    BANK.mkdir(exist_ok=True)
    protocol = json.loads((ROOT / "configs/mechanism.json").read_text())
    c = json.loads((ROOT / protocol["base_config"]).read_text())
    windows = [w for w in c["windows"] if w["name"] in protocol["windows"]]
    sources = [Path(__file__), ROOT / "scripts/mechanism_core.py", ROOT / "scripts/run_fcas.py",
               ROOT / "configs/mechanism.json", ROOT / "docs/mechanism_protocol.md",
               ROOT / protocol["base_config"], *sorted((ROOT / "src/solar_bidding").glob("*.py"))]
    sources += [ROOT / "data/expanded" / w["name"] / "market.csv" for w in windows]
    sources += sorted((ROOT / "reports/confirmatory").rglob("*_metrics.json"))
    sources += sorted((ROOT / "reports/confirmatory").rglob("*_trajectory.csv"))
    sources += sorted((ROOT / "reports/confirmatory").rglob("*_maturity.csv"))
    sources += sorted((ROOT / "reports/confirmatory").rglob("local_model_weights.npz"))
    spec = dict(protocol=protocol, base_config=c, fingerprints={str(p.relative_to(ROOT)): digest(p) for p in sources},
                environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                exposure="All periods previously observed; exploratory mechanisms only")
    spec_path = OUT / "run_spec.json"
    if spec_path.exists():
        assert json.loads(spec_path.read_text()) == spec, "Source/data/environment drift: preserve run before replacing"
    else:
        spec_path.write_text(json.dumps(spec, indent=2) + "\n")
        (OUT / "execution_lock.json").write_text(json.dumps(dict(frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            config_sha256=digest(ROOT / "configs/mechanism.json"), spec_sha256=digest(spec_path)), indent=2) + "\n")
    all_metrics, bank_manifest = [], []
    for w in windows:
        window = w["name"]
        folder = OUT / window
        folder.mkdir(exist_ok=True)
        frame = run_fcas.load(w)
        start = (c["train_days"] + c["calibration_days"] + c["validation_days"]) * 288
        end = start + w["test_days"] * 288
        paths = shared_bank(frame, c, window, start, end)
        bank_path = BANK / f"{window}_paths.npz"
        bank_manifest.append(dict(window=window, path=str(bank_path.relative_to(ROOT)), sha256=digest(bank_path),
                                  array_sha256=hashlib.sha256(paths.tobytes()).hexdigest(), shape=list(paths.shape)))
        for variant, settings in protocol["variants"].items():
            for case in protocol["cases"]:
                key = f"{variant}_{case['mode']}_{case['activation']}"
                metric_path = folder / f"{key}_metrics.json"
                if metric_path.exists():
                    metrics = json.loads(metric_path.read_text())
                else:
                    cfg = dict(c, reserve_limit_mw=0 if case["mode"] == "off" else c["reserve_limit_mw"])
                    with component_solver(settings) as diagnostics:
                        tr, daily, metrics = run_fcas.simulate(frame, cfg, CachedPaths(paths, start), start, end,
                                                              variant, case["activation"], progress=True)
                    assert len(diagnostics) == len(tr)
                    tr.to_csv(folder / f"{key}_trajectory.csv", index=False)
                    daily.to_csv(folder / f"{key}_daily.csv", index=False)
                    telemetry = pd.DataFrame(diagnostics)
                    telemetry.insert(0, "timestamp", tr.timestamp)
                    telemetry.insert(0, "decision_index", np.arange(start, end))
                    telemetry.to_csv(folder / f"{key}_solver.csv", index=False)
                    metrics.update(window=window, reserve_mode=case["mode"], canonical_case=key,
                                   case_kind="new exploratory execution", bank_array_sha256=bank_manifest[-1]["array_sha256"])
                    metric_path.write_text(json.dumps(metrics, indent=2) + "\n")
                all_metrics.append(metrics)
                (OUT / "progress.json").write_text(json.dumps(dict(completed=len(all_metrics), total=24,
                    latest=f"{window}/{key}", updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=2) + "\n")
        del paths
    pd.DataFrame(all_metrics).to_csv(OUT / "metrics.csv", index=False)
    (OUT / "bank_manifest.json").write_text(json.dumps(bank_manifest, indent=2) + "\n")
    (OUT / "COMPLETE.json").write_text(json.dumps(dict(status="complete", runs=len(all_metrics), intervals=72576), indent=2) + "\n")


if __name__ == "__main__":
    main()
