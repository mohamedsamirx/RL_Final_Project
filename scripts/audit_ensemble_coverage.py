"""Audit the old coverage convention without changing a single trading decision."""

import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from solar_bidding.uncertainty import JointResidualBootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/calibration"


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    rng = np.random.default_rng(42)
    samples = rng.uniform(size=(100000, 8))
    truth = rng.uniform(size=100000)
    checks = []
    for method, expected in [("linear", 7 * 0.75 / 9), ("weibull", 0.75)]:
        lo, hi = np.quantile(samples, [0.125, 0.875], axis=1, method=method)
        coverage = float(((truth >= lo) & (truth <= hi)).mean())
        checks.append(
            {
                "method": method,
                "expected_uniform_coverage": expected,
                "measured_uniform_coverage": coverage,
            }
        )
        if abs(coverage - expected) > 0.004:
            raise AssertionError("Uniform calibration check failed")
    for name in ["may_uncertainty", "september_uncertainty"]:
        frame = pd.read_csv(ROOT / "data/expanded" / name / "market.csv")
        frame["timestamp"] = pd.to_datetime(frame.timestamp)
        model = JointResidualBootstrap().fit(frame, 4032, 6048)
        point = model.point_cube(frame, 8064, len(frame))
        hits = {m: np.zeros(2) for m in ["linear", "weibull"]}
        total = 0
        for t in range(8064, len(frame), 12):
            h = min(72, len(frame) - t)
            paths, _ = model.paths(point[t - 8064], t, frame.timestamp.iloc[t], h)
            actual = frame[["RRP", "solar_mw"]].iloc[t : t + h].to_numpy()
            for method in hits:
                lo, hi = np.quantile(paths, [0.125, 0.875], axis=0, method=method)
                hits[method] += ((actual >= lo) & (actual <= hi)).sum(axis=0)
            total += h
        old = pd.read_csv(
            ROOT / "reports/uncertainty" / name / "forecast_calibration.csv"
        )
        for j, signal in enumerate(["price", "solar"]):
            subset = old[old.signal == signal]
            original = float(np.average(subset.coverage_75, weights=subset.horizon))
            if abs(original - hits["linear"][j] / total) > 1e-12:
                raise AssertionError("Original diagnostics changed")
            rows.append(
                {
                    "window": name,
                    "signal": signal,
                    "original_linear_coverage": float(hits["linear"][j] / total),
                    "weibull_coverage": float(hits["weibull"][j] / total),
                    "forecast_target_count": total,
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "old_coverage_audit.csv", index=False)
    (OUT / "quantile_uniform_check.json").write_text(
        json.dumps(checks, indent=2) + "\n"
    )
    text = """# Correction: interpreting eight-scenario interval coverage

The previous report's numerical linear-quantile coverage was reproduced exactly.
The interpretation of 54–59% price coverage as strong evidence of poor calibration
was overstated. Those numbers alone confound forecast quality with finite-ensemble
quantile estimation. No trading decisions, economic values or scenario paths have
been changed by this audit.

For eight independent Uniform(0,1) samples and an independent truth, NumPy's
linear 12.5th/87.5th percentile endpoints have expected coverage
7 * 0.75 / 9 = 58.33%. The Weibull plotting-position convention yields 75% expected
coverage in that uniform example. A fixed-seed 100,000-case check reproduces both.
This is not a distribution-free coverage theorem for financial time series.
`weibull` here names a sample-quantile convention, not a fitted Weibull distribution.

On the SAME saved forecast procedure, price coverage is 58.75%/53.56% with linear
endpoints and 76.09%/69.91% with Weibull endpoints in May/September. September
still differs from the nominal level; there is no proof of joint path calibration.
Solar results are retained in old_coverage_audit.csv. Horizon observations overlap.

The new experiment reports both conventions for every method and also empirical
CRPS of the actual eight-member forecast distribution. A convention-only coverage
increase is not credited as a model improvement. Selection uses empirical CRPS,
not its iid fair correction: ECC-Q members are stratified, not iid draws.

Sources:
- [NumPy quantile methods](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html)
- [Schefzik, Thorarinsdottir and Gneiting (2013), ECC](https://arxiv.org/html/1302.7149v2)

The old report is retained with a prominent correction link. The original copy is
preserved under reports/archive/uncertainty_v3/README_original.md.
"""
    (OUT / "coverage_correction.md").write_text(text)
    previous = ROOT / "reports/uncertainty/README.md"
    archive = ROOT / "reports/archive/uncertainty_v3"
    archive.mkdir(exist_ok=True)
    backup = archive / "README_original.md"
    if not backup.exists():
        shutil.copy2(previous, backup)
    banner = "> **Coverage interpretation corrected:** the earlier 54–59% figures depend strongly on the eight-member quantile convention. See [the reproduced measurement audit](../calibration/coverage_correction.md). Trading results are unchanged.\n\n"
    if not previous.read_text().startswith("> **Coverage interpretation corrected:"):
        previous.write_text(banner + previous.read_text())
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
