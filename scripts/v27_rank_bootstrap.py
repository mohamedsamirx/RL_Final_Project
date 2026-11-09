"""Event bootstrap of the validation-to-test rank correlation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v27_independent_selection import BLOCKS
from v27_regime_selection import CLEAN6, TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
THREE = ["feb_2025_long", "apr_2025", "oct_2025"]


def _bootstrap(pivot, events, family: str, reps: int = 2000) -> dict:
    validation = pivot[events].to_numpy(float)
    test_mean = pivot[TEST].mean(axis=1)
    if family == "normalized":
        scalar = pd.read_csv(OUT / "v27_independent_scalar.csv").set_index("event").revenue
        validation = validation / scalar.loc[events].to_numpy(float)[None, :]
    rng = np.random.default_rng(20261109)
    values = []
    for _ in range(reps):
        indices = rng.integers(0, len(events), size=len(events))
        sample = validation[:, indices]
        score = sample.mean(axis=1) + 0.25 * sample.min(axis=1)
        rho, _ = spearmanr(score, test_mean)
        values.append(float(rho))
    values = np.asarray(values)
    return dict(
        family=family,
        rho_p50=float(np.quantile(values, 0.5)),
        rho_p05=float(np.quantile(values, 0.05)),
        rho_p95=float(np.quantile(values, 0.95)),
        probability_positive=float((values > 0).mean()),
    )


def main() -> None:
    rows = []
    base = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)
    rows.append(dict(block="three_event", **_bootstrap(base, THREE, "raw")))
    regime = pd.read_csv(OUT / "v27_regime_pivot.csv", index_col=0)
    rows.append(dict(block="clean6", **_bootstrap(regime, list(CLEAN6), "raw")))
    independent = pd.read_csv(OUT / "v27_independent_pivot.csv", index_col=0)
    for block, events in BLOCKS.items():
        for family in ("raw", "normalized"):
            rows.append(
                dict(block=block, **_bootstrap(independent, events, family))
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v27_rank_bootstrap.csv", index=False)
    (OUT / "v27_rank_bootstrap.json").write_text(
        json.dumps(dict(rows=frame.to_dict("records")), indent=2) + "\n"
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
