"""Test the top-10 predeclared grid ladders on the frozen panel."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from v25_common import evaluate_event
from v27_regime_selection import TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    row, _, _ = evaluate_event(job["event"], job["controller"], collect_diagnostics=False)
    return dict(
        candidate=job["candidate"],
        event=job["event"],
        revenue=float(row["incremental_battery_aud"]),
    )


def main() -> None:
    validation = pd.read_csv(OUT / "v27_grid_selection_validation.csv")
    top = validation.head(10)
    ladders = {
        item["candidate"]: item["ladder"]
        for item in json.loads((OUT / "v27_grid_independent.json").read_text())["ladders"]
    }
    jobs = []
    for row in top.itertuples(index=False):
        controller = dict(
            name=row.candidate,
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            ladder=ladders[row.candidate],
            reserve_mwh=0.0,
            beta_cvar=0.05,
        )
        for event in TEST:
            jobs.append(dict(candidate=row.candidate, event=event, controller=controller))
    with ProcessPoolExecutor(max_workers=6) as executor:
        raw = pd.DataFrame(list(executor.map(_job, jobs)))
    raw.to_csv(OUT / "v27_grid_top_test_returns.csv", index=False)
    pivot = raw.pivot(index="candidate", columns="event", values="revenue")
    scalar = pd.read_csv(OUT / "v27_scalar_returns.csv").set_index("event").revenue
    test_mean = pivot[TEST].mean(axis=1)
    table = top.copy()
    table["test_mean"] = table.candidate.map(test_mean)
    table["test_gain_scalar"] = table.test_mean - float(scalar.loc[TEST].mean())
    table["test_rank"] = table.test_mean.rank(ascending=False).astype(int)
    table.to_csv(OUT / "v27_grid_top_test.csv", index=False)
    rho, p = spearmanr(table.score, table.test_mean)
    payload = dict(
        top=table.to_dict("records"),
        spearman=float(rho),
        spearman_p=float(p),
        best_test=table.loc[table.test_mean.idxmax()].to_dict(),
        worst_test=table.loc[table.test_mean.idxmin()].to_dict(),
        test_spread=float(table.test_mean.max() - table.test_mean.min()),
    )
    (OUT / "v27_grid_top_test.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(table[["candidate", "score", "test_mean", "test_gain_scalar", "test_rank"]].to_string(index=False))
    print("spearman", round(rho, 3), "p", round(p, 3), "spread", round(payload["test_spread"], 1))


if __name__ == "__main__":
    main()
