"""Analyze the predeclared 210-ladder grid on the independent block."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from v25_common import evaluate_event
from v27_regime_selection import TEST

OUT = Path(__file__).resolve().parents[1] / "reports/v27"
EVENTS = [
    "v27_val_2024_01_long_moderate",
    "v27_val_2024_05_long_highopp",
    "v27_val_2024_06_calm",
    "v27_val_2024_09_single15k",
    "v27_val_2024_11_long",
    "v27_val_2024_12_short",
    "v27_val_2025_03_cluster",
    "v27_val_2025_05_long",
]


def _test_job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    row, _, _ = evaluate_event(job["event"], job["controller"], collect_diagnostics=False)
    return dict(event=job["event"], revenue=float(row["incremental_battery_aud"]))


def main(run_test: bool = False) -> None:
    pivot = pd.read_csv(OUT / "v27_grid_independent_pivot.csv", index_col=0)
    scalar = pd.read_csv(OUT / "v27_independent_scalar.csv").set_index("event").revenue
    norm = pivot[EVENTS].to_numpy(float) / scalar.loc[EVENTS].to_numpy(float)[None, :]
    scores = pd.Series(
        norm.mean(axis=1) + 0.25 * norm.min(axis=1), index=pivot.index
    )
    order = scores.sort_values(ascending=False)
    pool_payload = json.loads((OUT / "v27_candidate_returns.json").read_text())
    pool = {
        item["candidate"]: tuple(map(tuple, item["ladder"]))
        for item in pool_payload["pool"]
    }
    ladders = {
        item["candidate"]: tuple(map(tuple, item["ladder"]))
        for item in json.loads((OUT / "v27_grid_independent.json").read_text())["ladders"]
    }
    pool_lookup = {ladder: name for name, ladder in pool.items()}
    ladder_to_grid = {ladder: name for name, ladder in ladders.items()}
    shared_pool = [name for name in pool if pool[name] in ladder_to_grid]
    shared_grid = [ladder_to_grid[pool[name]] for name in shared_pool]
    test_means = pd.read_csv(OUT / "v27_candidate_returns_pivot.csv", index_col=0)[
        TEST
    ].mean(axis=1)
    rho, rho_p = spearmanr(scores.loc[shared_grid], test_means.loc[shared_pool])
    rows = []
    for candidate in order.index[:20]:
        rows.append(
            dict(
                candidate=candidate,
                ladder=ladders[candidate],
                score=float(scores[candidate]),
                mean_ratio=float(norm[pivot.index.get_loc(candidate)].mean()),
                min_ratio=float(norm[pivot.index.get_loc(candidate)].min()),
                matches_pool=pool_lookup.get(ladders[candidate]),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "v27_grid_selection_validation.csv", index=False)
    selected = rows[0]
    payload = dict(
        events=EVENTS,
        n_candidates=len(pivot),
        selected=selected,
        spearman=float(rho),
        spearman_p=float(rho_p),
        shared_candidates=len(shared_pool),
        top20=rows,
        note=(
            "The selected ladder is evaluated on the frozen 14-window test only "
            "if --test is passed; otherwise its test value is reported as null."
        ),
    )
    if run_test:
        controller = dict(
            name=selected["candidate"],
            kind="lp",
            value="hand",
            base_value=110.0,
            scarcity_value=40.0,
            ladder=[list(item) for item in selected["ladder"]],
            reserve_mwh=0.0,
            beta_cvar=0.05,
        )
        jobs = [dict(event=event, controller=controller) for event in TEST]
        with ProcessPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(_test_job, jobs))
        values = pd.DataFrame(results).set_index("event").revenue.reindex(TEST)
        scalar_test = pd.read_csv(OUT / "v27_scalar_returns.csv").set_index("event").revenue
        payload["test"] = dict(
            mean=float(values.mean()),
            regret_scalar=float((scalar_test - values).mean()),
            values=values.tolist(),
        )
        values.to_csv(OUT / "v27_grid_selected_test.csv")
    (OUT / "v27_grid_selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: payload[key]
                for key in ("selected", "spearman", "spearman_p", "test")
                if key in payload
            },
            indent=2,
        )
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    main(run_test=args.test)
