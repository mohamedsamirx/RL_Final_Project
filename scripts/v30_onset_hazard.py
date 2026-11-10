"""V30: is scarcity onset predictable from causal trailing history?

Two measurements on the pre-test NSW1 catalog:

* warning observations: every calm interval, and whether a severe interval
  occurs in the next 2 h.  One episode can contribute many warnings.
* unique onsets: the first severe interval of each catalog episode; the
  trailing 24 h before that start.

The second is the policy-relevant quantity for abstention rules.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v30"
SEVERE = 5000.0
WINDOW = 288
HORIZON = 24
BINS = [-0.001, 0.0, 0.01, 0.05, 0.2, 1.0]
LABELS = ["0", "(0,1%]", "(1%,5%]", "(5%,20%]", "(20%,100%]"]


def _bin(frame: pd.DataFrame) -> pd.Series:
    return pd.cut(
        frame.trailing_severe_fraction,
        BINS,
        labels=LABELS,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(ROOT / "data/expanded/v27_events/nsw1_prices_2021_2025.parquet")
    price = panel.RRP.to_numpy(float)
    severe = (price >= SEVERE).astype(float)
    csum = np.concatenate([[0.0], np.cumsum(severe)])
    n = len(price)

    rows = []
    for t in range(WINDOW, n - HORIZON):
        if severe[t] > 0:
            continue
        trailing = (csum[t] - csum[t - WINDOW]) / WINDOW
        onset = severe[t + 1 : t + 1 + HORIZON].any()
        rows.append((trailing, float(onset)))
    warnings = pd.DataFrame(rows, columns=["trailing_severe_fraction", "onset_2h"])
    warnings["bin"] = _bin(warnings)
    warning_table = (
        warnings.groupby("bin", observed=False)
        .onset_2h.agg(["count", "mean"])
        .reset_index()
    )
    warning_table.columns = ["trailing_bin", "warning_intervals", "warning_onset_rate_2h"]

    catalog = pd.read_csv(ROOT / "data/expanded/v27_events/catalog.csv")
    catalog["start_ts"] = pd.to_datetime(catalog.start)
    timestamps = panel.ts.to_numpy()
    onset_rows = []
    for start in catalog.start_ts:
        t0 = int(np.searchsorted(timestamps, np.datetime64(start)))
        if t0 < WINDOW or t0 >= n:
            continue
        onset_rows.append((csum[t0] - csum[t0 - WINDOW]) / WINDOW)
    onsets = pd.DataFrame({"trailing_severe_fraction": onset_rows})
    onsets["bin"] = _bin(onsets)
    onset_table = (
        onsets.groupby("bin", observed=False)
        .size()
        .rename("unique_onsets")
        .reset_index()
    )
    total = int(onset_table.unique_onsets.sum())
    onset_table["unique_onset_share"] = onset_table.unique_onsets / max(1, total)
    onset_table = onset_table.rename(columns={"bin": "trailing_bin"})
    table = warning_table.merge(onset_table, on="trailing_bin", how="left")
    table.to_csv(OUT / "v30_onset_hazard.csv", index=False)

    warning_share = (
        warnings[warnings.onset_2h > 0].bin.value_counts(normalize=True).sort_index()
    )
    payload = dict(
        warning_intervals=int(len(warnings)),
        warning_base_onset_rate_2h=float(warnings.onset_2h.mean()),
        unique_onsets=total,
        bins=table.to_dict("records"),
        warning_share_by_trailing_bin={
            str(k): float(v) for k, v in warning_share.items()
        },
        unique_onset_share_by_trailing_bin={
            str(row.trailing_bin): float(row.unique_onset_share)
            for row in onset_table.itertuples(index=False)
        },
        note=(
            "Warning rows count calm intervals; a single episode can contribute "
            "many warnings. Unique onsets count the first severe interval of "
            "each catalog episode and use the trailing 24 h before that start."
        ),
    )
    (OUT / "v30_onset_hazard.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(table.to_string(index=False))
    print("unique onsets", total)
    print("warning base", round(payload["warning_base_onset_rate_2h"], 5))


if __name__ == "__main__":
    main()
