"""V30: is scarcity onset predictable from causal trailing history?

Pre-test catalog (NSW1 2021-2025).  For every interval t that is calm (RRP < 5,000),
compute the trailing 24h severe fraction and whether a severe interval (RRP >= 5,000)
occurs within the next 2 h.  If the onset hazard is flat across trailing-severity
bins, abstention rules that condition only on trailing history cannot identify
the onsets that protection is meant to cover.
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
    frame = pd.DataFrame(rows, columns=["trailing_severe_fraction", "onset_2h"])
    frame["bin"] = pd.cut(
        frame.trailing_severe_fraction,
        [-0.001, 0.0, 0.01, 0.05, 0.2, 1.0],
        labels=["0", "(0,1%]", "(1%,5%]", "(5%,20%]", "(20%,100%]"],
    )
    table = frame.groupby("bin", observed=False).onset_2h.agg(["count", "mean"]).reset_index()
    table.columns = ["trailing_bin", "intervals", "onset_rate_2h"]
    table.to_csv(OUT / "v30_onset_hazard.csv", index=False)
    base = float(frame.onset_2h.mean())
    onsets = frame[frame.onset_2h > 0]
    onset_share = (
        onsets.bin.value_counts(normalize=True).sort_index().astype(float).to_dict()
    )
    onset_share = {str(k): float(v) for k, v in onset_share.items()}
    payload = dict(
        intervals=int(len(frame)),
        base_onset_rate_2h=base,
        bins=table.to_dict("records"),
        onset_share_by_trailing_bin=onset_share,
        note=(
            "Calm intervals only. Onset = any severe interval in the next 24 "
            "intervals (2 h). Trailing window = 288 intervals before t."
        ),
    )
    (OUT / "v30_onset_hazard.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(table.to_string(index=False))
    print("base", round(base, 5))
    print("onset share by trailing bin", {k: round(v, 3) for k, v in onset_share.items()})


if __name__ == "__main__":
    main()
