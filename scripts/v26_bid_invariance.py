"""V26 bid-level protection-learning substitution experiment.

At the same state (the hand controller's energy trajectory), compare the bid
submitted with a hand continuation value and with the ten-critic ensemble.
When a reserve row binds, the band price is pinned and the critic should not
change the bid.  The critic-sensitive fraction is measured as a function of the
scalar reserve depth R.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from solar_bidding.bdu_bidding import MARKET_CAP_2025_AUD

from v25_common import (
    EnsembleCritic,
    _controller_bid,
    battery,
    evaluate_event,
    load_critic,
    load_event,
)
from v26_common import OUT

RESERVES = [0.0, 4.0, 8.0, 12.0, 20.0]


def _bands(bid) -> tuple:
    return (
        tuple(
            sorted(
                (round(float(b.price_aud_mwh), 6), round(float(b.mw), 6))
                for b in bid.generation_bands
            )
        ),
        tuple(
            sorted(
                (round(float(b.price_aud_mwh), 6), round(float(b.mw), 6))
                for b in bid.consumption_bands
            )
        ),
    )


def _generation(bid) -> dict[float, float]:
    return {
        round(float(b.price_aud_mwh), 6): float(b.mw) for b in bid.generation_bands
    }


def _prepare_hand(reserve: float) -> dict:
    return dict(
        name="hand",
        kind="lp",
        value="hand",
        base_value=110.0,
        scarcity_value=40.0,
        reserve_mwh=float(reserve),
        ladder=None,
        beta_cvar=0.05,
    )


def _prepare_learned(reserve: float, paths: list[str]) -> dict:
    critics = [load_critic(path) for path in paths]
    return dict(
        name="learned",
        kind="lp",
        value="critic_ensemble",
        critic_paths=paths,
        reserve_mwh=float(reserve),
        ladder=None,
        beta_cvar=0.05,
        _critics=critics,
        _critic=EnsembleCritic(critics),
    )


def main(events: tuple[str, ...] = ("oct_2026_stress",)) -> None:
    paths = [str(OUT / "checkpoints" / f"expanded_seed_{seed}.pt") for seed in range(42, 52)]
    bat = battery()
    rows = []
    for event in events:
        frame, _start, _steps, _, _ = load_event(event)
        for reserve in RESERVES:
            hand = _prepare_hand(reserve)
            _, _, intervals = evaluate_event(
                event, hand, collect_diagnostics=True
            )
            energy = intervals.energy_before_mwh.to_numpy(float)
            learned = _prepare_learned(reserve, paths)
            stride = max(1, len(energy) // 252)
            for t in range(48, len(energy), stride):
                diag = {}
                bid_hand = _controller_bid(
                    dict(hand), frame, t, float(energy[t]), bat, MARKET_CAP_2025_AUD, diag=diag
                )
                bid_learned = _controller_bid(
                    dict(learned),
                    frame,
                    t,
                    float(energy[t]),
                    bat,
                    MARKET_CAP_2025_AUD,
                )
                duals = diag.get("reserve_duals", [])
                binding = any(row.get("binding", False) for row in duals)
                positive = any(
                    float(row.get("shadow_price_aud_mwh", 0.0)) > 1e-9
                    for row in duals
                )
                hand_gen = _generation(bid_hand)
                learned_gen = _generation(bid_learned)
                prices = set(hand_gen) | set(learned_gen)
                distance = sum(
                    abs(hand_gen.get(price, 0.0) - learned_gen.get(price, 0.0))
                    for price in prices
                )
                rows.append(
                    dict(
                        event=event,
                        reserve_mwh=float(reserve),
                        t=int(t),
                        price=float(frame.RRP.iloc[t]),
                        energy_mwh=float(energy[t]),
                        binding=bool(binding),
                        positive_dual=bool(positive),
                        identical=bool(_bands(bid_hand) == _bands(bid_learned)),
                        band_distance=float(distance),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "v26_bid_invariance.csv", index=False)
    summary = (
        table.groupby("reserve_mwh")
        .agg(
            intervals=("t", "size"),
            binding_fraction=("binding", "mean"),
            positive_dual_fraction=("positive_dual", "mean"),
            identical_fraction=("identical", "mean"),
            mean_band_distance=("band_distance", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "v26_bid_invariance_summary.csv", index=False)
    (OUT / "v26_bid_invariance.json").write_text(
        json.dumps(
            dict(
                events=list(events),
                reserves=RESERVES,
                summary=summary.to_dict("records"),
                prediction=(
                    "binding_fraction rises and identical_fraction rises with R; "
                    "mean_band_distance falls with R"
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    main()
