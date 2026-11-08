# V22/V23 literature boundary: what is already done?

**Status:** literature comparison for the V22 price-contingent inventory shield
and the V23 counterfactual reserve study. This is a boundary note, not a claim
of novelty.

## Closest work

| Work | What it already does | Consequence for this project |
|---|---|---|
| **Yinjun-Wang & Udell (2026)**, *Battery Bidding under Price Uncertainty in Wholesale Electricity Markets*, arXiv:2606.14050 | Stepwise buy/sell bid curves under finite price scenarios; mean–CVaR objective; exact LP reformulation; withholding and layered bid structures arise endogenously from scarce inventory and uncertainty | **Layered bids and inventory withholding are not new.** A multi-threshold shield must be justified by its certified conditional floors and its interaction with learning, not by the existence of layers. |
| **Wu, Yi, Xu & Anderson (2026)**, *Online Energy Storage Arbitrage under Imperfect Predictions: A Conformal Risk-Aware Approach*, E-Energy ’26 / arXiv:2511.01032 | Conformal decision theory; dynamically adjusts conservativeness under imperfect price forecasts; bounded long-term risk and temporal-difference calibration | **Adaptive risk conservativeness is not new.** A learned reserve selector must be compared with this style of online calibration, not just an MLP. |
| **Abudurexiti (2026)**, *A Finite-Candidate Distributionally Robust Tri-Objective Newsvendor Model for Energy Storage Capacity Reservation*, arXiv:2607.05372 | Capacity reservation under non-normal uncertainty; expected profit, CVaR tail loss and maximum regret; finite-scenario convex formulation | **Risk-based reserve/capacity selection is not new.** Regret-aware reserve learning has a direct precedent; the distinctive part must be the price-contingent bid-constraint structure and the empirical attribution. |
| **Tapia & Dvorkin (2026)**, *Reachability Guarantees for Energy Arbitrage*, arXiv:2601.12081 | Chance-constrained terminal SoC band; online threshold policies; reachability probabilities and stopping times | **SOC protection and reachability guarantees have precedent.** Our guarantee is deterministic and bid-row based; it is not a chance constraint and does not establish market-level reachability. |
| **Imannezhad, Soederberg, Todorova & Wild (2026/2027)**, *Risk-aware battery arbitrage optimization using quantile-based price forecast error adjustment*, Applied Energy 427:128794 | Quantile-adjusted pre-dispatch prices; real-time dispatch layer preserving a small SOC reserve; Australian NEM, 12 representative days plus June 2025; ~55% to ~60–61% of perfect-foresight value | **Closest applied mechanism.** A real-time SOC-reserve wrapper is already evaluated on Australian data, including June 2025. PCIS must be compared with this baseline before any strong novelty claim. |

## What is not established by the literature

- A **multi-threshold, conditionally certified inventory shield embedded in the
  bid curve** with a proof for every possible clearing subset.
- The **learning-versus-protection attribution**: the learned critic's marginal
  value declines as the hard reserve increases.
- A **counterfactual reserve-opportunity study** that separates the best fixed
  reserve, the hindsight-best per-state reserve, and the causal selector.
- A **regret-calibrated, long-horizon reserve label** that avoids the one-step
  label collapse.

These are candidate contributions. They need independent evidence and a
comparison against the closest work.

## V22 comparison plan

1. **Tuned scalar reserve**: choose the best scalar R on training/validation
   periods, not on the five evaluation windows.
2. **Layered bid without inventory floors**: the Yinjun-Wang–Udell-style
   bid-curve structure, as a control for “layers alone.”
3. **PCIS ladder**: the same bid curve with certified multi-threshold floors.
4. **Quantile/real-time reserve wrapper**: an Imannezhad-style SOC-reserve
   intervention, if the data permit a faithful implementation.
5. **Evaluation**: October 2026, June 2025, calm windows, and at least one
   additional independent scarcity episode; report revenue, CVaR, worst window
   and constraint violations.

The first question is not whether PCIS beats a weak baseline. It is whether it
improves the revenue–risk frontier relative to a **tuned scalar reserve** and a
**layered bid without floors**.

## V23 comparison plan

The counterfactual study should report:

- best fixed reserve in the candidate set;
- hindsight-best reserve per state, with the same future trajectory and
  continuation policy;
- a causal selector trained on a disjoint split;
- the fraction of hindsight switching value captured by the causal selector;
- performance on high-consequence states, not only the average.

If the hindsight-best reserve barely improves on the best fixed reserve, the
adaptive-reserve problem has little value in this candidate class. If it
improves substantially but the causal selector fails, the bottleneck is
information or learning, not the action class.

## References

1. V. Yinjun-Wang and M. Udell. *Battery Bidding under Price Uncertainty in
   Wholesale Electricity Markets.* arXiv:2606.14050, 2026.
2. Y. Wu, M. Yi, B. Xu and J. Anderson. *Online Energy Storage Arbitrage under
   Imperfect Predictions: A Conformal Risk-Aware Approach.* E-Energy ’26,
   arXiv:2511.01032, 2026.
3. N. Abudurexiti. *A Finite-Candidate Distributionally Robust Tri-Objective
   Newsvendor Model for Energy Storage Capacity Reservation.* arXiv:2607.05372,
   2026.
4. T. Tapia and Y. Dvorkin. *Reachability Guarantees for Energy Arbitrage.*
   arXiv:2601.12081, 2026.
5. P. Imannezhad, M. Soederberg, N. Todorova and P. Wild. *Risk-aware battery
   arbitrage optimization using quantile-based price forecast error
   adjustment.* Applied Energy 427:128794, 2027. DOI
   10.1016/j.apenergy.2026.128794.
