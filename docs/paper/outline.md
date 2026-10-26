# Paper working outline

## Material Passport

Phase: paper structure, research in progress. Working language: English.
Format: empirical methods/case-study paper, approximately 3,500–4,000 words before
references and appendices. No target venue, submission, peer review, authorship
list or publication readiness is asserted. This outline uses existing results
and the new exploratory mechanism study; it must not present the latter as a
new independent holdout. Mathematical detail is in `method_decomposition.md`.

Working title: **Separating Forecast, Constraint and Risk Effects in
Solar–Battery Model Predictive Control**.

## Proposed structure and evidence

| Section | Approx. words | Purpose and evidence |
|---|---:|---|
| Abstract | 180 | State the decision problem, matched design and bounded findings; cite exact study scope rather than a universal winner. |
| 1. Introduction | 450 | Motivate the gap between forecast scores, reserve access and closed-loop value. Give three concrete questions and avoid claiming scenario MPC or SPO+ is new. |
| 2. Related work | 400 | Position Li's bidding/solar papers, Kumar's recourse MPC, SPO+, CVaR and the recent 2026 multi-market and static-CVaR work. Distinguish what each actually models. |
| 3. System and learning methods | 650 | Define observed state, hypothetical co-location, shared connection, accepted reserve assumption, synthetic activation, learned ridge/ECC, common-plan MILP and terminal mark. Explain where learning enters without calling it direct RL. |
| 4. Decision-relevant information and interventions | 650 | Give the model-specific sufficient-statistic proposition, deterministic-CVaR alias, two-factor coefficient/envelope design and separate CVaR contrast. Describe numerical ties and the difference between feedback and within-horizon recourse. |
| 5. Experiments and results | 800 | Separate prior locked evaluation from new exploratory mechanisms; show all cells and paired ledger differences. Include the negative SPO+ result and training-only clipping diagnosis. Use source CSVs, not screenshots as evidence. |
| 6. Discussion and limitations | 500 | Explain which mechanisms were isolated, which were not, and why results do not establish actual reserve acceptance, extreme-event protection, episode-CVaR optimality or a general method ranking. |
| 7. Conclusion | 150 | One bounded empirical answer and the next independent test; no invented commercial or environmental impact. |

## Planned figures and tables

1. Exact model/information structure: first action committed, common future plan,
   realized execution and feedback; label forecast uncertainty and synthetic calls.
2. Locked December/March results, with period lengths explicit and A/B comparison.
3. V4 mechanism contrasts with all signed components and interaction.
4. Training-only reserve clipping and masked-gradient norms, with diagnostic
   sampling scope and initialization alias disclosed.

Tables: system/assumptions; full method and forecast-information matrix; complete
results by block/condition; source/verification and claim-scope map in appendix.

## Claim map

- **Forecast score and value can disagree in this experiment:** December A/D
  same-planner comparison; not a causal assertion about all forecast improvements.
- **Higher total value does not identify a reserve benefit:** matched enabled/off
  interventions; not a theorem that market access is economically harmful.
- **Common-plan zero-risk scenarios admit a moment/envelope reduction:** algebra
  plus independent solver comparisons; not a novel general stochastic-control result.
- **Mechanism contributions depend on period and objective:** use V4 contrasts,
  conditional on observed windows; no independent five-minute significance test.
- **SPO+ remains negative and clipping suppresses some gradients:** prior
  validation selection plus the new training-only probe; no causal repair claim.

## What remains before a submission-ready paper

The mechanism and matched coordinate/gradient audits are complete. Next, lock
independent regions/seasons before confirmation, compare a stronger explicit-recourse
baseline with a justified information-revelation schedule, and investigate the
declared inventory-valuation or smooth-head interventions. Assess novelty against a broader literature
set. The present work can support a clear course defense and a research draft;
it does not yet establish a publication claim or justify inventing a new algorithm.

## Training intervention evidence now available

The [completed matched intervention](../../reports/spo_intervention/README.md)
adds a tightly controlled optimization result to Section 5. Twenty-four fits share
the same forward predictor/initialization and oracle budget. The selected
physical-coordinate straight-through candidate at .001 gains AUD 37.68 (0.174%)
over init on reused validation, while physical/exact clip at .001 gains AUD 33.96.
Paired mask effects change sign across seeds; all training-scaled candidates
underperform init in this grid. These facts do not establish a substantive new
controller or independent generalization.

The paper can now explain the clipping diagnosis without equating it to a proven
failure cause. It should credit established STE/scaling ideas and identify the
coordinate intervention as output-wise Adam preconditioning. Further method work
can separate price forecasting from inventory-dependent reserve opportunity-cost
valuation, as proposed in the [new primary-source review](../research/spo_intervention_review.md).
