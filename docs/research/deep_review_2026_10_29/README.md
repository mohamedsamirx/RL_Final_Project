# From local decision loss to full-episode control

**Decision:** measure signed full-week reference-policy advantages on each learned policy's own trajectory before training another selector. This review led to a completed diagnostic, not a new algorithm: [execution and findings](../../../reports/signed_advantage/README.md).

## Scope and reading record

The review examined method, theory or evaluation sections in **20 primary full texts**: seven energy papers, seven control/policy-iteration papers and six evaluation/decision-learning papers. This includes re-reads of supplied and previously screened sources. One additional energy paper was only partially accessible and is excluded from that count. “Full text examined” means the text was available and the specified sections were read; it does not mean every appendix proof was independently checked. This is a targeted review, not a systematic or exhaustive literature search.

- [Energy review](energy.md) and [detailed access ledger](energy_sources.json).
- [Control review](control.md) and [section/hash ledger](control_sources.json).
- [Evaluation and decision-learning review](evaluation.md) and [section/hash ledger](evaluation_sources.json).
- [Consolidated 21-source index](sources.json).

Primary sources were retrieved from author, repository or publisher pages; extraction hashes are recorded where available. Full copyrighted texts remain temporary retrieval artifacts, not redistributed in this repository. Three parallel literature tracks contributed to the review; the main process completed synthesis and the numerical experiment. Neither the review nor arithmetic audit is an independent scientific replication.

## What changes our research decision

| Question | Literature connection | Consequence for this project |
|---|---|---|
| Does lower local decision loss imply better weekly operation? | [Smart Predict, then Optimize](https://optimization-online.org/wp-content/uploads/2018/12/6398.pdf) defines consequence through the specified decision problem. [Classification-based API](https://www.jmlr.org/papers/volume17/10-364/10-364.pdf) separates approximation, estimation and sampling errors. | The earlier Q24 gap is a different objective; better fitting it is insufficient evidence of weekly improvement. |
| Which states belong in a performance explanation? | [Ross and Bagnell, Lemma 4.3](https://arxiv.org/pdf/1406.5979) uses the evaluated policy's visitation in the finite-horizon performance-difference identity. | Evaluate all three learned families on their own saved trajectories; an old-FQI occupancy panel cannot explain every family. |
| What is the correct continuation? | [Rollout algorithms](https://web.mit.edu/dimitrib/www/rollout.pdf) rely on continuation under a consistent base heuristic. | Replan joint MPC to the same week end. Compare shorter prefixes to that reference. Do not call linear terminal closure exact base-policy value. |
| Should we immediately tune a terminal critic? | [Economic NMPC with RL](https://arxiv.org/pdf/1904.04152) makes stage/terminal costs central under explicit conditions. | Terminal-value learning is plausible later; first measure omitted continuation rather than assume the existing mark is sufficient. |
| Is a more complex joint controller necessarily valuable? | [Seifert et al.](https://arxiv.org/html/2406.08390) finds coordination value sensitive to market conditions and time resolution. | Strong fixed MPC and negative learning results remain scientifically meaningful. |
| Are recent headline gains directly comparable? | [Hendrickx et al.](https://arxiv.org/html/2605.23964) explicitly selects reserve commitments ex post. | Compare information timing, settlement, market model and evaluation split before revenue percentages. |
| Does another attractive July result confirm a learner? | [Adaptive holdout reuse](https://proceedings.neurips.cc/paper/5993-generalization-in-adaptive-data-analysis-and-holdout-reuse.pdf) and [RL evaluation](https://papers.nips.cc/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) distinguish selection from replication. | July stays development; all seeds and paths remain visible; no failed gate is rewritten. |

The established literature already contains cost-sensitive policy classification, rollout improvement, conservative policy iteration and decision-focused learning. Our pairwise selector and the telescope below are **not novel theoretical contributions**. A credible paper would instead need a reproducible empirical finding about the conditions under which local learning signals fail to transfer to constrained, rare-event-dominated control, demonstrated beyond this reused week.

## Executed next step

Let u_t be simulator cash minus passive-solar cash plus the fixed training mark times SOC change. For the realized market/activation path, let V^b_t(e) be the remaining-week shaped return of the fixed joint-MPC reference. On a learned policy's own visited states,

A_t = u_t + V^b_(t+1)(e_(t+1)) − V^b_t(e_t).

Because V^b_N=0, summing telescopes exactly to J_policy−J_joint from the same initial state. The reference need not be optimal. This is an accounting identity for the fixed path, not expected optimal Q and not a deployed policy with foresight. Counterfactual baseline actions use the same causal issued forecasts; their later *evaluation* sees realized paths.

The [frozen protocol](../../signed_advantage_protocol.md) covers every interval of 27 saved July trajectories, with no fitting. H=1,12,24 comparisons use prefixes of the same graph; they condition on the realized current activation, unlike earlier branch-averaged labels. Full minus truncated advantage is the continuation correction. Gross negative contributions cannot be harvested as an oracle profit: interventions alter later visitation.

## Evidence and next decision

The completed run shows that truncated signed sums can have the opposite sign from actual weekly value differences, while full-week accounting reconciles every episode. This strengthens the **objective/continuation mismatch** diagnosis. It does not isolate terminal error from every occupancy, label-noise or forecast mechanism; it does not establish a superior policy or invalidate the old gate. See the numerical report for exact seed/path aggregation and limitations.

Next: freeze and execute a multi-block **mechanistic replication** before another learner. [Confirmation design](confirmation_design.md) records what must be fixed first and why old dates cannot simply become a fresh test. August 2025 remains sealed. Customer work and course deliverables are outside this research milestone.
