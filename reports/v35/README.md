# V35: Literature review — price-contingent battery shields between learning and control

**Status:** V35 review. Wide scan across top RL, control-mathematics, operations
research, and energy-market venues, mirrored against V26–V34.

**Full review:** [`reports/v35/literature_review.md`](literature_review.md)
(~16k words, ~100-paper annotated bibliography, 14-experiment reuse plan).

## The one-paragraph verdict

The qualitative claim “a state-dependent constraint can encode a policy that no
reward/value function can” is **not new**. It is established in revealed
preference on nonlinear budget sets, in Markov-reward expressivity, and in
inverse constrained RL. Our defensible novelty is narrower and stronger: an
exact minimal price-contingent battery separation (3 bands, 3 scenarios, 2
states, every cap \(c<5\)), a quantitative 166.67 AUD objective-regret bound, a
fixed-versus-adaptive representability principle, and the economic
valuation/minimal-shielding algorithm that do not yet exist.

## Five conclusions

1. **The qualitative phenomenon is owned by the literature.**
   Afriat (1967), Forges & Minelli (2009), Cherchye et al. (2014), Abel et al.
   (2021), Skalse & Abate (2023), and Ren et al. (ICML 2025) already establish
   that nonlinear constraints/state-dependent feasible regions can break
   concave/reward rationalizability. We must cite them and not claim the
   abstract phenomenon.

2. **The exact battery-specific separation is ours.**
   The three-band/three-scenario, \(c<5\) theorem, the 166.67 AUD bound, and the
   monotone-adaptive scan are a new, minimal, quantitative instance. The proof
   is a two-interval secant-slope contradiction (150 vs 250).

3. **The fixed-ladder result has a structural explanation.**
   A fixed prefix ladder \(s_k\le E-R_k\) pins post-energy to the fixed reserves
   \(R_k\), independent of \(E\). An adaptive absolute cap \(q_1+q_2\le c\) pins
   post-energy to \(E-c\), which moves with the state. That is the seed of a
   theorem: fixed ladders are absorbable; adaptive absolute caps are not.

4. **CABS is a support failure, not a tuning failure.**
   SPIBB, learning-to-defer, and conformal risk control all explain why a
   baseline option is not a guarantee: the onset regime is outside the
   calibration support. 58.8% of the 148 catalog onsets begin from a
   zero-severity trailing day. Constant protection is the support-robust
   decision.

5. **V27 “protect, don’t predict” is a robust-satisficing result.**
   It should be framed with Long, Sim & Zhou (2022), not as a new selection
   algorithm. The exact ladder is not identified; the protection level is.

## Novelty audit (compact)

| Claim | Closest prior work | Remaining novelty | Risk |
|---|---|---|---|
| State-dependent shields can beat any concave value | Forges & Minelli 2009; Cherchye et al. 2014; Abel et al. 2021 | Exact minimal battery separation; \(c<5\); 166.67 bound | Medium |
| Fixed ladders are absorbable | Translation-invariant revealed preference; no direct control theorem | Prefix-ladder theorem/conjecture; 2,877 cells; state-invariant reserve-level principle | Low–medium |
| Adaptive vs fixed | SoC-dependent bids (Chen & Tong 2022; Zheng et al. 2023) | Representability lens; computational vs representational non-convexity | Medium |
| 166.67 AUD | IO suboptimality loss (Aswani et al. 2018; Chan et al. 2023) | Exact attainment for the minimal battery LP; not revenue | Low |
| CABS | SPIBB; learning to defer; conformal risk control | Negative result + onset mechanism | Low |
| Protect, don’t predict | Robust satisficing; online algorithms with predictions | AEMO identification result | Medium |
| Minimal structural shielding | Ren et al. 2025; safe RL filters | Certificate-driven constraint addition; not yet implemented | High potential |
| 20-band DAB-Net | Differentiable market clearing; SoC-dependent bids | Gap persistence unknown | Medium |

## The six experiments that decide the paper

| ID | Experiment | Why it decides |
|---|---|---|
| E1 | 20-band adaptive gap | Does the 3-band gap survive DAB-Net’s 20-band curve? |
| E2 | Fixed prefix ladder theorem | Turns 0/2,877 into a theorem; the practical result. |
| E4 | Full LP with charging and CVaR | Does the gap survive the deployed optimization? |
| E5 | Economic valuation | Is 166.67 AUD objective regret a real revenue loss? |
| E6 | PEAR vs inverse certificate | Is the gap global, or can a local DFL method see it? |
| E7 | Minimal structural shielding | The algorithmic contribution: add only non-absorbable constraints. |

## Stop claiming

- Generic projected-error / decision-margin novelty (PEAR, ICML 2026).
- The fixed-ladder branch is closed (it is 0/2,877, not a theorem).
- 166.67 AUD is a revenue loss (it is objective regret).
- The 3-band result applies to 20-band DAB-Net without E1.
- FWER control on the reused panel.
- The scalar is a safety guarantee.

## The paper in one sentence

> A state-dependent price-contingent shield can add control capability that no
> concave continuation value can represent; the gap is exact and quantitatively
> bounded in a minimal battery model, it disappears for fixed reserve ladders
> because their binding post-energy levels are state-invariant, and its economic
> value is the next experiment.

## Files

- `reports/v35/literature_review.md` — full review, mirror tables, novelty
  audit, 14-experiment reuse plan, annotated bibliography.
- `docs/paper/related_work_v35.md` — condensed paper-ready related work.
