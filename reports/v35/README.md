# V35: Literature review — price-contingent battery shields between learning and control

> **Correction (V36–V37, 2026-11-11).** The vertex-value test is only necessary,
> not sufficient. The first exact implementation found 29/4,603 E8 failures,
> but they were **nonsmooth false positives**. The corrected occurrence-specific
> test gives **0/4,603 E8** and **0/10,622 prefix-ladder** failures. The general
> prefix theorem remains **unproven** (kink proof gap). The general-\(H\) family
> is **0/300 robust**: the three raw cases (819, 832, 1067) have Phase-I slack
> \(3\times10^{-8}\)–\(1.2\times10^{-7}\) at the HiGHS floor and do not survive
> perturbation. The V36.1 E15 30/30 count is **superseded** by the
> production-consistent **24/30** binding-cap result (**0/5** fixed ladder);
> the single15k event is the representable exception. See
> `reports/v36/README.md` and the V37 minimal certificate in
> `reports/v37/README.md`.

**Status:** V35 review. Wide scan across top RL, control-mathematics, operations
research, and energy-market venues, mirrored against V26–V34.

**Full review:** [`reports/v35/literature_review.md`](literature_review.md)
(~16k words, ~100-paper annotated bibliography, 14-experiment reuse plan).

**Experiments:** [`reports/v35/experiments.md`](experiments.md) — E1–E14, run
against a corrected finite-point rationalizability LP.

## Experiments at a glance

The inherited V32/V33 `feasible` LP was **not** a concavity test: it carried
values only at the target points and linearised the alternatives. The corrected
LP collects every target and alternative post-energy point and enforces the
supporting-hyperplane inequalities exactly. It reproduces the analytic V33
certificate: unshielded infeasible, **166.67 AUD** at each state.

| ID | Experiment | Result |
|---|---|---|
| E1 | 3–20 bands, 3–10 scenarios | Directed V33 substructure gaps **100/100 at 20 bands and 10 scenarios**; random cells gap **6–47%** after a 1e-3 AUD filter. |
| E2 | Fixed prefix ladders, linear and concave V0 | Vertex-test 0/311; exact KKT 0/311. |
| E3 | General lower-triangular fixed ladders | Vertex-test 0/588; occurrence-exact **0/588 robust**; the three raw general-\(H\) cases are solver-boundary artifacts. |
| E4 | Reduced full LP with charging | **13/37 (35%)** gaps when the target is discharge-only; a directed **charge-active** target is representable, so charging can absorb the gap. |
| E5 | Five frozen V27 events | **Units-corrected:** the old 2/4 MWh caps were non-binding; those rows were the no-reserve LP. The best binding cap (0.05 MWh) earns **80,933 AUD/event** vs 51,050 for the fixed ladder and 96,032 for the scalar. The cap is economically valuable, not dominated. |
| E6 | PEAR local projection vs global certificate | The gap-exposing cost perturbation is orthogonal to the active tangent space: projection **5.7e-14**, global regret **166.67 AUD**. |
| E7 | Minimal structural shielding | The minimal shield is the single V33 constraint \(q_1+q_2\le c\); single-band caps fail. |
| E8 | Targeted prefix-ladder search | Vertex-test 0/4,603; dedup exact 29/4,603 **false positives**; occurrence exact **0/4,603**. All-binding case proven; general prefix absorption unproven (kink proof gap). |
| E9 | Full CVaR inverse test | **0 CVaR-infeasible cells in 111**; the CVaR-optimal targets are charge-active and charging absorbs the gap. |
| E10 | Deployed DAB-Net curve | Normalized shape is **exactly constant** across SOC (max deviation 0.0); the curve does **not** contain the V33 capped-low/uncapped-high substructure. Its separate non-representability is a neural-policy artifact, not the shield gap. |
| E11 | Active-set boundary | **0 gaps in 5,420** one-binding/one-nonbinding cells; the two-state boundary case is supported, the general theorem remains open. |
| E12 | Real 20-band curve, non-binding caps | 0/8; the 2/4 MWh caps never bound (max lower-band discharge is 0.4386 MWh), so this is the no-reserve curve. |
| E15 | Real 20-band curve, binding caps | **24/30 non-representable** with production cash in target and inverse; median slack 1.38–5.00; fixed ladder **0/5**. Caps bind exactly; single15k is the representable exception. |
| E13 | December 2026 provenance | Window frozen at 2026-11-09; no data; no FWER claim; pre-registration hash recorded. |
| E14 | Post-energy monotonicity | **0 violations in 10,622 prefix-ladder cells**; general-\(H\) **0/300 robust** (3 raw solver-boundary cases). Monotonicity is **proven** via Topkis; general prefix absorption is **unproven** (kink proof gap). |
| E17 | Smooth-\(V_0\) stress test | **176 boundary cells, 0 monotonicity violations, 0 gaps** with a smooth strictly concave quadratic \(V_0\). The apparent SLSQP counterexamples were solver failures. |

**What survives.** The analytic V33 theorem, the 166.67 AUD bound, the
post-energy transformation, the Topkis monotonicity lemma, the conditional all-binding
construction (slope-monotonicity lemma open), the exact prefix-ladder scans (**0/10,622**), and the
production-consistent binding-cap exposure (**24/30** real 20-band cells,
**0/5** fixed ladder) survive. The general prefix absorption theorem remains
**unproven** (kink proof gap); the general-\(H\) family is **0/300 robust**
(three solver-boundary cases). The V37 minimal certificate gives an explicit
3-band contradiction with a 57.48 AUD margin and slack 4.87; the V33 166.67 AUD
bound remains sharper. The best binding cap (0.05 MWh) earns 80,933 AUD/event
vs 51,050 for the fixed ladder and 96,032 for the scalar: better than the fixed
ladder, still below the scalar.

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
