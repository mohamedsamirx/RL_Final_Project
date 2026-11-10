# Related work (V35, paper-ready)

This note is the condensed, paper-ready version of
[`reports/v35/literature_review.md`](../../reports/v35/literature_review.md).
It is organized around the four literatures that bound the contribution. The
guiding rule is that the general phenomenon must be attributed, and only the
battery-specific exact result and its consequences are claimed as new.

## 1. Revealed preference, inverse optimization, and representability

The question of whether an observed decision can be rationalized by a concave
objective is classical. Afriat (1967) shows that, for linear budget sets, a
finite data set is rationalizable by a locally non-satiated utility if and only
if it satisfies GARP, and this is equivalent to rationalizability by an
increasing, concave utility. Concavity is therefore non-testable in the linear
case. Forges and Minelli (2009) and Cherchye, Demuynck and De Rock (2014) show
that the equivalence fails for nonlinear budget sets: GARP remains necessary
and sufficient for an increasing utility, but no longer for a concave one.
Cherchye et al. give a co-convex-hull characterization that is a finite linear
system for polyhedral budgets. This is the closest theoretical ancestor of our
separation result: a state-dependent price-contingent shield is a nonlinear
budget set, and V34 is a minimal control-specific instance of the known failure
of concave rationalizability.

Inverse optimization makes the same question algorithmic. Chan, Mahmood and Zhu
(2023) survey the field; Aswani, Shen and Siddiq (2018) and Mohajerin Esfahani
et al. (2018) develop suboptimality losses for noisy data. The modern line
learns constraints as well as objectives. Ren, Mohajerin Esfahani and Georghiou
(ICML 2025) show that objective-only inverse optimization cannot capture
discontinuous input-decision behavior when the feasible region is
state-dependent, and propose learning the feasible region. Papadimitriou et al.
(2023) recover affine constraints in control tasks via KKT residuals. In
control, Zhang et al. (2024) learn MPC costs from trajectories, Cheng et al.
(2026) solve constrained inverse MPC with state and input constraints, and
Rickenbach (2025) handles constraint relaxation in inverse optimal control.
Krstic (2021) asks when CBF-QP safety filters are inverse-optimal over the
infinite horizon.

Our work differs in the object of the inverse problem. Ren et al. ask how to
*learn* a state-dependent feasible region; we ask when a state-dependent
feasible region is *representable* by a concave continuation value in the
unshielded problem, and we quantify the loss when it is not. Cheng et al. learn
a cost for a constrained MPC; we ask whether the constrained policy is optimal
for any unconstrained concave value. Krstic studies safety filters; our shield
is an economic inventory constraint. The exact \(c<5\) theorem, the 166.67 AUD
objective-regret bound, and the fixed-versus-adaptive distinction are not in
this literature.

## 2. Constraints versus rewards, shielding, and constrained MDPs

A second literature asks whether constraints can express tasks that rewards
cannot. Abel et al. (NeurIPS 2021) prove that there exist tasks — sets of
acceptable policies, partial orders over policies, and partial orders over
trajectories — that no Markov reward can capture, and give polynomial-time
algorithms to decide when a reward exists. Skalse and Abate (UAI 2023) show
that scalar Markov rewards cannot express most multi-objective, risk-sensitive,
and modal tasks. Lindner et al. (ICML 2022) and Roy et al. (ICML 2022) argue
that constrained formulations are often more robust task specifications than a
single reward. Inverse constrained RL (Malik et al. 2021; Schlaginhaufen and
Kamgarpour 2023; Yue et al. 2025) studies when constraints are identifiable and
transferable; Yue et al. show that reward correction has lower sample
complexity but can fail to guarantee safety, whereas constraints transfer
better.

Safe RL treats the shield as a safety mechanism. Alshiekh et al. (AAAI 2018)
synthesize reactive shields from temporal-logic specifications; Wabersich and
Zeilinger (Automatica 2021) use a predictive safety filter with a fallback
policy; Ames et al. (IEEE TAC 2017; ECC 2019) develop CBF-QP filters. Oh et al.
(IASEAI 2026) prove that a sufficiently permissive safety filter does not
degrade asymptotic performance: safety enforcement and performance optimization
separate. Constrained MDPs (Altman 1999; Achiam et al. 2017; Tessler et al.
2019; Xu et al. 2021; Satija et al. 2020) provide the value-function and
policy-optimization machinery.

Our shield is economic, not safety-oriented, and the question is not whether it
is permissive but whether it is *representable*. A permissive safety filter
preserves the safe policy class; an economic shield can add a policy that no
concave continuation value can reproduce. The two results are compatible, and
the distinction matters: the deployed fixed reserve ladder is likely absorbable,
while an adaptive absolute cap is not. This is a control-specific refinement of
the Abel et al. expressivity result, with a quantitative regret.

## 3. Decision-focused learning, PEAR, and differentiable optimization

Decision-focused learning trains predictors on downstream decision quality
rather than prediction accuracy. Donti, Amos and Kolter (NeurIPS 2017) introduce
task-based end-to-end learning; Elmachtoub and Grigas (2022) develop the SPO+
surrogate; Mandi et al. (2024) survey and benchmark the field. OptNet (Amos and
Kolter 2017) and cvxpylayers (Agrawal et al. 2019) make convex optimization
layers differentiable; Berthet et al. (2020) smooth discrete decisions. In power
systems, Zhang et al. (2025) give a taxonomy and benchmark for DFL, and several
2022–2026 papers apply DFL to storage arbitrage and strategic bidding.

PEAR (Lee, Jin and Lee, ICML 2026) is the closest generic method. Under local
stability and active constraints, it shows that the regret gradient is the
prediction error projected onto the tangent space of active constraints, scaled
by local curvature. This makes generic “project the prediction error onto the
decision-relevant subspace” a weak novelty claim.

Our distinction is global versus local. PEAR’s projection is local: it uses the
active constraints at the observed decision and the local curvature. The V34
gap is global: the shielded bid is optimal under the shield, but no common
concave value can make it optimal unshielded at both states. A local projected
error can vanish at each state while the inverse problem is infeasible. PEAR is
therefore a baseline for the learning step, not a substitute for the
representability certificate. Testing this distinction (E6 in the review) is a
clean differentiator.

## 4. Storage valuation, economic MPC, and price-contingent bids

Value-function-based storage valuation is mature. Manne (1960) gives the LP
formulation; de Farias and Van Roy (2003) develop approximate LP; Nascimento and
Powell (2013), Jiang and Powell (2015), and Salas and Powell (2018) develop ADP
for concave storage problems; Lai, Margot and Secomandi (2010) and Secomandi
(2015) study merchant storage; Boogert and de Jong (2008) and Jaillet, Ronn and
Tompaidis (2004) develop Monte Carlo and swing-option methods; Pereira and Pinto
(1991), Philpott et al. (2013), and Shapiro et al. (2012) develop SDDP and
risk-averse SDDP.

The standard bid-curve construction assumes concavity. Lee and Sun (2025/2026)
state it explicitly: if \(V_t(s)\) is concave and monotone non-decreasing, the
composed value \(U_t(p;s)=V_t(s+F(p))\) is concave and the bid curve
\(b(p)=-\partial U_t(p;s)\) is monotone. Their GPU DP handles non-concave
payoffs by convexifying the bid curve. Our V34 theorem shows that a
state-dependent shield can make the optimal policy not representable by any
concave \(V_t\); the concave-value bid curve is misspecified, and the
convexification is a projection whose loss is bounded below by 166.67 AUD in
the minimal example. This is the strongest applied bridge in the review.

Price-contingent and state-of-charge-dependent bids are the applied frontier.
Chen and Tong (2022) show that SoC-dependent bids create a non-convex
multi-interval dispatch; the EDCR condition convexifies it to an LP and supports
individual rationality. Zheng et al. (2023) and the multi-interval
energy-reserve co-optimization paper (2024) report 10–150% profit improvements
from SoC-dependent bids. Li, Chen and Tong (2023/2024) give a convexification
condition for regulation clearing. This literature solves a **computational**
non-convexity. Our result is a **representational** non-convexity: even if the
market clearing is an LP, the optimal bid may not be representable by a concave
continuation value. The two are distinct, and the distinction is the applied
hook.

Finally, the empirical NEM evidence is sobering. Elliot (2026) reports that
perfect-foresight dispatch captures 41–49% of energy revenue at one hour and
72–82% at eight, while six operating batteries realize 35–43%; forecast error
explains about three-quarters of the shortfall. Risk-aware reserve layers
(Imannezhad et al. 2026) improve capture from ~55% to 60–61% and reduce CVaR 5
losses by ~3% on AEMO days. These numbers contextualize our reserve results and
caution against overclaiming a large economic effect.

## 5. Positioning

The paper’s contribution is not the abstract claim that constraints can be more
expressive than values. That claim is established by Afriat (1967), Forges and
Minelli (2009), Cherchye et al. (2014), Abel et al. (2021), Skalse and Abate
(2023), and Ren et al. (2025). The contribution is the exact, minimal,
price-contingent battery separation; the quantitative 166.67 AUD objective
regret; the fixed-versus-adaptive representability principle (state-invariant
reserve levels); and, in future work, the full-LP economic valuation and the
minimal structural-shielding algorithm.

The closest algorithmic neighbors are PEAR (local DFL), Ren et al. (feasible-
region IO), Cheng et al. (constrained inverse MPC), and Lee and Sun (concave
value-function bid curves). None gives the battery-specific exact separation or
the fixed/adaptive theorem. The closest applied neighbors are Chen and Tong
(2022), Zheng et al. (2023), and Imannezhad et al. (2026); they solve the
computational and risk problems, not the representability problem.

The paper should say all of this explicitly. A reviewer who knows the
revealed-preference literature will otherwise read the result as a rediscovery.
The defense is the exact minimal certificate, the quantitative bound, the
fixed/adaptive structure, and the economic valuation — not the qualitative
phenomenon.
