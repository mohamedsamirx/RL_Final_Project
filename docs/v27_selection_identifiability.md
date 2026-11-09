# V27: Why scarcity validation cannot certify the right shield

**Status:** corrected theory note (V27.2). The earlier version contained two
invalid lower-bound claims; both are withdrawn and replaced. The corrected
content is:

1. a definition of **observational equivalence** on a validation block;
2. a correct **two-point minimax lower bound** over explicitly constructed
   worlds, with a total-variation penalty;
3. a correct **rare-regime bound**, including the sign-flip condition, and a
   demonstration that it is vacuous for the V27 payoff scale;
4. an exact **LP invariance certificate** for tightening a reserve;
5. a **behavioral-equivalence** definition that separates harmless parameter
   non-identification from economically meaningful non-identification.

The empirical V27 instance remains: two ladders with a 288 AUD validation
difference have a 40,261 AUD January-2026 difference. That is a diagnostic of
**non-certification**, not a universal regret lower bound. A rule that happens
to choose the better ladder has zero regret on that event.

## 1. Setup

Let \(\mathcal L=\{\ell_1,\dots,\ell_K\}\) be a finite set of candidate
ladders, fixed before validation. Let \(V(\ell)\in\mathbb R^n\) be the vector of
validation-event returns and \(T(\ell)\in\mathbb R^m\) the test-event returns.
A selection rule \(\hat\ell:(\mathbb R^n)^K\to\mathcal L\) sees only \(V\).

For a tolerance \(\epsilon\ge0\), define the **validation-consistent set**

\[
\mathcal L_\epsilon
=
\left\{
\ell\in\mathcal L:\
\|V(\ell)-V(\ell^\star)\|_\infty\le\epsilon
\right\},
\qquad
\ell^\star=\arg\max_{\ell}\ \mathbf 1^\top V(\ell).
\]

These are the ladders that cannot be separated from the validation winner by
more than \(\epsilon\) on any validation event. Membership in
\(\mathcal L_\epsilon\) is a statement about the data, not about regret.

## 2. What the 288/40,261 pair does and does not show

The V27 pair is:

- \(\ell_A=6/4/2/0\): validation Feb/Apr/Oct
  \(13{,}899/38{,}018/17{,}921\); test January 2026 \(44{,}046\).
- \(\ell_B=6/2/2/2\): validation \(14{,}187/38{,}018/17{,}921\); test
  January 2026 \(3{,}785\).

The validation difference is 288 AUD on February and zero on April and
October; the January test difference is 40,261 AUD. Therefore
\(\ell_A,\ell_B\in\mathcal L_{288}\): the validation block does not certify
which is better.

This is **not** a lower bound on the regret of a particular rule. If a
selector chooses \(\ell_A\), its January regret is zero. The correct statement
is:

> The validation data are consistent with both ladders. No rule that sees only
> these validation returns can certify that it has chosen the better one. A
> rule can be lucky; it cannot be certified.

The earlier claim that a deterministic rule must incur regret at least
\(\Delta=40{,}261\) (and a randomized rule at least \(\Delta/2\)) is false as
written. It assumed two worlds with opposite optimal ladders were both
consistent with the data, but did not construct them, and it applied a
worst-case-over-worlds bound to a single realized pair. The 3,986 AUD regret of
the paired-minimax rule is not bounded below by 20,130 AUD. That number is
withdrawn.

## 3. Correct two-point minimax bound

The valid lower bound is over two **constructed distributions** \(P_0,P_1\),
not over a realized pair.

**Proposition 1 (two-point bound).** Let
\(\mathcal L=\{\ell_0,\ell_1\}\). Suppose

\[
G_0(\ell_0)-G_0(\ell_1)=\Delta_0>0,
\qquad
G_1(\ell_1)-G_1(\ell_0)=\Delta_1>0,
\]

where \(G_h(\ell)=\mathbb E_{P_h}[G(\ell,\omega)]\). Let \(\hat\ell\) be any
selector based on \(n\) validation events. Then

\[
\boxed{
\max_{h\in\{0,1\}}
\mathbb E_{P_h}\!\left[r(\hat\ell,\omega)\right]
\ge
\frac{\Delta_0\Delta_1}{\Delta_0+\Delta_1}
\left(1-\mathrm{TV}(P_0^n,P_1^n)\right)
\ge
\frac{\min(\Delta_0,\Delta_1)}{2}
\left(1-\mathrm{TV}(P_0^n,P_1^n)\right),
}
\]

where \(r(\ell,\omega)=\max_{\ell'}G(\ell',\omega)-G(\ell,\omega)\).

*Proof.* Let \(q=P_0^n(\hat\ell=\ell_0)\). Under \(P_0\), the expected regret is
\(\Delta_0(1-q)\). Under \(P_1\), the expected regret is at least
\(\Delta_1 P_1^n(\hat\ell=\ell_0)\). By the definition of total variation,
\(P_1^n(\hat\ell=\ell_0)\ge q-\mathrm{TV}(P_0^n,P_1^n)\). Therefore

\[
\max_h \mathbb E_{P_h}[r]
\ge
\max\{\Delta_0(1-q),\ \Delta_1(q-\mathrm{TV})\}.
\]

Minimizing the right-hand side over \(q\) gives the first bound; the second
follows from \(\Delta_0\Delta_1/(\Delta_0+\Delta_1)\ge
\min(\Delta_0,\Delta_1)/2\). \(\square\)

This is the standard Le Cam two-point argument. It is classical; the
project-specific object is the pair of ladders and the validation design. The
bound is only as strong as the constructed worlds: if no pair of worlds has
opposite optimal actions and small total variation, the bound is weak or
vacuous.

## 4. Correct rare-regime bound

The earlier rare-regime claim used \(B=c=20{,}000\), \(n=3\), \(p=1/14\) and
reported 7,857 AUD. That claim is false because the risky ladder remains better
under the rare-regime distribution: its expected value is
\((1-p)c-pB=17{,}142.86>0\). A selector that always chooses it has zero
expected regret in both worlds. The sign of the optimal action does not flip.

The corrected construction is:

- ordinary event: \(G(\ell_s)=0\), \(G(\ell_r)=c>0\);
- rare event: \(G(\ell_s)=0\), \(G(\ell_r)=-B<0\);
- \(P_0\): ordinary always;
- \(P_1\): ordinary with probability \(1-p\), rare with probability \(p\).

Under \(P_0\), \(\ell_r\) is optimal and \(\Delta_0=c\). Under \(P_1\),

\[
G_1(\ell_r)-G_1(\ell_s)=(1-p)c-pB.
\]

The safe ladder is optimal only if

\[
\boxed{pB>(1-p)c}
\qquad\Longleftrightarrow\qquad
p>\frac{c}{c+B}.
\]

When this holds, \(\Delta_1=pB-(1-p)c\) and Proposition 1 gives

\[
\boxed{
\max_h \mathbb E_{P_h}[r(\hat\ell)]
\ge
\frac{\min(c,\Delta_1)}{2}
\left(1-\mathrm{TV}(P_0^n,P_1^n)\right),
\qquad
\mathrm{TV}(P_0^n,P_1^n)=1-(1-p)^n.
}
\]

For \(c=B=20{,}000\), \(p=1/14\), the sign-flip condition fails
(\(pB=1{,}429<13{,}571=(1-p)c\)), so the bound is **zero**. To make the bound
exceed the V27 1,432 AUD effect with \(n=3,p=1/14\), one needs
\(B\approx311{,}000\) AUD, about 15.5 times the 20,000 AUD payoff scale. At the
V27 scale the rare-regime bound is therefore vacuous. The earlier 7,857 AUD
number is withdrawn.

This is the honest conclusion: a rare test regime does not by itself create a
large minimax regret. The rare event must be large enough, relative to the
ordinary payoff, to flip the optimal action, and the sample must be small
enough that the flip is hard to detect. The V27 January-2026 event is a
realized 40,261 AUD difference, but it is not a constructed rare-regime world
with those properties.

## 5. Exact LP invariance certificate

The following result is standard optimization theory, but it is the useful
object for shield equivalence.

Let \(\mathcal F(R)\) be the feasible set of the bidding LP under reserve
configuration \(R\). Suppose \(R'\) is a **tightening**:
\(\mathcal F(R')\subseteq\mathcal F(R)\). Let \(x_R^*\) be an optimal solution
under \(R\).

**Proposition 2 (tightening certificate).** If
\(x_R^*\in\mathcal F(R')\), then \(x_R^*\) is optimal under \(R'\) and the
optimal value is unchanged:

\[
\min_{x\in\mathcal F(R')}c^\top x
=
\min_{x\in\mathcal F(R)}c^\top x
=
c^\top x_R^*.
\]

If the optimum is unique, the bid is unchanged.

*Proof.* Since \(\mathcal F(R')\subseteq\mathcal F(R)\),

\[
c^\top x_R^*
\ge
\min_{x\in\mathcal F(R')}c^\top x
\ge
\min_{x\in\mathcal F(R)}c^\top x
=
c^\top x_R^*.
\]

Both inequalities are equalities. \(\square\)

The certificate is one-sided: it certifies that **tightening** a reserve cannot
change the immediate bid when the old optimum remains feasible. It does not
certify that relaxing a reserve is harmless. For a closed-loop trajectory,
apply the certificate recursively: if at every visited state the previous
optimal action remains feasible under the tightened reserve, the trajectory and
the bid sequence are unchanged. This yields a state-by-state sufficient
condition for behavioral equivalence.

## 6. Behavioral equivalence

**Definition.** For a data set \(\mathcal D\) of events and states, write
\(\ell_i\sim_{\mathcal D}\ell_j\) if the two ladders produce identical bid
vectors at every state in \(\mathcal D\). This is stronger than equal revenue:
different bids can occasionally earn the same revenue.

If \(\ell_i\sim_{\mathcal D}\ell_j\), then on \(\mathcal D\) the selector
cannot distinguish the two ladders, but the choice between them is also
economically irrelevant. The exact reserve parameter is **not identified**;
the **equivalence class** is. This distinction matters:

- non-identification of a parameter inside an equivalence class is harmless;
- non-identification of the class itself is the economically meaningful
  failure.

The V27 grid gives direct evidence of equivalence classes. On the frozen test
panel:

| Ladder | Test mean (AUD/event) |
|---|---:|
| 4/4/4/0 | 13,194.04 |
| 4/4/2/0 | 13,194.04 |
| 4/4/0/0 | 13,194.04 |
| 6/6/0/0 | 13,207.77 |
| 6/6/2/0 | 13,207.77 |
| 6/6/4/0 | 13,207.77 |

The equalities are consistent with behavioral equivalence, but equality of
revenue is not proof; the bid vectors must be compared. The V28 experiment
does that comparison.

The top-10 grid near-tie is also concentrated in a single test event. The
6/6/6/2 and 6/6/0/0 ladders differ on **January 2026 only** (3,722.52 AUD);
on the other 13 test events they earn identical revenue. The 266 AUD/event
"anti-ranking" is therefore a one-event phenomenon, not a broad ranking
failure. This is the same January-2026 event that drives the three-event
identification failure.

## 7. The V27 instance

The candidate pool contains the two protective ladders above. Under the
validation block they are within 288 AUD; under the test panel their January
values differ by 40,261 AUD. The exact LP of §8 shows that no reweighting of
the three events makes 6/4/2/0 the winner; only the mild ladder and the
near-duplicate 6/2/2/2 are feasible. That is a **candidate-pool geometry**
failure on top of the event-support failure.

The correct summary is:

- the validation block does not certify the choice;
- the realized difference is large, but a lucky rule can avoid it;
- the event bootstrap, not the Spearman p-value, is the relevant uncertainty
  statement.

## 8. The exact full-pool LP

A linear program minimizes the \(L_\infty\) reweighting from the uniform
validation mixture subject to a candidate being the argmax of the exact
mean+0.25·min score. Only two candidates are feasible: the mild 2/2/1/0
(\(t=0\)) and the near-duplicate 6/2/2/2 (\(t=0.149\), weights
0.483/0.184/0.333). All nine ladders that beat mild on the test — including
6/4/2/0, 4/4/4/0 and the 15k-floor ladders — are **infeasible**: no
reweighting of the three validation events selects them. The nearest flippable
alternative loses 1,515 AUD/event. The flip 0.149 is smaller than the n=3
sampling standard error 0.272.

This LP is a finite-sample statement about the candidate geometry; it is not a
regret lower bound. It says which candidates the validation score can select,
not how much regret every rule must incur.

## 9. Mean+0.25·min is not coherent

For \(\rho(X)=\mathbb E X+0.25\inf X\), \(\rho(X+c)=\rho(X)+1.25c\), not
\(\rho(X)+c\), so \(\rho\) is not translation invariant. It is superadditive:
\(X=(0,10)\), \(Y=(10,0)\) give \(\rho(X)=\rho(Y)=5\) but
\(\rho(X+Y)=12.5>10\). The minimum is an order statistic with breakdown point
\(1/n\) and no asymptotic normality. The 0.25 weight is arbitrary. A coherent
risk measure would use CVaR, but at \(n=3\), \(\mathrm{CVaR}_\alpha\) equals the
maximum for \(\alpha\ge2/3\), so the CVaR rule collapses to a mean-max rule.

## 10. Calm support and the null separator

The V26 three-event block is all severe/moderate; the test panel is 43% calm.
The protective ladder's worst test regret is in a calm event. The density ratio
at a calm event is undefined because validation has no calm support. No
importance weighting can fix a zero-support stratum.

The original V27 hypothesis was that the missing event is a long episode with
many intervals above 5,000 AUD/MWh but few above 15,000 — the January-2026
type. The 2024-01-21 window is exactly that shape: 105 minutes, 12 intervals
above 5k, zero above 15k, max 9,570. **It is a null separator.** No shield,
mild 2/2/1/0, and 4/4/4/0 all earn exactly 50,980.56 AUD; the heavier
12/8/4/0 loses 104 AUD and the extreme 12/12/12/12 ladder loses 3,804 AUD.
The ladder is non-binding for the moderate reserves, so the event does not
exercise the state/price combination that separates the candidates.

This falsifies the regime-label prescription. The condition for identification
is not that the validation feature distribution matches the test; it is that
the validation events **actually exercise the return difference**. A same-label
event with the same duration, spike count and price cap can be a null
separator.

What does separate the ladders is the combination of a sustained
high-opportunity event and a calm event. On 2024-05-08 (255 minutes, 20
intervals above 15k, pre-event 24 h mean 1,810 AUD/MWh), mild earns 0.197 of
the scalar and 4/4/4/0 earns 0.362; under-protection is expensive. On the
2024-06 calm week mild earns 3.785 of the scalar and 12/8/4/0 earns 2.321;
over-protection is expensive. A block with both supports selects 4/4/4/0 on
the 14-ladder pool. The event bootstrap of the rank correlation is positive in
82.0% of resamples (median 0.398, 5th-95th -0.218 to 0.904); the point estimate
is descriptive, not a significance claim.

## 11. Rank-correlation inference

The usual Spearman p-value treats the 14 candidate ladders as independent
pairs. They are not: they share the same events, bidding model and physical
constraints, and several produce identical returns. The p-value is therefore
optimistic. The appropriate uncertainty statement is the **event bootstrap**
over validation events, which gives the distribution of the rank correlation
and the selection frequency. The V27.1 numbers are:

- independent block, normalized rank correlation: point 0.565, bootstrap
  median 0.398, 5th-95th -0.218 to 0.904, positive in 82.0% of resamples;
- selection of 4/4/4/0: 43.6% of bootstrap resamples; mild 23.1%, 12/8/4/0
  19.9%.

The correct language is “positive but not tightly identified,” not
“statistically significant ranking.”

## 12. What fixes it

The bound shrinks only if the validation support separates the ladders. Adding
events of the same regime reduces variance but does not create a difference
that the events do not contain. The practical prescription is:

1. include **calm** and **sustained high-opportunity** events, not just short
   spikes;
2. compare **bid vectors**, not only revenues, to identify behavioral
   equivalence classes;
3. use a **positive, predeclared scale** for normalization (see below);
4. report the event bootstrap, not the Spearman p-value;
5. pre-register the protocol before the prospective window.

### 12.1 Normalization safeguards

The current rule uses \(r_i(\ell)=G_i(\ell)/S_i\), where \(S_i\) is the scalar
baseline revenue. All eight independent-block baselines are positive and
nonzero, so the reported calculations are defined. But dividing by a negative
or near-zero baseline can reverse the ranking. A safer family is

\[
r_i(\ell)=\frac{G_i(\ell)-S_i}{c_i},
\qquad c_i>0,
\]

with \(c_i\) a predeclared robust scale, for example
\(c_i=\max(S_i,\underline{S})\) or the median scalar revenue across events.
The V28 experiment compares ratio, gain-with-floor, and gain-over-median
normalizations.

## 13. Limits

- The two-point bound is over constructed worlds; it does not apply to a
  realized pair. The 288/40,261 instance is a diagnostic, not a theorem.
- The rare-regime bound is vacuous at the V27 payoff scale; it becomes
  operative only with a much larger rare-event loss.
- Behavioral equivalence is data-dependent. Identical bids on the observed
  events do not prove global equivalence.
- The LP certificate is one-sided (tightening only) and state-by-state.
- The V27 test panel is reused; the December 2026 window is the only
  prospective test.

## References

1. D. Blackwell and M. A. Girshick. *Theory of Games and Statistical
   Decisions*. Wiley, 1954.
2. L. Le Cam. *Asymptotic Methods in Statistical Decision Theory*.
   Springer, 1986.
3. A. Wald. *Statistical Decision Functions*. Wiley, 1950.
4. L. J. Savage. “The theory of statistical decision.” *JASA* 46(253):55–67,
   1951.
5. D. Bertsimas and M. Sim. “The price of robustness.” *Operations Research*
   52(1):35–53, 2004.
6. A. Shapiro. “Distributionally robust stochastic programming.” *SIAM
   Journal on Optimization* 27(4):2258–2275, 2017.
7. R. T. Rockafellar and S. Uryasev. “Optimization of conditional
   value-at-risk.” *Journal of Risk* 2(3):21–41, 2000.
8. A. Ben-Tal, L. El Ghaoui and A. Nemirovski. *Robust Optimization*.
   Princeton University Press, 2009.
