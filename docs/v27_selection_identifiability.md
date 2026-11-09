# V27: Why scarcity validation cannot identify the right shield

**Status:** theory note. This note proves a two-point identification lower bound
for reserve-ladder selection. It explains the V27 empirical result: two ladders
with a 288 AUD validation difference produce a 40,261 AUD January-2026
difference, and every three-event rule selects the wrong one. The bound is a
standard minimax lower bound; the project-specific content is the
**validation-consistent ladder set** and the measured instance.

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
more than \(\epsilon\) on any validation event.

## 2. Two-point lower bound

**Proposition 1 (binary choice).** Fix a test event \(j\). Suppose two
ladders \(\ell_1,\ell_2\in\mathcal L_\epsilon\) have test returns
\(T_j(\ell_1),T_j(\ell_2)\) with
\(\Delta=|T_j(\ell_1)-T_j(\ell_2)|\). Restrict the rule to choose one of
these two ladders (or assume no third candidate dominates both on event \(j\)).
Then any deterministic rule \(\hat\ell\in\{\ell_1,\ell_2\}\) has

\[
\boxed{
\max_{b\in\{1,2\}}
\left[
T_j(\ell_b)-T_j(\hat\ell)
\right]
\ge
\Delta .
}
\]

A randomized rule has expected worst-case regret at least \(\Delta/2\).

*Proof.* If the rule selects \(\ell_1\), the regret in the
\(\ell_2\)-world is \(\Delta\); if it selects \(\ell_2\), the regret in
the \(\ell_1\)-world is \(\Delta\). The validation data are consistent with
both worlds up to \(\epsilon\), so neither can be excluded. A randomized
rule mixing the two actions pays \(\Delta/2\) in each world. \(\square\)

The restriction matters: with a richer candidate set, a third ladder could
dominate both on event \(j\) and avoid the bound. In V27 the three-event rules
selected \(\ell_1\) or \(\ell_2\), not a dominating third; the identification
failure is therefore realized, not hypothetical. The lower bound is a
two-point statement, not a global minimax theorem over the full candidate set.

The bound is a standard two-point minimax argument (Savage; Le Cam). It is not
a new general theorem. Its content here is the **object**: the
validation-consistent set of price-contingent reserve ladders.

**Corollary 1 (support condition).** To identify the better of
\(\ell_1,\ell_2\) with worst-case regret at most \(\rho\), the validation block
must contain an event on which their returns differ by more than
\(\Delta-2\rho\). If no validation event exercises the state/price combination
that separates the ladders, no selection rule can certify the choice.

**Corollary 2 (more events of the same type do not help).** If all validation
events are drawn from a regime that leaves \(V(\ell_1)-V(\ell_2)\) within
\(\epsilon\), the lower bound is unchanged by adding more such events. The
missing ingredient is **support**, not sample size.

**Proposition 2 (rare-regime lower bound).** Let \(\mathcal L=\{\ell_s,\ell_r\}\).
Let \(P_0\) have no rare regime and \(P_1\) a rare regime of probability
\(p\). In the ordinary regime \(G(\ell_s)=0\), \(G(\ell_r)=c>0\); in the
rare regime \(G(\ell_s)=0\), \(G(\ell_r)=-B<0\). For any selector
\(\hat\ell\) based on \(n\) i.i.d. validation events,

\[
\boxed{
\max_{h\in\{0,1\}}
\mathbb E_{P_h}[r(\hat\ell,\omega)]
\ge
\frac{\min(B,c)}{2}\,(1-np)_+ .
}
\]

*Proof sketch.* The probability that either sample contains a rare event is at
most \(np\), so the total variation between \(P_0^n\) and \(P_1^n\) is at
most \(np\). Le Cam's two-point inequality on losses truncated at
\(\min(B,c)\) gives the bound. \(\square\)

For \(B=c=20{,}000\), \(n=3\), \(p=1/14\), the bound is **7,857 AUD**,
above the 1,432 AUD effect. This is the sharpest general statement: a rare
regime that appears in the test but not in validation makes any selector's
minimax regret large, regardless of the rule. The V26 January event has a
20,728 AUD difference between the mild ladder and the scalar, so the condition
is empirically plausible.

## 3. The V27 instance

The candidate pool contains two protective ladders:

- \(\ell_A=6/4/2/0\) (continuous): validation Feb/Apr/Oct
  \(13{,}899/38{,}018/17{,}921\); test Jan 2026 \(44{,}046\).
- \(\ell_B=6/2/2/2\) (paired-minimax pick): validation
  \(14{,}187/38{,}018/17{,}921\); test Jan 2026 \(3{,}785\).

The validation difference is \(288\) AUD on February and zero on April and
October. The January test difference is \(40{,}261\) AUD. Under the binary
choice, the deterministic lower bound is \(40{,}261\) AUD and the randomized
lower bound is \(20{,}130.5\) AUD. Even the weaker randomized bound is far
above the observed 3,986 AUD regret of the paired-minimax rule.

Every three-event rule in V27 selected \(\ell_B\) or the mild ladder, not
\(\ell_A\). The observed test regret of the paired-minimax rule is 3,986 AUD
against the oracle; the lower bound says no rule could have guaranteed better
than about 20k AUD on the January event from this validation block. The
validation block does not identify the right protective ladder.

### 3.1 The exact full-pool LP

A linear program minimizes the \(L_\infty\) reweighting from the uniform
validation mixture subject to a candidate being the argmax of the exact
mean+0.25·min score. Only two candidates are feasible: the mild 2/2/1/0
(\(t=0\)) and the near-duplicate 6/2/2/2 (\(t=0.149\), weights
0.483/0.184/0.333). All nine ladders that beat mild on the test — including the
good 6/4/2/0, 4/4/4/0 and the 15k-floor ladders — are **infeasible**: no
reweighting of the three validation events selects them. The nearest flippable
alternative loses 1,515 AUD/event. The flip 0.149 is smaller than the n=3
sampling standard error 0.272. This is a **candidate-pool geometry** failure on
top of the event-support failure. The V26 Feb+Oct LOO selected 6/4/2/0 from a
six-candidate shortlist; in the full 14-ladder pool it selects 6/2/2/2.

### 3.2 Mean+0.25·min is not coherent

For \(\rho(X)=\mathbb E X+0.25\inf X\), \(\rho(X+c)=\rho(X)+1.25c\),
not \(\rho(X)+c\), so \(\rho\) is not translation invariant. It is
superadditive: \(X=(0,10)\), \(Y=(10,0)\) give
\(\rho(X)=\rho(Y)=5\) but \(\rho(X+Y)=12.5>10\). The minimum is an order
statistic with breakdown point \(1/n\) and no asymptotic normality. The 0.25
weight is arbitrary. The V26 flip is exactly the mean term beating the weighted
minimum by 943 AUD. A coherent risk measure would use CVaR, but at \(n=3\)
\(\mathrm{CVaR}_\alpha\) equals the maximum for \(\alpha\ge2/3\), so the
CVaR rule collapses to a mean-max rule.

### 3.3 The calm-support failure

The validation block is all severe/moderate; the test panel is 43% calm. The
protective ladder's worst test regret (6,829 AUD) is in a calm event. The
density ratio at a calm event is undefined because validation has no calm
support. No importance weighting can fix a zero-support stratum. The validation
block must include calm events if the test mixture contains them.

### 3.4 Paired variance and power

The continuous-vs-scalar test difference has standard deviation 1,747 and
correlation 0.9963; the paired/unpaired variance ratio is 0.0080, a 125-fold
reduction. This is why the paired contrast is powerful, but it does not fix
bias from a missing regime. Required \(n\) for the 1,432 effect at
\(\delta=0.05\): 18/27 for \(B_d=2{,}000\) with \(K=2/24\) and 154/242 for
\(B_d=6{,}000\). A normal approximation gives \(n\approx24\); an
empirical-Bernstein calculation gives \(n\approx200\). Three events is 8-25x
short.

## 4. What fixes it

The bound shrinks only if a validation event separates the ladders:
\(\Delta_{\text{val}}(\ell_A,\ell_B)>\epsilon\). The missing regime is a long
episode with many intervals above 5,000 AUD/MWh but few above 15,000 — the
January-2026 type. A regime-diverse validation block that includes such an
event can, in principle, separate the 1500/15000 reserve choices. Whether it
does is an empirical question; V27 tests it by adding pre-cutoff long-moderate
events (Dec 2024, Mar 2025, May 2025) to validation.

## 5. Relation to the selection bound

The uniform-convergence bound in `reports/v26/v26_selection_bound.json` is an
**upper** bound on the regret of the validation winner; at \(n=3\) it is
vacuous (42,792 AUD for a 1,432 AUD effect). Proposition 1 is a **lower** bound
on what any rule can guarantee. Together they bracket the problem:

- the upper bound says the validation winner's regret is at most something
  huge;
- the lower bound says it is at least half the validation-consistent test
  separation.

The lower bound is the operative one in V27: the ladders are not separated by
the validation support, so the choice is not identified.

## 6. Limits

- The bound is for a fixed test event and a two-point alternative. It is a
  worst-case statement, not a claim about the realized V27 test panel.
- It assumes the rule sees only validation returns. A rule that uses
  pre-cutoff event features (regime matching) can shrink the effective set, but
  only if the features predict the test separation.
- It does not say the protective ladder is always better; it says the
  validation block cannot tell which protective ladder is better when their
  validation values coincide.
- The bound is classical. The contribution is the shield-specific
  validation-consistent set, the measured 288 vs 40,261 AUD instance, and the
  regime-support prescription.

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
