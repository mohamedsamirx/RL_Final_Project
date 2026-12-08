# V47: The reserve boundary layer — what V46 actually does

**Status:** completed. V47 verifies the central V47 scalar-reserve hypothesis,
corrects the V46 interpretation, and repositions the economic claim after a
fine-grained constant-reserve challenge.

**Efficiency correction (2026-11-16).** The first V47 draft used an
approximate efficiency of 0.95. The simulator actually uses
`eta_discharge=0.94868`, so \(\delta=0.4392067575\), not 0.4385964912. The
boundary-local equivalence and all event revenues are unchanged. The 12 cases
previously classified as outside-boundary are inside the corrected layer;
with the correction there are **zero** bid differences outside it. The
corrected thresholds are \(16.439207\) (scalar) and \(16.087841\) (V46).

**V49 follow-up.** The corrected effective-constraint theorem, the
interval-by-interval spike decomposition, and the 28-state counterfactual
advantage audit are in `reports/v49/README.md`. The key result is that the
reserve shadow price does not rank the realized long-term advantage.

The short version:

1. **V46 is a boundary-layer intervention.** The effective reserve constraint
   differs from the scalar \(R=16\) only on
   \[
   16<E<16+\delta,\qquad \delta=\frac{P_{\max}\Delta t}{\eta_d}
   =0.4392067575\text{ MWh},
   \]
   which is **2.20% of battery capacity**. A policy that equals V46 only inside
   this layer and equals \(R=16\) outside reproduces V46 **exactly** on all 14
   events (maximum revenue difference 0.0 AUD; spike difference 0.0).
2. **The \(R(20)=0\) story is algebra, not the operational mechanism.** The V46
   reserve row is already redundant at \(E=16.087841\), not at 20 MWh. The
   zero crossing at 20 is not an identifiable operational parameter.
3. **Most of the economic gain is a lower reserve level, not SOC feedback.**
   The best fine constant is \(R=15.80\), not 16. It captures **83.2%** of the
   V46 panel gain. Against this tuned constant, the rule's residual mean gain
   is **+16.98 AUD/event on the panel** and **+13.21 AUD/event on the
   complement**, with only 5/14 event wins and a day-level cluster CI that
   includes zero. The 14/14 win count against \(R=16\) is therefore not
   evidence of feedback superiority.
4. **The exact slope matters only inside the layer.** Local slope \(-5\)
   improves 11/14 events but loses **424.66 AUD** on the cliff event; local
   slope \(-10\) and a full release lose much more. Slope \(-4\) is a
   compromise, not a structural endpoint.
5. **Short-delay spike stress is safe; long-delay stress is not.** The rule
   beats the scalar in every 5 min–3 h delayed-spike case (mean +141.72, min
   +84.17). At a 24 h delay on the cliff event it loses **1,636.33 AUD** to the
   scalar. Interval decomposition shows the inserted spike itself contributes
   0; the 1,792.61 AUD spike-revenue loss appears at a later historical spike
   (t=832, 10,031 AUD/MWh). The rule still beats the tuned constant in every
   stress case (min −4.65), but there is no unconditional spike-safety claim.
6. **The baseline-anchored hybrid fails.** Every 15.80-anchored boundary
   release loses on the panel (mean −229 to −328 AUD/event) while helping the
   complement. The constant and the feedback are substitutes, not complements.

---

## 1. Geometry: the effective constraint is a 0.4392 MWh layer

The reserve row in `src/solar_bidding/scenario_lp.py` is

\[
\frac{\Delta t}{\eta_d}\sum_{b:p_{d,b}<5000}q_{d,b}
\le \max(0,E-R(E)).
\]

With \(P_{\max}=5\) MW, \(\Delta t=1/12\) h and \(\eta_d=0.95\),

\[
D_{\max}=\frac{5}{12(0.94868)}=0.4392067575\text{ MWh}.
\]

For the scalar \(R=16\), the right-hand side is \(E-16\), so the row is
redundant at \(E=16+\delta=16.439207\). For V46,

\[
E-R(E)=E-\bigl(16-4(E-16)\bigr)=5(E-16),
\]

so the row is redundant at \(E=16+\delta/5=16.087841\). The same calculation
for a general local slope \(-k\) gives \(E=16+\delta/(1+k)\):

| Policy | Reserve row redundant at |
|---|---:|
| Scalar \(R=16\) | 16.439207 |
| Local slope \(-3\) | 16.109802 |
| **V46 slope \(-4\)** | **16.087841** |
| Local slope \(-4.5\) | 16.079856 |
| Local slope \(-5\) | 16.073201 |
| Local slope \(-10\) | 16.039928 |

The effective protected-band power is

\[
P_{\text{protected}}(E)=\min\left\{5,\frac{\eta_d}{\Delta t}(E-R(E))\right\}.
\]

The maximum difference between the scalar and V46 effective allowance is
\(4\delta/5=0.350877\) MWh, and the difference is supported exactly on
\((16,16.439207)\). Outside that interval the two reserve rows are identical
in effect: both zero below 16, both redundant above 16.439207.

This is the correction to V46 §7.1: the zero crossing \(R(20)=0\) is true
algebra, but the reserve constraint has already become redundant by
16.087841. The economically relevant object is the release **immediately above
16**, not the value at 20.

---

## 2. Boundary-local equivalence

Define

\[
R_{\text{local}}(E)=
\begin{cases}
R_{\text{V46}}(E), & 16<E<16.439207,\\
16, & \text{otherwise}.
\end{cases}
\]

At full charge \(R_{\text{local}}(20)=16\) while \(R_{\text{V46}}(20)=0\), yet
both rows are redundant. The effective reserve row is identical at every
\(E\): below 16 both are zero; inside the layer both equal V46; above
16.439207 both are redundant. The other LP constraints and the objective are
unchanged, so the feasible bidding set is identical at every state.

The experiment confirms it exactly:

| Policy | Mean revenue difference vs V46 | Max abs difference | Wins / losses |
|---|---:|---:|---:|
| Scalar \(R=16\) | −147.218 | 444.679 | 0 / 14 |
| **Boundary-local slope −4** | **0.000000** | **0.000000** | 0 / 0 |
| Local slope −3 | −27.154 | 79.890 | 1 / 12 |
| Local slope −5 | −10.448 | 424.659 | 11 / 2 |
| Local slope −10 | −90.481 | 1,929.665 | 10 / 3 |
| Local full release | −82.328 | 1,878.829 | 11 / 2 |

`local_s4` reproduces V46 on every event, including the cliff, with zero
difference in revenue, spike revenue and cycles. The zero crossing at 20 MWh
is therefore not an identifiable operational parameter. The exact slope inside
the layer **does** matter: slope −5 is better on 11 events and loses 424.66 on
the cliff; slope −10 and a full release lose much more.

---

## 3. Matched-state audit: where the actions actually change

The boundary-local theorem says the feasible sets are equal outside the layer.
The matched-state audit checks the LP implementation at the same \(E\) and the
same market history.

We solved the scalar and V46 bid LPs at 19,488 matched states from the two
trajectories plus an hourly sample:

| SOC band | States | Bid differences | Max protected difference | Max total difference |
|---|---:|---:|---:|---:|
| \(E\le16\) | 16,834 | **0** | 0.000 | 0.000 |
| \(16<E<16.439207\) | 1,294 | **1,294** | **3.999 MW** | 4.6×10⁻¹⁴ |
| \(E\ge16.439207\) | 1,360 | **0** | 1.9×10⁻¹³ | 1.9×10⁻¹³ |

All 1,294 boundary states have a **positive** protected-discharge difference:
mean +1.543 MW, minimum +0.000623 MW, maximum +3.999 MW. Total discharge and
charge are identical to machine precision; the rule reallocates the same total
into protected low-price bands. The reserve shadow price is lower under the
rule (mean −43.19 AUD/MWh, minimum −272.26).

With the corrected efficiency, there are **zero** bid differences outside the
boundary. The 12 cases at \(E=16.439152\) that the first V47 audit classified as
“outside” are inside \(16.439207\); they are the expected small band split at
the edge of the layer, not solver degeneracy. This is the direct correction
requested in the V47 audit.

This is the direct evidence for the V46 mechanism: the policy is a
boundary-layer constraint relaxation, and the action difference is a
reallocation of protected-band capacity.

---

## 4. Fine constant challenge: 83.2% of the gain is the lower reserve

V46's constant sweep used reserves spaced 2 MWh apart. We ran the predeclared
fine grid 15.00–17.00 MWh on the five selection events, selected the best
constant with no panel event loss and positive mean, and evaluated it once on
the complement.

The selected constant is **\(R=15.80\)**, not 16.00.

| Policy | Panel mean | Panel min | Complement mean | Complement min |
|---|---:|---:|---:|---:|
| **V46 rule** | **+101.135** | +18.556 | **+172.819** | +9.994 |
| Constant 15.80 | +84.159 | +14.302 | +159.614 | +30.535 |
| Constant 15.90 | +55.578 | +8.658 | +69.969 | +15.267 |
| Constant 15.95 | +27.792 | +4.329 | +33.416 | +7.634 |
| Constant 16.00 | 0.000 | 0.000 | 0.000 | 0.000 |
| Constant 16.05 | −22.119 | −39.352 | −31.332 | −92.066 |
| Constant 15.75 | +7.678 | −404.135 | +206.766 | +38.168 |

The constant 15.80 captures

\[
\frac{84.159}{101.135}=0.8321
\]

of the V46 panel mean gain. The residual rule advantage is:

| Comparison | Mean | Min | Event wins |
|---|---:|---:|---:|
| Rule − constant, panel | **+16.976** | −14.302 | 2/5 |
| Rule − constant, complement | **+13.205** | −128.204 | 3/9 |
| Rule − constant, all events | +14.552 (event total) | −128.204 | 5/14 |
| Rule − constant, day mean | +2.079 | — | cluster CI [−3.296, 8.044] |

The day-level cluster interval includes zero. The rule's absolute panel tail is
better than the constant's (day CVaR95 −11.203 vs −61.178), and its complement
tail is slightly worse (−9.350 vs −9.101). The honest reading is:

> Most of the V46 gain is a lower reserve level. The residual SOC-feedback
> advantage is mean-positive on both panels but event-concentrated and not
> statistically strong; it may be a tail-shaping effect rather than a uniform
> improvement.

The V46 claim "14/14 wins" remains true against \(R=16\), but it is not
evidence that feedback beats a properly tuned constant.

---

## 5. Slope sensitivity and the cliff

The fine constant result does not mean the boundary layer is irrelevant. The
local-slope experiments show that the exact release inside the layer is an
intertemporal tradeoff:

- local slope −4 is exact V46;
- local slope −5 improves 11/14 events but loses **424.66 AUD** on
  `v27_val_2025_06_long_highopp` and 3.14 AUD on `v27_val_2025_03_cluster`;
- local full release improves 11/14 but loses **1,878.83 AUD** on the cliff.

On the cliff event:

| Policy | Revenue (AUD) | Gain vs scalar |
|---|---:|---:|
| Scalar \(R=16\) | 196,701.959 | 0 |
| V46 slope −4 | 196,856.258 | +154.299 |
| Local slope −5 | 196,431.599 | −270.360 |
| V46 slope −5 | 196,431.599 | −270.360 |

The cliff is therefore a **boundary-layer intertemporal sensitivity**, not a
consequence of the region above 20 MWh. More release helps most events but can
destroy the one event where the released energy would have been valuable
later. Slope −4 is a compromise. The full-family boundary table still shows
that −4.25 is safe on both panels and −4.5 is the first empirical loss; the
zero-crossing at 20 is not the cliff.

---

## 6. Delayed-spike stress

We inserted a spike at the first boundary divergence plus a delay, keeping the
policy causal (it never sees the inserted price before it arrives). We tested
5,000 / 10,000 / 20,000 AUD/MWh at 5 min, 15 min, 1 h and 3 h after the first
divergence.

Short delays (5 min, 15 min, 1 h, 3 h):

| Comparison | Mean | Min |
|---|---:|---:|
| Rule − scalar, total revenue | **+141.720** | **+84.165** |
| Rule − constant 15.80, total revenue | **+85.801** | −4.653 |
| Rule − scalar, spike revenue | 0.000 | 0.000 |
| Rule − constant, spike revenue | +36.264 | 0.000 |
| Rule − scalar, SOC at spike | −0.160 MWh | −0.290 MWh |
| Rule − constant, SOC at spike | −0.026 MWh | −0.090 MWh |

Long delays (6 h, 12 h, 24 h):

| Comparison | Mean | Min |
|---|---:|---:|
| Rule − scalar, total revenue | **−57.776** | **−1,636.327** |
| Rule − constant 15.80, total revenue | **+85.937** | −4.653 |
| Rule − scalar, spike revenue | −199.179 | **−1,792.614** |
| Rule − constant, spike revenue | +36.940 | 0.000 |
| Rule − scalar, SOC at spike | −0.082 MWh | −0.189 MWh |

The short-delay result is safe because the spike still arrives with 12–16 MWh
of energy. The long-delay result is not. The worst case is the cliff event with
a 24 h delay:

| Quantity | Scalar | V46 | Difference |
|---|---:|---:|---:|
| Total revenue (20,000 AUD/MWh spike) | 199,950.123 | 198,313.795 | **−1,636.327** |
| Spike revenue | 200,865.992 | 199,073.377 | −1,792.614 |
| SOC before spike | 16.000 | 15.811 | −0.189 MWh |

At 6 h and 12 h the cliff case still favors the rule (+154.27); the 24 h delay
is the first case where the released energy is missing when the spike arrives.
The rule still beats the tuned constant in this worst case by +111.96 AUD,
because the constant 15.80 is even more exposed. But the conservative scalar
is the better spike-insurance anchor.

**Interval decomposition.** The aggregate spike figure is not a direct loss at
the inserted spike. The inserted interval is at t=773; both policies discharge
5 MW there and the inserted-spike revenue difference is **0.000** at 5,000,
10,000 and 20,000 AUD/MWh. The entire −1,792.61 appears at a **later historical
spike** at t=832 (10,031 AUD/MWh), where the scalar discharges 2.147 MW and the
rule discharges 0. The inserted spike changes the subsequent trajectory and
leaves the rule empty at that later spike. The 5k/10k/20k invariance is
therefore expected: the inserted interval clears the same 5 MW at all three
prices, and the downstream trajectory is identical.

This is a more precise statement than “the inserted spike lost 1,792.61 AUD.”
The loss is a downstream trajectory effect, measured at a later scarcity
interval. See `reports/v49/v49_spike_decomposition.json`.

This is an adversarial counterexample, not fresh market data. It does not
overturn the historical spike result; it shows that the result is conditional
on spike timing, and that the rule has a real tail cost relative to the scalar.

### 6.1 Break-even tail frequency

The frontier can be stated as a break-even probability. If a delayed-spike
tail of this size occurs with probability \(p\) per event, the rule's expected
advantage over the scalar is

\[
(1-p)(+147.218) - p(1{,}636.327).
\]

The break-even is

\[
p^\star=\frac{147.218}{147.218+1{,}636.327}=0.0825.
\]

So the rule beats the conservative scalar in expectation unless a spike of this
timing occurs in more than about **8.3%** of events. Against the tuned constant
the comparison is much more robust: mean advantage 14.552, worst stress loss
4.653, break-even

\[
p^\star=\frac{14.552}{14.552+4.653}=0.758.
\]

The rule is therefore robust relative to the tuned constant, but not relative
to the conservative scalar if the delayed-spike tail is frequent. The panel
contains no event with this exact timing; the 8.3% is a sensitivity, not an
estimated frequency. The correct object is a mean-versus-spike-insurance
frontier, not a dominance claim.

---

## 7. Baseline-anchored hybrid: a negative result

Because 15.80 is the best constant, we tested whether a boundary release on
top of 15.80 is complementary:

| Policy | Panel mean vs 15.80 | Complement mean vs 15.80 | Panel min |
|---|---:|---:|---:|
| V46 rule | **+16.976** | **+13.205** | −14.302 |
| Hybrid 16, slope −3 | −229.029 | +52.822 | −1,292.424 |
| Hybrid 16, slope −4 | −317.455 | +52.237 | −1,761.944 |
| Hybrid 16, slope −5 | −324.087 | +51.991 | −1,797.216 |
| Shifted 15.80, slope −4 | −328.008 | **+88.309** | −1,785.476 |
| Step release above 16 | −317.162 | +53.024 | −1,769.533 |

Every hybrid loses on the panel, often catastrophically. The complement gains
are real but do not survive the panel. The constant and the feedback are
**substitutes**: lowering the reserve level captures most of the gain, and
adding a boundary release on top of the lower level over-releases the battery
on the panel.

No hybrid is promoted. The V46 rule remains the only policy in this family with
a positive panel mean over the tuned constant, and its residual advantage is
the +16.98/+13.21 mean tradeoff in Section 4.

---

## 8. What this changes in V46

The V46 economic result against \(R=16\) stands:

- +147.218 AUD/event, 14/14 wins (13/13 informative), +21.031 AUD/day,
  event-cluster CI [12.924, 30.567].
- The operating/terminal decomposition is unchanged.
- The historical spike-exposure audit is unchanged, but its interpretation is
  now conditional: the delayed-spike stress finds a 1,636.33 AUD loss vs scalar
  on the cliff event when the spike arrives 24 h after the boundary release.
- The continuous CVaR certificate is unchanged: 24.7065155 AUD.

But the **interpretation** changes:

1. The V46 policy is a boundary-layer intervention on
   \(16<E<16.439207\), not a global linear reserve schedule.
2. The zero crossing at 20 MWh is algebra; the reserve row is redundant by
   16.087841. The line above 16.0878 is not identified by the data.
3. The correct baseline is the tuned constant \(R=15.80\), which captures
   83.2% of the panel gain. The residual feedback advantage is +16.98 panel /
   +13.21 complement, with event-concentrated wins and a day CI that includes
   zero.
4. The exact slope \(-4\) is a compromise inside the layer; slope \(-5\) is
   better on 11/14 events but loses 424.66 AUD on the cliff.

The defensible claim is therefore:

> A 16 MWh SOC-release rule improves revenue over \(R=16\) by 0.24%, but most
> of that improvement is a lower effective reserve. After tuning the constant
> to 15.80, the residual state-feedback advantage is a modest, event-concentrated
> mean gain with a better panel tail, not a uniform dominance result. The rule
> also has a delayed-spike tail cost: in an adversarial 24 h stress it loses
> 1,636 AUD to the conservative scalar, while still beating the tuned constant.
> The honest object is a mean-versus-spike-insurance frontier, not a claim that
> the rule dominates.

This is a stronger scientific result than the original "learned policy wins"
framing because it survives the obvious baseline challenge and explains the
mechanism.

---

## 9. Decision and next stage

The v37 plan's P0 experiments are complete. The results support the
boundary-layer mechanism but weaken the feedback-dominance claim. The next
decision follows the v37 stop/go rules:

- **Fine constant challenge:** the rule survives on mean, but only 83.2% of the
  gain is feedback-independent. We do **not** claim that adaptivity is the main
  driver.
- **Localization:** passes exactly. The boundary-local policy is identical to
  V46 on all 14 events.
- **Matched state:** passes. All boundary states differ; outside differences are
  numerical degeneracy.
- **Spike stress:** short delays pass; the 24 h cliff case fails versus the
  scalar (−1,636.33 AUD). The rule still beats the tuned constant in every
  stress case. The result is a frontier, not a safety theorem.
- **Hybrid:** fails. No new policy is promoted.

The representability test (Experiment F) is the remaining theory-controller
link. Given the small residual feedback gain and the 8.3% break-even tail
frequency, it should be framed as a separate structural question, not as an
explanation of the 0.24% revenue result. It is not required for the empirical
claim in this report.

Per the v37 stop/go rule, the empirical policy search stops here. The next
empirical step should be a **pre-registered prospective evaluation**, not
another retrospective reserve sweep. The December 1–7 window remains frozen;
the course deadline (December 3) means it will be reported as pending rather
than shortened or redefined.

December 2026 remains frozen and excluded. The panel is reused; the complement
is out-of-sample with respect to parameter selection only. No FWER claim.

---

## 10. Reproduction

```bash
cd /home/anovate/Master/Fall2026/reinforcement_learning/Final_Project_Reinforcment_Learning
export PYTHONPATH=src:scripts:.

# fine constant challenge
python scripts/v47_scalar_challenge.py --workers 8
python scripts/v47_scalar_challenge.py --reuse

# boundary-local equivalence and geometry
python scripts/v47_boundary.py --workers 8

# matched-state LP audit
python scripts/v47_matched_state.py --workers 8

# delayed-spike stress (short and long delays)
python scripts/v47_spike_stress.py --workers 8
python scripts/v47_spike_stress.py --workers 8 --delays 72,144,288 --tag long

# baseline-anchored hybrid (negative result)
python scripts/v47_hybrid.py --workers 8
```

Artifacts:

- `v47_scalar_challenge.json`, `v47_scalar_panel_summary.csv`,
  `v47_scalar_complement_summary.csv`, `v47_scalar_events.csv`,
  `v47_scalar_days.csv`.
- `v47_boundary.json`, `v47_boundary_events.csv`, `v47_boundary_days.csv`.
- `v47_matched_state.json`, `v47_matched_states.csv`.
- `v47_spike_stress.json`, `v47_spike_summary.csv`,
  `v47_spike_stress_long.json`, `v47_spike_summary_long.csv`.
- `v47_hybrid.json`, `v47_hybrid_panel.csv`, `v47_hybrid_complement.csv`.

---

## 11. References

The six papers cited in the V47 literature check were verified against the published
records:

1. Yinjun-Wang, V., & Udell, M. (2026). *Battery Bidding under Price
   Uncertainty in Wholesale Electricity Markets.* arXiv:2606.14050.
2. Ren, K., Mohajerin Esfahani, P., & Georghiou, A. (2025). *Inverse
   Optimization via Learning Feasible Regions.* ICML 2025, PMLR 267:51471–51488.
3. Sharma, A., Benac, L., Parbhoo, S., & Doshi-Velez, F. (2025).
   *Decision-Point Guided Safe Policy Improvement.* AISTATS 2025,
   PMLR 258:2935–2943.
4. Prinster, D., Fannjiang, C., Park, J. W., Cho, K., Liu, A., Saria, S., &
   Stanton, S. D. (2026). *Conformal Policy Control.* ICML 2026,
   PMLR 306:99772–99824.
5. Wu, Y., Yi, M., Xu, B., & Anderson, J. (2026). *Online Energy Storage
   Arbitrage under Imperfect Predictions: A Conformal Risk-Aware Approach.*
   ACM e-Energy 2026, pp. 408–423. DOI: 10.1145/3744255.3798116.
6. Tapia, T., & Dvorkin, Y. (2026). *Reachability Guarantees for Energy
   Arbitrage.* arXiv:2601.12081.

Internal references: V46 reports the economic rule, the continuous CVaR
certificate, and the negative enhancement search; V42/V45 contain the
normal-cone and CVaR machinery.

---

*V47 is a mechanism paper and a repositioning: the boundary layer is exact and
local, the zero-crossing story is corrected, and the economic gain is mostly a
lower reserve level rather than feedback. The residual feedback advantage is
small, event-concentrated, and honestly bounded.*
