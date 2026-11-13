# V46: Learned SOC-release reserve control — search diagnosis, verified rule, and negative enhancements

**Status:** completed. The learned-policy failure is diagnosed and repaired: the
repaired global search recovers the hand rule \(\theta^\star=(16.0,-4.0)\)
exactly. The economic result is verified on the reused 14-event panel:
**+147.22 AUD/event, 14/14 wins (13/13 informative), +21.03 AUD/day,
cluster-robust 95% CI [12.92, 30.57] AUD/day**. Every predeclared economic
enhancement tested — price gates, reserve floors, threshold changes, and
endpoint-preserving curvature — fails out-of-sample. The report therefore
separates two claims: the **search/control design** is verified; the **economic
rule** is verified against the scalar baseline, but no *new* economic
improvement beyond the SOC-release rule is certified.

The panel is reused. The nine-event complement is out-of-sample with respect to
parameter selection only; it is not a fresh data holdout. No FWER claim is
made. December 2026 is frozen and excluded.

---

## 1. Question and prior state

The V39/V42 work established an exact normal-cone LP and a minimal-completion
certificate for the price-contingent battery shield. V45 certified the CVaR
value **382/21 = 18.1904761905 AUD** for the finite 17-candidate reduced model.
The open economic question for V46 was narrower:

> Can a learned state-feedback reserve policy be shown to improve battery
> revenue, and can the improvement survive an adversarial audit?

The candidate control family is

\[
R(E)=\operatorname{clip}\!\bigl(16+a\max(0,E-e_0),\,0,\,20\bigr),
\qquad \theta=(e_0,a),
\]

where \(E\) is state of charge in MWh and the reserve is protected at the
5,000 AUD/MWh threshold. The special member \(a=-4,\ e_0=16\) is the
**SOC-release rule**:

\[
R(E)=
\begin{cases}
16, & E\le 16,\\
16-4(E-16), & 16<E<20,\\
0, & E\ge 20.
\end{cases}
\]

It releases reserve linearly above 16 MWh and empties the reserve exactly at
full charge. The baseline is the constant scalar \(R=16\).

The policy is **learning + control**: cross-entropy policy search (CEM) is the
learning step, and the SOC-feedback reserve floor is the control step. Hand
rules are baselines, not the claimed method.

---

## 2. The narrow CEM failure

The first protocol initialized CEM at \((16.5,-3.0)\) with \(\sigma=0.75\),
population 8, elite 3, 12 iterations, and bounds
\(e_0\in[16,19]\), \(a\in[-4.5,-0.25]\). It returned

\[
\theta_{\text{narrow}}=(16.0,-3.185101),
\]

with panel-five mean gain \(+86.00\) AUD/event and complement mean
\(+151.99\) AUD/event (9/9 wins). That is about **15 AUD/event below** the hand
rule on the training panel.

**Diagnosis.** This is a local-refinement failure, not a property of the
problem. The initial sampling ellipse around slope \(-3.0\) with \(\sigma=0.75\)
had very low probability of reaching the \(-4\) region; the elite set collapsed
to slope \(-3.19\), and the \(e_0\) coordinate hit its lower bound. After the
first iterations the search effectively stopped exploring. The literature
predicts this:

- Mannor, Rubinstein & Gat (2003) use a small elite fraction
  \(\rho\in[0.01,0.03]\) and large populations; V46 used \(\rho=3/8=0.375\),
  far from the rare-event regime.
- Szita & Lörincz (2006) show that plain CE often converges to suboptimal
  policies and needs noise or a space-filling start.
- Goschin, Weinstein & Littman (2013) show that the hard top-\(\rho\) update
  optimizes a **quantile** of the noisy objective, not its mean.

The artifact `v46_learned_narrow.json` is retained only as the documented
failure case. Its training table was rebuilt from a fresh paired run; the
archived scalar column had been equal to the learned column, although the gain
column was correct. The reconstructed gains are unchanged: panel mean
\(+86.000186\), min \(+18.863408\).

A second, different failure occurred in the first global attempt: a 20-point
Sobol design happened to contain only zero-gain feasible points, so the
selection rule chose a zero-gain start. That was a **design bug**, not evidence
about the policy.

---

## 3. Repaired global protocol and exact recovery

The repaired protocol is predeclared as:

1. **Design:** a coarse \(5\times6\) factorial grid
   \(e_0\in\{16,16.5,17,18,19\}\), \(a\in\{-0.5,-1,-2,-3,-4,-4.5\}\),
   plus 16 scrambled Sobol points and 5 corners.
2. **Feasible start:** the best design point with
   \(\min_{\text{event}}\text{gain}\ge0\) and mean gain \(>1\) AUD/event.
3. **CEM:** population 8, elite 3, smoothing 0.7, 6 iterations,
   \(\sigma_{\text{init}}=0.5\), objective
   \[
   J(\theta)=\overline{\Delta}(\theta)
   -10\max\!\bigl(0,-\min_{\text{event}}\Delta(\theta)\bigr).
   \]
4. **Local refinement:** \(\pm0.25,\pm0.5\) trust-region moves around the
   incumbent.
5. **One-shot test:** evaluate the selected policy once on the nine-event
   complement.

The design immediately identified \((16.0,-4.0)\) as the best positive
feasible point. CEM stayed there, and the local refinement did not improve on
it. The final result is

\[
\boxed{\theta^\star=(16.0,-4.0)}.
\]

Training: \(+101.134842\) AUD/event, min \(+18.556257\). Complement:
\(+172.819131\) AUD/event, min \(+9.993505\), 9/9 wins. The learned policy and
the hand rule are the same controller, so the global search **validates the
search implementation** and recovers the economic rule; it does not discover a
different mechanism.

---

## 4. Audited economic result

The audit reruns both the scalar \(R=16\) and the rule on all 14 events with the
same simulator, wear cost 10 AUD/MWh, and terminal mark. Headline numbers:

| Statistic | Value |
|---|---:|
| Event mean gain | **+147.217599 AUD/event** |
| Event min / max | +9.993505 / +444.678838 |
| Event wins | **14/14** |
| Informative event mean (excl. parameter-invariant event) | +157.773299 |
| Informative event min / wins | +18.556257 / **13/13** |
| Informative complement wins | **8/8**, min +29.748327 |
| Day mean gain | **+21.031086 AUD/day** |
| Day median / min / max | 0.0 / -23.344382 / +410.578230 |
| Positive / zero / negative days | 46 / 34 / 18 |
| iid bootstrap 95% CI (20,000 draws, seed 20261111) | **[12.490006, 32.142448]** |
| Event-cluster bootstrap 95% CI (same seed) | **[12.924225, 30.567096]** |
| Day-level CVaR95 | **-11.322784 AUD/day** |
| Total gain / share of revenue | +2,061.046390 AUD / **0.237564%** |
| Median event gain as share of revenue | 0.211815% |
| Top day share of total gain | 19.921% |
| Top event share of total gain | 21.575% |

The exact one-sided sign test is \(p=2^{-14}=6.1035\times10^{-5}\) for 14/14,
and \(p=2^{-13}=1.2207\times10^{-4}\) for the 13 informative wins. The
complement 9/9 test is \(p=0.001953\). The pooled 14/14 p-value is
selection-inflated because the rule was chosen on five of the 14 events; the
cleanest confirmatory result is the complement 9/9, which remains conditional
on the family, baseline, and reused event set.

### 4.1 Terminal and horizon decomposition

The gain is **operating**, not an accounting mark:

| Component | Mean AUD/event | Total AUD (14 events) | Wins |
|---|---:|---:|---:|
| Terminal adjustment gain | **-13.258045** | -185.613 | — |
| Operating gain | **+160.475644** | +2,246.659 | 14/14 |
| Operating gain excluding the final day | **+135.445094** | +1,896.231 | 13/14 |
| Last-day operating gain | +25.030550 | +350.428 | — |

The decomposition is exact: operating excluding the final day (+1,896.231)
plus the last day (+350.428) minus the terminal adjustment (-185.613) equals
the total (+2,061.046). The terminal adjustment is negative, so the total gain
understates the operating gain. Excluding the final day preserves the result
(13/14 wins). The last day contributes +350.43 AUD, but the effect is not a
last-day artifact.

### 4.2 Parameter-invariant event

`v27_val_2025_02_short` returns exactly the same revenue for six different
slope policies; only the scalar differs. It contributes a rule-vs-scalar gain
of +9.993505 but carries no information about the slope. The report therefore
states **13/13 informative events** and **8/8 informative complement events**
alongside the 14/14 and 9/9 counts.

### 4.3 Price-bucket decomposition

Incremental hybrid revenue by price bucket, rule minus scalar:

| Price bucket (AUD/MWh) | Delta (AUD) |
|---|---:|
| below 0 | -4.8 |
| 0–85 | -111.6 |
| 85–150 | -1.8 |
| 150–350 | **+1,511.0** |
| 350–1,500 | +198.7 |
| 1,500–5,000 | **+655.1** |
| above 5,000 | **0.0** |

The gain is earned at moderate and high non-spike prices. The low-price loss is
small. The spike bucket is exactly unchanged.

The bucket deltas sum to **+2,246.659 AUD** across the 14 events, i.e. the
**operating** gain (+160.476/event), not the total. The terminal mark is
**-185.613 AUD** in total and is outside the interval-level decomposition.
Adding it recovers the headline +2,061.046 AUD.

### 4.4 SOC mechanism

The rule spends far less time just above the scalar floor and far more time
just below it:

| SOC bin (MWh) | Rule intervals | Scalar intervals |
|---|---:|---:|
| 14–16 | 9,715 | 1,997 |
| 16–16.5 | 899 | 8,647 |
| 16.5–17 | 622 | 501 |
| 17–18 | 849 | 997 |
| 18–19 | 678 | 635 |
| 19–20 | 8,442 | 8,489 |

The rule releases reserve at moderate prices and lets the LP discharge into the
14–16 MWh band. This is a reserve-release effect, not additional spike capture.

---

## 5. Spike exposure: the tail is measured, not assumed

The adversarial review's strongest objection was that spike safety was asserted
from a panel in which the dangerous state might never occur. The new audit
measures it directly:

| Metric | Value |
|---|---:|
| Events with spikes (\(\ge5000\) AUD/MWh) | 13/14 |
| Events with SOC \(>16\) MWh at a spike | **5** |
| SOC \(>16\) spike intervals, rule / scalar | **9 / 9** |
| Total spike intervals | 239 |
| Total spike discharge | 74.432 MWh |
| Events at empty during a spike | 3 |
| First-spike SOC, median / min / max | 15.876 / 10.395 / 18.946 MWh |
| Rule minus scalar first-spike SOC, mean / min | **-0.065 / -0.232 MWh** |
| Maximum spike-discharge difference | **0.0 MWh** |
| Maximum spike-revenue difference | **0.0 AUD** |

Spikes do occur while SOC is above 16 MWh. The rule still captures exactly the
same spike revenue because **the 5,000 AUD/MWh reserve threshold already frees
the reserve at spike prices**: the reserve floor is inactive when the price is
at or above 5,000. The SOC-release rule only changes behavior below 5,000. The
largest first-spike energy deficit is 0.232 MWh, and the realized spike
discharge is identical in every event.

This also explains the threshold trap in Section 6: lowering the reserve
threshold to 1,500 or 627 AUD/MWh destroys spike capture because it releases
the reserve *before* the spike.

**Do not claim "spike-safe" unconditionally.** The correct statement is:
within this 14-event panel, the rule's spike revenue is exactly unchanged, and
the 5,000 threshold is the structural reason. A spike arriving after a long
moderate-price discharge could still see lower SOC; the observed first-spike
deficit is at most 0.232 MWh, but that is an empirical bound, not a theorem.

---

## 6. Enhancement tests: every economic candidate fails

Three predeclared families were tested around the base rule. A candidate is
promoted only if it beats the base on **both** the five-event panel and the
nine-event complement with **no event-level loss**.

### 6.1 Price gates, floors, and thresholds

| Candidate | Panel mean | Panel min | Complement mean | Complement min |
|---|---:|---:|---:|---:|
| Base `R(E)=clip(16-4(E-16),0,20)` | 101.135 | +18.556 | **172.819** | +9.994 |
| Window release 85–5,000 | **103.240** | +29.081 | 170.157 | +9.994 |
| Window release 85–1,500 | 103.240 | +29.081 | 97.435 | -489.523 |
| Release only above 150 | 92.457 | +31.120 | 100.187 | -104.308 |
| Release only below 1,500 | 101.135 | +18.556 | 87.111 | -556.805 |
| Floor 2 / 4 / 8 MWh | 101.135 | +18.556 | 172.819 | +9.994 |
| Threshold 627 or 1,500, slope −4 | **1,567.859** | +84.165 | **-984.686** | **-23,079.978** |
| Threshold 627 or 1,500, slope −3.5 | 1,429.021 | +73.645 | -997.135 | -23,089.778 |

**Promoted: none.** The closest candidate is the 85–5,000 window: it improves
the panel mean by +2.1 AUD/event and the panel worst event from +18.56 to
+29.08, but it loses 2.7 AUD/event on the complement. It is a mean–tail
tradeoff, not a verified improvement.

The threshold result is the clearest negative finding. Lowering the reserve
threshold to 1,500 or 627 raises the panel mean by roughly 15×, but loses
984.69 AUD/event on the complement. On `v27_val_2024_08_highopp` alone it loses
**23,079.98 AUD net** and **30,851.4 AUD of spike revenue**, because the battery
sells reserve at 1,500–5,000 before the spike arrives. The 5,000 threshold is
not incidental; it is the spike-protection mechanism.

Floors 2, 4, and 8 are exactly identical to the base on both panels. The floor
never binds in this panel, so it adds no protection and no cost.

### 6.2 Gate-passers out-of-sample

The eight policies that passed the panel-five no-loss screen were evaluated on
the complement. All of them either lose or underperform the base:

| Policy | Complement mean | Complement min | Wins |
|---|---:|---:|---:|
| Base SOC-release | **172.819** | +9.994 | 9/9 |
| `extgate_5000_-4.0` | 114.418 | +9.994 | 9/9 |
| `extgate_5000_-3.0` | 85.173 | +9.994 | 9/9 |
| `extgate_5000_-2.0` | 40.420 | -86.077 | 8/9 |
| `extgate_1500_-4.0` | 28.020 | -555.974 | 8/9 |
| `extgate_1500_-3.0` | 5.001 | -564.115 | 8/9 |
| `extgate_1500_-2.0` | -17.559 | -572.256 | 8/9 |

The trail-gated rules that withhold release until after a spike preserve the
sign but give up most of the gain. The 1,500-gated rules have large losses.

The previously tempting `soclin_8_18` also fails out-of-sample:
panel +125.69 AUD/event, complement **-11.82 AUD/event**, 6/9 wins, min
-441.09. It was the highest in-sample mean but not the best policy.

### 6.3 Curvature: the linear shape is the panel optimum

The endpoints were held fixed (\(R=16\) at \(E\le16\), \(R=0\) at \(E=20\)) and
the shape was varied:

\[
R(E)=16\left(\frac{20-E}{4}\right)^p,\qquad
R(E)=16e^{-k(E-16)},\qquad
R(E)=16\left(1-\left(\frac{E-16}{4}\right)^2\right).
\]

Key rows:

| Shape | Panel mean | Panel min | Complement mean | Complement min |
|---|---:|---:|---:|---:|
| Power \(p=0.75\) | 82.252 | +18.693 | 141.562 | +9.994 |
| **Power \(p=1\) (base)** | **101.135** | **+18.556** | **172.819** | **+9.994** |
| Power \(p=1.25\) | 29.253 | -267.195 | 196.639 | +9.994 |
| Power \(p=1.5\) | -49.450 | -715.358 | 214.463 | +9.994 |
| Power \(p=2\) | -211.023 | -1,592.689 | 228.173 | +5.210 |
| Exponential \(k=0.35\) | -11.921 | -509.337 | 207.562 | +9.994 |
| Quadratic | -84,188.817 | -159,981.287 | -12,408.707 | -117,539.857 |

**Promoted: none.** The complement prefers more conservative curves (higher
\(p\) or smaller \(k\)), which keep more reserve and earn more in the nine-event
set, but those curves collapse on the panel. The linear rule is the unique
panel-five optimum in the power family. This is the same mean–tail tradeoff:
there is no free improvement that wins on both panels.

---

## 7. Boundary and causal selection: why slope \(-4.0\) is structural

### 7.1 Boundary table

| Slope | Panel mean | Panel min | Panel wins | Complement mean | Complement min | Pooled event mean | Pooled min | Pooled wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -3.00 | 82.161 | +18.695 | 5/5 | 141.121 | +9.994 | 120.064 | +9.994 | 14/14 |
| -3.50 | 92.235 | +19.151 | 5/5 | 160.159 | +9.994 | 135.900 | +9.994 | 14/14 |
| -3.75 | 96.690 | +18.877 | 5/5 | 166.605 | +9.994 | 141.635 | +9.994 | 14/14 |
| **-4.00** | **101.135** | +18.556 | **5/5** | **172.819** | +9.994 | **147.218** | +9.994 | **14/14** |
| -4.25 | 83.088 | +18.236 | 5/5 | 179.065 | +9.994 | 144.787 | +9.994 | 14/14 |
| -4.50 | 64.705 | **-56.144** | 4/5 | 185.239 | +9.994 | 142.191 | -56.144 | 13/14 |
| -4.75 | 46.667 | -163.252 | 4/5 | 191.185 | +9.994 | 139.572 | -163.252 | 13/14 |
| -5.00 | 28.732 | **-270.360** | 4/5 | 196.791 | +9.994 | 136.770 | -270.360 | 13/14 |

Slope \(-4.0\) is the most negative member that still empties the reserve
exactly at \(E=20\). More negative slopes saturate at zero before full charge
and create the one-event cliff on `v27_val_2025_06_long_highopp`. Slope
\(-4.25\) is still safe on this panel (all 14 wins) but has a lower pooled mean;
\(-4.5\) and below lose on the panel. The selected slope is therefore at the
**pooled optimum**, not merely at a geometric boundary.

### 7.2 Causal selection fails

A causal expanding-window selector (train on prior events only, choose the
highest mean training gain among no-loss slopes) picks:

- slope \(-5.0\) at 10 events,
- scalar at the first 3 events (no history),
- slope \(-4.0\) at 1 event.

Realized: **+81.104 AUD/event, 10/14 wins, min -270.360**. It walks into the
cliff.

Leave-one-out selection picks \(-4.0\) in 13/14 folds and \(-5.0\) in exactly
the fold that holds out the cliff event — and that is the fold where it loses
-270.360. Realized: **+116.885 AUD/event, 13/14 wins**.

The fixed rule earns **+147.218, 14/14**. Thus the hand rule is **not causally
learnable from this panel alone** without either retrospective knowledge of the
cliff or the structural constraint \(a\ge-4\). The learning claim must be
stated as: a global search over the bounded family recovers the rule, and the
structural non-saturation bound is what makes the recovery stable. The search
does not learn the cliff from history.

---

## 8. Wear cost and break-even

Both the bid and the settlement were rerun at each wear level, so the policy
adapts to the wear price.

| Wear (AUD/MWh) | Event mean gain | Event wins | Event min | Day mean | Day 95% CI |
|---:|---:|---:|---:|---:|---|
| 5 | +147.34 | 13/14 | -38.51 | +21.05 | [12.30, 32.34] |
| **10** | **+147.22** | **14/14** | **+9.99** | **+21.03** | **[12.53, 32.11]** |
| 20 | +140.69 | 14/14 | +6.88 | +20.10 | [11.69, 31.08] |
| 40 | +88.56 | 13/14 | -15.57 | +12.65 | [7.23, 19.08] |
| 80 | +8.38 | 6/14 | -81.89 | +1.20 | [-2.68, 6.10] |

The static break-even, holding the extra-throughput gap fixed at the 10
AUD/MWh value, is **135.32 AUD/MWh**:

\[
w^\star = 10 + \frac{147.217599}{1.174706} = 135.32.
\]

This is an upper bound, not the supported number. The adaptive rerun cuts
throughput at high wear. The day-level 95% lower bound crosses zero at
**69.17 AUD/MWh**; the day mean and event-total mean do not cross zero within
the tested range (the event-total mean is still +8.38 at 80 AUD/MWh). The
defensible claim is: **the gain is robust through 20 AUD/MWh, survives 40 with
13/14 wins, and is economically indistinguishable from zero at 80**.

The original 10 AUD/MWh base case is roughly 60 AUD/kWh of lifetime
throughput, which is optimistic for a real battery. The wear sensitivity is
therefore a real qualification, not a formality.

---

## 9. CVaR status and the mean–tail tradeoff

- The V45 finite-candidate certificate stands: **382/21 =
  18.1904761905 AUD** for the 17-candidate reduced model. The old 14.82 figure
  is withdrawn.
- The continuous separation problem is **still open**. The claimed fractional
  witness \(q=(0,0.57,0,0,0,5)\) at 315.09 AUD is unverified. No continuous
  certificate is claimed in V46.
- The V46 economic result is a **mean** result. The learned policy does not
  dominate the alternatives on CVaR: the complement result is a mean–tail
  tradeoff, and the curvature/gate families that improve complement mean
  usually worsen the panel or the tail.

The correct framing is a frontier, not a single dominance claim:

\[
\text{mean gain} \quad\text{vs.}\quad
\text{CVaR}_{0.95}(\text{day gain}).
\]

The base rule has day CVaR95 \(-11.32\) AUD/day on the pooled 14 events. The
alternative policies with higher complement mean (power \(p=2\), exponential
\(k=0.35\)) keep more reserve and have higher spike exposure insurance, but
they lose money on the panel. That is a legitimate risk–return tradeoff, and
it is the honest interpretation of the failed enhancement search.

---

## 10. Verdict

### What is verified

1. The narrow CEM failure is reproduced and explained: local initialization
   never sampled slope \(-4\), and the elite collapsed to \(-3.19\).
2. The repaired global protocol (factorial + Sobol + CEM + local refinement)
   recovers \(\theta^\star=(16.0,-4.0)\) exactly.
3. On the reused 14-event panel, the SOC-release rule beats the scalar \(R=16\)
   by **+147.22 AUD/event, 14/14 wins, +21.03 AUD/day**, cluster CI
   **[12.92, 30.57] AUD/day**. The gain is operating revenue, not a terminal
   mark; spike revenue is exactly unchanged.
4. The spike-exposure audit measures the tail directly: spikes occur at
   SOC \(>16\) in 5 events, but spike discharge and revenue are identical
   because the 5,000 threshold already frees the reserve at spike prices.
5. The economic enhancement search is a clean negative result: price gates,
   floors, threshold changes, gate-passers, and curvature all fail to beat the
   base rule on both panels. The threshold change is catastrophically negative
   out-of-sample.
6. The slope boundary is structural: \(-4.0\) is the last non-saturating
   member, and causal selection without that bound picks \(-5.0\) and loses
   -270.36 AUD on the cliff event.

### What is not claimed

- No fresh holdout. The complement is out-of-sample with respect to parameter
  selection only.
- No FWER correction across the exploratory sweep.
- No spike-safety theorem; the 0.232 MWh worst first-spike deficit is an
  empirical bound.
- No continuous CVaR certificate.
- No claim that the learned policy is economically better than the hand rule:
  the repaired search recovers the same rule. The learning contribution is the
  verified search protocol, not a new policy.
- No claim that 14/14 is a clean confirmatory p-value; the complement 9/9
  (p = 0.001953) is the cleaner confirmatory result.

### Minimum defensible wording

> On 14 high-price weeks (98 days) from the reused V27 validation set, a
> SOC-feedback reserve floor of 16 MWh that releases reserve linearly above
> 16 MWh improved battery revenue by **+147 AUD per event (+21 AUD/day,
> +0.24%)**, with 14/14 wins (13/13 informative) and a cluster-robust 95%
> interval of **[+12.9, +30.6] AUD/day**. The gain is earned in non-spike
> intervals: spike revenue is exactly unchanged in all 14 events. A nine-event
> complement reproduces the effect (+173/event, 9/9). The result is conditional
> on degradation cost \(\le20\) AUD/MWh (14/14); at 40 it is 13/14 and
> +12.7 AUD/day, and at 80 it is indistinguishable from zero. No fresh holdout
> and no FWER claim are made.

---

## 11. Reproduction

```bash
cd /home/anovate/Master/Fall2026/reinforcement_learning/Final_Project_Reinforcment_Learning
export PYTHONPATH=src:scripts:.

# constant/adaptive/focused/extended reserve sweeps
python scripts/v46_reserve_sweep.py --phase all --workers 8

# repaired global CEM (writes v46_learned_global.json)
python scripts/v46_learned_policy.py --protocol global

# audit: terminal/horizon, price buckets, SOC occupancy, spike exposure
python scripts/v46_audit.py

# wear sensitivity and break-even
python scripts/v46_wear.py

# enhancement, curvature, boundary, causal selection
python scripts/v46_enhancements.py
python scripts/v46_curvature.py --workers 6
python scripts/v46_boundary.py
python scripts/v46_causal_selection.py

# gate-passers out-of-sample
python scripts/v46_reserve_sweep.py --phase extended --event-set complement9 \
  --only extgate_1500_-4.0,extgate_5000_-4.0,extgate_1500_-3.0,extgate_5000_-3.0,extgate_1500_-2.0,extgate_5000_-2.0,ext_ref16_slope-3.0 \
  --workers 6 --tag gatepass_oos
```

Artifacts:

- `v46_learned_global.json` — repaired CEM result and complement test.
- `v46_learned_narrow.json` — documented narrow-CEM failure (rebuilt table).
- `v46_audit.json`, `v46_audit_events.csv`, `v46_audit_days.csv`,
  `v46_audit_buckets.csv`, `v46_audit_soc.csv`.
- `v46_wear.json`, `v46_wear_summary.csv`, `v46_wear_events.csv`.
- `v46_enhance.json`, `v46_enhance_summary.csv`.
- `v46_curvature.json`, `v46_curvature_summary.csv`.
- `v46_boundary.json`, `v46_boundary_summary.csv`.
- `v46_causal.json`, `v46_causal_expanding_feasible.csv`,
  `v46_causal_loeo_feasible.csv`.
- `v46_reserve_summary_gatepass_oos.csv`, `v46_reserve_events_gatepass_oos.csv`.

---

## 12. References

1. Mannor, S., Rubinstein, R. Y., & Gat, Y. (2003). *The Cross Entropy Method
   for Fast Policy Search.* ICML 2003, pp. 512–519.
   https://cdn.aaai.org/ICML/2003/ICML03-068.pdf
2. Szita, I., & Lörincz, A. (2006). *Learning Tetris Using the Noisy
   Cross-Entropy Method.* Neural Computation 18(12), 2936–2941.
   DOI: 10.1162/neco.2006.18.12.2936
3. Goschin, S., Weinstein, A., & Littman, M. (2013). *The Cross-Entropy
   Method Optimizes for Quantiles.* ICML 2013, PMLR 28(3):1193–1201.
   https://proceedings.mlr.press/v28/goschin13.html
4. Rubinstein, R. Y. (1997). *Optimization of computer simulation models with
   rare events.* European Journal of Operational Research 99(1), 89–112.
   DOI: 10.1016/S0377-2217(96)00385-2
5. Liu, V., Nagarajan, P., Patterson, A., & White, M. (2026). *When is Offline
   Policy Selection Sample Efficient for Reinforcement Learning?* AAMAS 2026.
   arXiv:2312.02355. https://arxiv.org/abs/2312.02355
6. Wang, V. Y., & Udell, M. (2026). *Battery Bidding under Price Uncertainty
   in Wholesale Electricity Markets.* arXiv:2606.14050.
   https://arxiv.org/abs/2606.14050
7. Pandžić, K., Bruninx, K., & Pandžić, H. (2021). *Managing Risks Faced by
   Strategic Battery Storage in Joint Energy-Reserve Markets.* IEEE
   Transactions on Power Systems 36(5), 4355–4365.
   DOI: 10.1109/TPWRS.2021.3058936
8. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional
   Value-at-Risk.* Journal of Risk 2(3), 21–42.
   DOI: 10.21314/JOR.2000.038

---

*V46 is a negative-enhancement report with a positive verification: the
search failure is fixed, the economic rule is audited, and the tempting
improvements are rejected out-of-sample. The remaining open item is the
continuous CVaR certificate, which V46 does not claim.*
