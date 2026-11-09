# V27 literature review: selection-robust shield design

**Scope.** Choosing a reserve ladder from K candidates using 3 validation events, when the test
event mixture may differ. Verdict up front: **as stated the direction is incremental, and one
premise is false on the V27 data.** §5 gives the pivot.

---

## 1. Regret-based and robust selection

**Decision theory.** Manski (2004, *Econometrica* 72(4):1221–1246) introduced minimax-regret
treatment choice; Stoye (2009, *J. Econometrics* 151(1):70–81,
"Minimax regret treatment choice with finite samples") gives exact finite-sample results and the
result that matters here: with an unrestricted state space, minimax regret becomes a **no-data
rule**. Agarwal & Zhang (2022, COLT, PMLR 178:2704–2729, arXiv:2202.05436, "Minimax Regret
Optimization for Robust Machine Learning under Distribution Shift") prove DRO does *not* bound
regret uniformly and that minimax regret must be handled separately from CVaR/DRO. That is the
central citation for this framing.

**CVaR-of-regret.** Natarajan, Shi & Toh (2014, *Operations Research* 62(1):160–181,
DOI 10.1287/opre.2013.1212) minimise worst-case CVaR of regret, recovering interval-data minmax
regret as a special case. Rockafellar & Uryasev (2000, *J. Risk* 2(3):21–41); Artzner et al.
(1999, *Math. Finance* 9(3):203–228).

**DRO *selection* (closest prior art, from simulation optimisation).** Fan, Hong & Zhang (2020,
*Management Science* 66(1):190–208, DOI 10.1287/mnsc.2018.3213, arXiv:1903.05828,
"Distributionally Robust Selection of the Best") minimise worst-case probability of incorrect
selection over an ambiguity set. Gao, Xiao, Zhou & Chen (2017, *Automatica* 81:30–36); Wang & Zhou
(2025, *INFORMS J. Optimization*, DOI 10.1287/ijoo.2024.0035, arXiv:2209.11809). **A reviewer will
read "regret-robust selection" as this literature.**

**Opportunity cost = regret, in R&S.** Chick & Gans (2007, *Management Science* 53(12),
DOI 10.1287/mnsc.1070.0721, "Selecting a Selection Procedure"); Chick, Branke & Schmidt (2010,
*INFORMS J. Computing* 22(1):71–80, expected opportunity cost); Bechhofer, Santner & Goldsman
(1995, Wiley). Expected opportunity cost *is* mean regret — the Bayesian version of the V27
objective is decades old.

**Selective risk.** El-Yaniv & Wiener (2010, *JMLR* 11:1605–1641); Geifman & El-Yaniv (2017,
NeurIPS); Liang, Peng & Sun (2024, *TMLR*, arXiv:2405.05160). Vocabulary only; a ladder is a point
decision, not a per-example abstention rule.

**Covariate shift and validation design.** Shimodaira (2000, *JSPI* 90(2):227–244); Sugiyama,
Krauledat & Müller (2007, *JMLR* 8:985–1005); Ben-David et al. (2010, *Machine Learning*
79:151–175). Napoli & White (2025, *TMLR*, arXiv:2405.19461, "Clustering-Based Validation Splits
for Model Selection under Domain Shift") is the most transferable: **design splits that span
domains** rather than reweighting a small one. Den Boer & Sierag (2021, *EJOR* 290(2):671–686,
"Decision-based model selection").

**Post-selection.** Leeb & Pötscher (2005, *Econometric Theory* 21(1):21–59); Berk et al. (2013,
*Annals of Statistics* 41(2):802–837) — the max of K noisy scores is upward-biased.

---

## 2. Finite-sample bounds with dependence and shift

| Bound | Form | At n=3 (B=20k, K=24) | Comment |
|---|---|---|---|
| Hoeffding + union | `B√(log(2K/δ)/2n)` | 21,396 (2ε=42,792) | V26's number |
| Paired, bounded diff | `D√(log(2K/δ)/2n)`, D=2,000 | 2,140 (2ε=4,279) | still > 1,432 |
| Empirical Bernstein | Maurer & Pontil 2009, COLT | ≈9,600 | *V* unusable at n=3 |
| Exact sign-flip | min p = `2^{-n}` | 0.125 | **n=5 needed for p<0.05** |
| Conformal/risk control | coverage ≥ `1−1/(n+1)` | 0.75 | Angelopoulos et al. 2023, arXiv:2110.01052; Bates et al. 2021, *JACM* 68(6) |
| IPM/Wasserstein | `2·Lip(G)·W₁(P̂ₙ,P)` | O(1) | Fournier & Guillin 2015, *PTRF* 162:707–738: rate `n^{-1/d}` |

**Dependence.** Deflate by the design effect `n_eff = n/[1+(m−1)ρ]` (Kish 1965; Hayes & Bennett
1999, *IJE* 28(2):319–326). At m≈3, ρ≈0.3, `n_eff ≈ 1.9`. Tools: Künsch (1989, *Ann. Stat.*
17:1217–1241); Politis & Romano (1994, *JASA* 89:1303–1313); Field & Welsh (2007, *JRSS-B*
69(3):369–390); Cameron & Miller (2015, *JHR* 50(2):317–372); Steinwart, Hush & Scovel (2009,
*JMLR* 10); Mohri & Rostamizadeh (2010, *JMLR* 11:789–814); Barber, Candès, Ramdas & Tibshirani
(2023, *Ann. Stat.* 51(2):816–845, conformal beyond exchangeability).

**Strongest defensible statement at n=3 is not a confidence bound.** Distribution-free: 2ε=4,279
AUD; exact randomisation: p≥1/8. What *is* defensible is an **identification** statement. The type
mixture π∈Δ² has SE 0.27 (Clopper–Pearson for 1/3: [0.07, 0.81]). On the V27 pool:

- nearest reweighting of the 3 events that changes the winner: `‖Δw‖∞ = 0.21` — **under one SE**;
- it flips pool_0 (test 11,215) → pool_4 (test 9,700), a **1,515 AUD/event** loss;
- across 14 candidates, validation score vs test mean: **Spearman ρ=0.15 (p=0.62)**; validation
  mean ρ=0.02 (p=0.96); validation max-regret ρ=0.04 (p=0.88).

The block carries **no rank information** — a stronger and more publishable claim than a vacuous
Hoeffding number.

---

## 3. Energy / battery

- **Imannezhad, Söderberg, Todorova & Wild (2026/2027)**, "Risk-aware battery arbitrage optimization
  using quantile-based price forecast error adjustment", *Applied Energy* 427:128794 (working paper
  CAEEPR 2026-01). Closest prior art: reserves 5–15% of SoC for unforecast scarcity, reports
  sensitivity at 5/10/15% on **two days**, and concludes only that a "clear trade-off" exists. **It
  never selects the level.** That is a precise, citable gap.
- **Wang & Udell (2026)**, arXiv:2606.14050 — exact LP for stepwise bid curves, mean–CVaR; shows
  uncertainty *raises* sell bids when SoC is scarce.
- **Wu, Yi, Xu & Anderson (2025/26)**, arXiv:2511.01032 (ACM DOI 10.1145/3744255.3798116) —
  conformal conservativeness with bounded long-run risk; a controller, not a selector.
- **Yeh, Christianson, Wierman & Yue (2025)**, *TMLR*, arXiv:2409.20534; NeurIPS 2025 version
  arXiv:2510.08748. **Zhu, Xu, Wang, Watson, Song & Sun (2025/26)**, "Decision-Centric Uncertainty
  Sets for Storage Arbitrage", IEEE Xplore 11168944. **Yi, Alghumayjan & Xu (2025)**, *IEEE TSG*
  16(3):2574–2586, arXiv:2406.17085.
- **Scenario selection**: Dupačová, Gröwe-Kuska & Römisch (2003, *Math. Prog.* 95:493–511);
  Heitsch & Römisch (2003, *COAP* 24:187–206) — the mature version of "choose 3 representative
  events."
- **Minimax regret in power systems** is planning/UC, not reserve depth: Jiang, Wang, Zhang & Guan
  (2013, *IEEE TPS* 28(3):2271–2282); Barkom et al. (2025, TechRxiv, storage co-planning).
- **Robust/CVaR bidding**: Wu, Xu & Anderson (2025, arXiv:2501.08472); Bertsimas & Sim (2004, *OR*
  52(1):35–53); Mohajerin Esfahani & Kuhn (2018, *Math. Prog.* 171:115–166); Jiang & Powell (2015,
  *IJOC* 27(3):525–543); Secomandi (2010, *Man. Sci.* 56(3):449–467).

**No paper selects a storage reserve level with a stated selection guarantee; none uses minimax
regret or CVaR-of-regret for reserve depth.** Real applied gap, borrowed method.

---

## 4. Closest 2024–2026 work

Covered above: Wu et al., Wang & Udell, Imannezhad et al., Zhu et al., Yeh et al., Yi et al. Add
**Napoli & White (2025, TMLR)** on clustered validation splits and **Fan, Hong & Zhang (2020)** on
DRO selection. Nothing in 2024–2026 does regret-robust selection of a protection level.

---

## 5. Novelty verdict and the strongest claim

**Incremental as stated.** Four of five components are textbook. The first review sentence will be:
*"Fan–Hong–Zhang DRO selection plus a Hoeffding bound, applied to a battery."* And the data are
worse than the framing admits:

1. **All five V27 rules select the mild ladder.** `v27_selection_rules.csv`: mean+min, CVaR,
   minimax-regret, paired and regime-weighted all pick pool_0 (2/2/1/0). Only `paired_minimax`
   deviates — to pool_4, which is *worse* on test (9,700).
2. **Minimax regret is the wrong fix.** pool_0 has the *lowest* validation max-regret (1,307) of
   all 14; pool_3 (6/4/2/0) has 3,896. Minimax regret actively selects the loser.
3. **At n=3, CVaR-of-regret ≡ minimax regret** (any CVaR with α<1/3 is the maximum). The
   comparison is not identified — the two rules are the same rule.
4. **The failure is composition bias, not variance.** Paired (continuous−discrete) validation =
   +1,019 / −3,896 / −719 (mean −1,199); test = +1,890. **Wrong sign.** A linear event-weighted
   rule needs `w_Feb > 0.69` to pick protection; the block's flip radius is 0.21 against SE 0.27.

**Strongest defensible claim:**

> *Three-event shield selection is not identified. We give an exact identification radius for a
> finite candidate class — the minimum reweighting of the validation mixture that changes the
> selected ladder — and show on NEM data that it is smaller than the sampling error of the mixture.
> Hence every monotone aggregation of the same three events selects the same ladder, and it is not
> the oracle. We then compute the regret–shift frontier: the minimax-regret ladder as a function of
> ambiguity radius ρ, and the critical radius ρ\* above which protection dominates.*

Novel as a *result about the problem*: (i) the radius diagnostic; (ii) the frontier as a tractable
LP over the simplex; (iii) ρ≈0 rank correlation between 3-event validation and 14-event test as a
checkable falsification. It converts the negative result into the contribution — the only honest
move at n=3.

**Stronger pivot if a methods claim is needed:** make the **selection instance** the unit (§6) and
claim "clustered validation-split design minimises selection regret under event-mixture shift,"
with a theorem linking block coverage radius to regret and a k-center/D-optimal split algorithm
that beats random and severity-stratified splits. Method + theorem + benchmark, and it is
Napoli–White specialised to a hard physical decision with a regret guarantee.

**What a reviewer rejects as a standard bound:** Hoeffding+union (vacuous), post-hoc Wasserstein
radius, minimax regret over an unrestricted set (no-data rule), CVaR α tuned on the test panel, and
any "distribution-shift bound" with no shift model and i.i.d. events.

---

## 6. Minimal experiment set

Do **not** treat the 14 test windows as the sample. The unit is `(validation block B, disjoint test
set T)`.

1. **Event catalog**: all NEM scarcity episodes 2021–2026, clustered (contiguous ≥$5,000/MWh,
   gap-tolerant), typed by region, season, duration, max price, SoC-at-onset, forecast error.
2. **M=200 validation blocks** of size n∈{1,3,5,10}, type-stratified, each with a disjoint test set;
   two-level bootstrap (events within blocks).
3. **Selectors**: mean; mean+0.25·min; CVaR_α(regret), α∈{0.1,0.25}; minimax regret; paired
   difference with CRN (Glasserman & Yao 1992, *Man. Sci.* 38:884–908); regime-weighted; ρ-frontier;
   random; best-single-event; **hindsight oracle** (lower bound, not a competitor).
4. **Metrics**: regret vs oracle; P(select oracle); worst-case regret; "protection shortfall" when a
   mild ladder meets a top-decile scarcity event; the full regret–ρ curve.
5. **Statistics**: paired sign-flip + Wilcoxon across blocks (M=200 gives power); Friedman +
   Nemenyi/CD diagram; cluster bootstrap by episode; pre-registered primary metric and seed; Holm
   over the selector family; **TOST equivalence** — at n=3 the honest result is equivalence.
6. **Ablations**: n, K (6→48), pairing on/off, type granularity, ρ, and a shifted test mixture.
7. **Power check**: include a deliberately bad selector and confirm the design detects it.

Power arithmetic: paired t-test at Δ=1,432, σ=2,574 needs **n≈26**; at test-scale σ=5,868 (the
ladder-vs-ladder contrast) **n≈76**. Three events is 8–25× short. Only block replication has power.

---

## 7. Data and benchmarks

- **AEMO NEMWEB/MMSDM**: `DISPATCHPRICE`, `DISPATCHLOAD`, `PREDISPATCHPRICE`,
  `PREDISPATCHREGIONSUM`, `DISPATCHINTERCONNECTORRES`; use **NEMOSIS** (Gorman, Mohr & Ahn 2018,
  github.com/UNSW-CEEM/NEMOSIS) and **NEMSEER** (Prakash et al. 2023). Preserve pre-dispatch issue
  timestamps — causal information is the binding constraint.
- **Normalise for cap regime** (the NEM administered cap changed 2021–2026); never pool episodes
  across cap changes using raw AUD.
- **Reference data/code**: `github.com/prakaa/NEMStorageUnderUncertainty` (Prakash et al., *Energy
  Economics* 2025).
- **Cross-market**: CAISO OASIS 5-min RTM; ERCOT settlement (ORDC scarcity adder — a different
  mechanism, not a replication); PJM 5-min LMP.
- **Scheduling benchmark only** (no event typology): "A benchmark dataset of battery energy storage
  scheduling", Mendeley `swjfh9jbc8`, 8,640 daily instances.
- **No public benchmark exists for scarce-event selection.** Releasing the typed NEM event catalog
  is itself a contribution.

---

## Bottom line

The literature will not let V27 claim regret-based selection as new. It will let V27 claim the
identification result, because nobody has asked how much event reweighting flips a shield choice,
and nobody has shown the answer is smaller than the mixture's sampling error at n=3. Build the
paper on the identification radius and the regret–shift frontier, get power from block replication,
and present "the three-event winner loses" as a theorem-shaped diagnosis rather than an algorithm
failure.
