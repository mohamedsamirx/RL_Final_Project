# Historical research log

> This is the original chronological project log, preserved for provenance.
> The primary project overview is the repository root `README.md`; the
> mathematical and reproducibility guides are in `docs/README.md`.

# Solar and Battery Market Bidding

Reinforcement-learning final project: learn market dynamics and evaluate constrained
solar–battery control using real Australian NEM data. This repository contains reproducible forecast/MPC and decision-focused learning studies,
a chronological seasonal benchmark, and a conditional energy-plus-R6 delivery model. It is a research simulator, not a production
bidding system or a reproduction of the supplied papers.

## Start here

- **[New: V38–V45 corrected full-model certificate, retrospective cap diagnostics, and the structural-completion direction](reports/v38/README.md)** · [V39 applied/theory](reports/v39/README.md) · [V45 CVaR/threshold audit](reports/v45/README.md)
  - **V38 correction.** The first V38 inverse inequality was reversed. The advertised zero+mid **800 AUD** and full-set **1875.91 AUD** CVaR certificates are **withdrawn**. With the correct direction, the zero+mid pair is feasible — the audit's \(V(E)=1000E\) witness makes the target beat zero and middle — and the valid result is the **mean-objective** certificate: the cap target \(q_d=(0.57,0,4.43)\), \(q_c=0\) is nonrepresentable over the 17-candidate set with slack **18.41 AUD**, including production cash, charging, and degradation; the same slack is attained by the two-candidate pair `d005c005` (top+charge) and `d050c000` (mid-only). The **CVaR case is now certified** for the same finite 17-candidate model at **382/21 = 18.190476 AUD** (V45): the corrected MILP uses one worst-scenario selector per bid, includes the mean continuation value, and fixes the big-M sign; a fixed-selection LP reproduces it to \(6.8\times10^{-14}\). The old 14.82 figure and the open status are withdrawn. The certificate is finite-candidate only; fractional band splits can violate at 315.09 AUD, so the continuous-model extension is open.
  - **V39 reinterpretation.** V39 is a **retrospective diagnostic**, not a causal controller. The representability filter is not a deployment rule: an explicit cap is itself implementable with the shield, so *not representable without a shield* is not *not deployable with a shield*. The correct causal checks are chronological expanding-window and leave-one-event-out selection; both choose the **scalar at every event**, so the cap is not selected on this panel. The retrospective largest-cap filter's +388 AUD (+0.4%) is one-event-driven, not online evidence.
  - **Single15k exception.** The one representable cap is a near-linear boundary case: exact slack 0, linear-fit max residual **7.60 AUD** vs **37.77** for the nonrepresentable 2024-05 event.
  - **New direction.** Certificate-guided **structural policy completion**: use the inverse certificate to identify the alternatives that block a desired target, then construct the smallest price-contingent constraint that excludes them while preserving the target. The corrected V40 joint check shows the original discharge cap \(C_1\) alone implements the target; the fixed-value \(C_1+C_2\) set cover is not globally minimal. V42 extends this to the 20-band E15 model with an exact normal-cone LP over the vertices of the capped polytope: under the **original cap**, 30/30 cells are capped-optimal, and 24/24 nonrepresentable cells are minimally completed. The original cap is sufficient but not minimal: the minimal cap thresholds are 333.21 AUD/MWh on most cells and 627.04 on 2024-11 long, with the immediately lower threshold failing with positive slack (1.386 AUD for May 2024, 12.795 for November 2024). V41's threshold increase is withdrawn as invalid (the `<5732.35` test was identical to `<5000`, and filtering simplex vertices is not the constrained polytope). The cap is the completion, not a reason to reject the policy. The conditional all-binding construction and the exact **0/10,622** prefix scans stand; the general prefix conjecture remains open. The December 2026 window remains frozen, with no data and no FWER claim; V38/V39/V40/V41/V42/V43/V44 are exploratory, not the prospective primary endpoint. V43 tested causal dynamic cap rules; all lost to the scalar (best 63,795 vs 96,032 AUD/event). V44 implemented a causal hourly reserve MPC with a paired LCB fallback; the conservative κ=2 rule stays exactly at the scalar, while the aggressive variants lose. V45 certifies the finite-candidate CVaR gap (382/21) and audits the 627/16 threshold ladder: +2,198 AUD/event at event level, but only +314 AUD/day with a 95% iid interval [-607, 1437] and an event-cluster interval [0, 634]; thresholds 351/627/1500 are bid-equivalent, so no economic improvement is certified. No economic improvement is demonstrated; representation is not economic improvement.
- **[New: V35 wide literature review — what is ours, what is already owned, and what to reuse](reports/v35/README.md)** · [full review](reports/v35/literature_review.md) · [paper-ready related work](docs/paper/related_work_v35.md)
  - The qualitative claim “state-dependent constraints can encode what no concave value can” is **already owned** by revealed preference on nonlinear budgets (Forges & Minelli 2009; Cherchye et al. 2014), Markov-reward expressivity (Abel et al. 2021; Skalse & Abate 2023), and feasible-region inverse optimization (Ren et al., ICML 2025). Generic projected-error learning is owned by PEAR (ICML 2026).
  - **What is ours:** the exact minimal 3-band/3-scenario price-contingent separation for every \(c<5\), the 166.67 AUD objective-regret bound, and the **fixed-versus-adaptive principle**: fixed prefix ladders pin post-energy to state-invariant reserves \(R_k\), while adaptive absolute caps pin post-energy to \(E-c\), which moves with the state.
  - **Experiments E1–E7:** [results](reports/v35/experiments.md). The inherited V32/V33 `feasible` LP was **not** a concavity test; the corrected LP reproduces the analytic V33 certificate (unshielded infeasible, 166.67 AUD) and changes the numerical scans. Directed 20-band/10-scenario gap: **100/100**. Fixed ladders: **0 genuine gaps in 311 (E2) + 588 (E3) cells**. Charging can absorb the gap (directed charge-active target is representable). The original 2/4 MWh cap test was **non-binding** (the maximum lower-band discharge is 0.4386 MWh per 5-minute interval), so those rows were the no-reserve LP. Corrected binding caps (0.05–0.30 MWh) are a real policy. The V36.1 30/30 count was target/inverse objective-inconsistent; after using production cash \(c_b=\Delta t\sum_s w_sM_{sb}(\pi_s-c_{\rm wear})\) in both target generation and the inverse test, the production-consistent result is **24/30** binding-cap cells non-representable (median slack 1.38–5.00 AUD, max 22.46), while the fixed ladder is **0/5**. The single15k event is the representable exception. The V37 minimal 3-band certificate gives an explicit analytic contradiction with a 57.48 AUD margin, Phase-I slack 4.87, and max-regret LP 4.91; the V33 166.67 AUD bound remains the larger bound. Economically, the best cap (0.05 MWh) earns **80,933 AUD/event** vs **51,050** for the fixed ladder and **96,032** for the scalar: better than the fixed ladder, still below the scalar. The corrected frontier is in `reports/v35/experiments.md`, `reports/v36/README.md`, and `reports/v37/README.md`. PEAR's local projection of the gap-exposing perturbation is **zero** (5.7e-14), while the global regret is 166.67. The minimal shield is the single row \(q_1+q_2\le c\).
  - **E8–E17:** targeted prefix-ladder search **0/4,603** vertex-test + active-set boundary **0/5,420** + smooth-\(V_0\) **0/176**; the all-binding, constant-active-set case is **conditional**: the KKT/normal-cone step is valid, the slope-monotonicity lemma is open, and 0 exact gaps are observed in the tested cells; the post-energy transformation and Topkis monotonicity are **proven**, but the general absorption theorem is **unproven** (kink proof gap). The first exact test found 29/4,603 E8 failures, but they were **nonsmooth false positives**; the occurrence-specific exact test gives **0/4,603 E8** and **0/10,622 prefix-ladder** failures. The general-\(H\) family is **0/300 robust**: the three raw cases (819, 832, 1067) have Phase-I slack \(3\times10^{-8}\)–\(1.2\times10^{-7}\) at the HiGHS floor and do not survive perturbation (`docs/v35_prefix_ladder_theorem.md`, `reports/v36/README.md`); the vertex enumeration nonnegativity bug is fixed; B=2 and smooth-\(V_0\) are sanity checks; full **CVaR inverse test 0/111** (CVaR targets charge, and charging absorbs the gap); the deployed DAB-Net normalized shape is **exactly constant across SOC**, so it is **not** the V33 capped-low/uncapped-high object.
  - **What to reuse:** robust satisficing for shield selection, SPIBB/conformal diagnostics for the CABS fallback, terminal-value \(\kappa\)/CVaR for the duration flip, and concave-value storage DP/GPU DP as the economic baselines.
  - **Next:** prove the prefix-ladder absorption theorem, run the full CVaR inverse test, and test the deployed 20-band curve for the capped-low/uncapped-high substructure.
- **[New: V34 exact shield separation, quantitative gap, and the fixed-ladder conjecture](reports/v34/README.md)** · [theory](docs/v34_shield_representability.md)
  - **Exact theorem:** for shield \(q_1+q_2\le c\), the three-band state-dependent gap holds for every real \(c<5\). Low state requires average slope \(\le150\); high state requires \(\ge250\); concavity forbids \(250\le150\). At \(c=5\) the restriction vanishes.
  - **Quantitative:** the best common concave value incurs **166.67 AUD objective regret at each state** (sum 333.33), attained by an explicit LP; this is not market revenue.
  - **Scope:** monotone adaptive protection still gaps **3,000/3,000**; fixed reserve ladders show **0 gaps in 2,877 sampled cells** (V33 2,458 + V34 419 four-band cells). The fixed-ladder result is a **conjecture**, not a theorem.
  - **Correction (V35):** the V32/V33 numerical `feasible` LP was not a concavity test; the \(c<5\) theorem and 166.67 AUD stand, but the scan counts are superseded by the corrected V35 scans: 0 genuine fixed-ladder gaps in **899 cells**, and the directed 20-band/10-scenario gap is **100/100**. See [`reports/v35/experiments.md`](reports/v35/experiments.md).
  - **Novelty:** generic projected-error learning is covered by PEAR (ICML 2026). The defensible object is the exact adaptive-vs-fixed separation, the slope-interval/Farkas certificate, and the quantitative gap.
- **[New: V33 structural representability — state-dependent shields have a gap; fixed ladders do not](reports/v33/README.md)** · [V31/V32 history](reports/v32/README.md) · [theory](docs/v30_advantage_equivalence.md)
  - The V30 reserve-dual-step proposition was invalid; V31's indexing bug was fixed. The one-sided 650 vs −20.58 pair was not jointly shield-realizable and is withdrawn.
  - **A genuine three-band gap exists for state-dependent protection.** Bands (100,300,500), scenarios (150,350,650): low state unshielded q=(5,0,0), high state q1+q2≤0 target q=(0,0,5). Both are generated by V0=0 under the shield; no common concave value reproduces both unshielded. Analytic certificate: V(6)−V(1)≤750 and V(15)−V(10)≥1750 contradict concavity; the gap holds for every cap c<5.
  - **Quantitative:** the best common concave value incurs **166.67 AUD objective regret at each state** (sum 333.33); this is not yet a market-revenue bound.
  - **Scope:** the gap survives monotone adaptive protection (3,000/3,000), but **fixed reserve ladders have 0 gaps in 2,458 scanned cells** (not a theorem). The structural issue applies to absolute state-dependent caps, not DAB-Net's fixed ladder.
  - Next: prove or refute fixed-ladder absorbability, characterize the state-dependent gap via M/H, and stop claiming generic projected-error learning as novel (PEAR, ICML 2026).
- **[New: V30 advantage-scored bid shielding — a negative result and its mechanism](reports/v30/README.md)** · [theory](docs/v30_advantage_equivalence.md)
  - **CABS** learns a baseline-relative, contamination-weighted advantage score and abstains from protection when the estimated advantage is not positive. It is a negative result: over 41 NSW1/SA1 events, CABS averages **24,597 AUD/event vs 57,106 for the scalar** and wins only **23/41**; the economic mixture adds +2,758 vs the mean ablation, but the losses concentrate at onsets (SA1 2026-01-26: −270,123; NSW1 2024-05: −156,383).
  - **Why:** onsets are not visible in trailing history. 58.8% of the 148 distinct catalog onsets begin from a zero-severity trailing day (61.4% of calm warning observations), where the hazard is 0.44% vs 8.28% in the most severe bin. A causal abstention rule can cover at most the 41.2% of onsets with recent severity. The scalar is insurance against the rest.
  - **Representation theory (corrected):** the V30 reserve-dual-step condition was invalid, because the continuation term is weighted by each band's clearing mask. The corrected two-sided inverse-optimization test in V32 finds **no genuine shield gap** in 22,734 shield-realizable pairs, including bounded marginal-value classes. The earlier one-sided 650 vs −20.58 pair was not jointly shield-realizable; it is withdrawn as a structural-gap certificate.
  - **Corrections:** V29's “0.500 sign-consistency cap” was a tie-counting artifact; corrected values are 0.667 (size 6) and 0.500 (size 8). A scalar option is not a safety guarantee: CABS had the baseline available and still lost 32,509 AUD/event on average.
- **[New: V29 decision-identifiable shielding at scale — equivalence, duration, region](reports/v29/README.md)**
  - **Full 210-ladder equivalence:** 2024-05 separates all **210** ladders into 210 bid-vector classes; January 2026 collapses them into **155** classes, with a largest class of **10** high-protection ladders (`12/12/*/*`). The event determines which reserve thresholds are decision-relevant.
  - **Duration flips the answer:** at 10 MWh the rule selects mild but loses **3,489 AUD/event** vs scalar (best 12/8/4/0, +367); at 20 MWh it selects 6/6/6/2 (+1,269; best 4/4/4/0, +1,522); at 40 MWh it selects 12/8/4/0 (+1,490; best mild, +2,883). The 4-hour result is local.
  - **SA1 does not transfer:** with scalar in the candidate set the rule selects scalar (59,352 AUD/event); ladder-only it selects 4/4/4/0 and loses **29,014** vs scalar, with rank rho ≈ 0. The best NSW1 ladder still loses **10,590**. The scalar fallback is essential.
  - **Event selection cannot repair the target:** after correcting a tie-counting error, pairwise sign consistency among informative events reaches **0.667** (size 6) and **0.500** (size 8), and rank stability is **negative** (−0.387, −0.646), and DASS/coverage heuristics do not beat random/chronological designs. The events disagree, not just sparse.
  - CI now runs the data-free artifact tests and verifies the provenance manifest. The correct object is a **context-conditioned policy class plus a scalar fallback**, not a unique ladder.
- **[New: V28 decision-identifiable shielding — corrected bounds and the limits of event selection](reports/v28/README.md)** · [corrected theory](docs/v27_selection_identifiability.md)
  - **Corrects two invalid V27 lower bounds.** The realized 288/40,261 AUD pair is an observational-equivalence diagnostic, not a universal regret bound; the 20,130 AUD claim is withdrawn. The rare-regime bound requires **pB > (1-p)c**; at B=c=20,000, p=1/14 it is zero, and a bound above 1,432 AUD needs B≈311,000. The valid statement is a two-point minimax bound over constructed worlds, plus an exact LP tightening certificate.
  - **Ten-event independent block** (adds 2024-02 and 2024-08): rank rho=0.824 (naive p=0.00029; event-bootstrap median 0.670, 5th-95th 0.090-0.916, positive in 97.3%); normalized mean+min selects **4/4/4/0**, test 13,194 (**+1,522**), selected in 53.7% of bootstraps, 8/10 leave-one-out. The eight-event version remains the frozen primary; the ten-event version is a stronger secondary.
  - **Normalization is target weighting:** G/S and (G-S)/max(S,1000) select 4/4/4/0; (G-S)/median(S) and log-ratio select 12/8/4/0 (+996). Both are protective; the exact ladder is not identified.
  - **Behavioral equivalence is partial:** on Jan 2026, 2024-05 and 2024-11 all top-10 ladders produce distinct bids; on the calm week and 2025-03 they collapse into four classes. Revenue equality is not equivalence; 4/4/4/0 and 4/4/0/0 have equal test revenue but different bids.
  - **DASS negative result:** max-min pairwise-separation event selection does not beat random or chronological coverage designs (12,694 vs 12,619 at size 6; 13,155 vs 13,153 at size 8). The missing January-2026 event cannot be manufactured by reweighting the catalog. Protection is identified; the exact ladder is not.
- **[New: V27 shield selection is an identification problem — and a calm-supported fix](reports/v27/README.md)** · [identifiability bound](docs/v27_selection_identifiability.md) · [pre-registration](reports/v27/preregistration.md)
  - Builds a 148-episode NSW1 scarcity catalog (2021-2025) and tests whether any selection rule can identify the shield that generalizes. On the three V26 events the validation score has **no rank information** (Spearman rho = 0.147), all predeclared rules select the mild 2/2/1/0, and the good 6/4/2/0 is **infeasible under any reweighting**; the nearest flippable alternative loses 1,515 AUD/event. A six-event 2025 block selects 6/4/2/0 (+1,432), but four of its six events overlap V26 validation. An **independent 2024 block plus March/May 2025 and a 2024 calm week** — none used in V26 tuning or shield selection — ranks the 14 ladders at rho = 0.565 (naive p = 0.035; bootstrap positive in 82%); normalized mean+min selects **4/4/4/0**, the best fixed ladder in the 14-ladder pool, earning **+1,522 AUD/event** on the frozen test. Calm support is the stabilizer: without it the same rule over-protects to 12/8/4/0 (+996); the bootstrap selects 4/4/4/0 in 43.6% of resamples and mild in 23.1%. A predeclared **210-ladder grid** independently selects a different near-tie, **6/6/6/2** (+1,269), 0.010 above 4/4/4/0 on validation but 252 AUD below it on the test, so the **exact ladder is not identified**; the protection level is. A same-label 2024-01 long-moderate event is a **null separator**: no shield, mild, and 4/4/4/0 all earn exactly 50,981 AUD, so the January-2026 separation is not a generic regime effect. The first full week of December 2026 is pre-registered; the protocols disagree, so that window can discriminate among them.
- **[New: V26 protection caps the value of learning](reports/v26/README.md)** · [theory](docs/v26_protection_substitution.md) · [paper draft](docs/paper/v26_draft.md)
  - Strict pre-February critic training on **44,064 intervals, 13 severe episodes** (Sep 2024-Jan 2025), three-event shield validation (Feb 1-9, Apr 5-12, Oct 5-12), and a re-cut test panel with **Nov 20-27** stress. The value-model spread collapses from **13,926 AUD per event at R=0 to 189 AUD at R=20** (slope -652 AUD/MWh, 95% CI [-1,250, -272], R² = 0.85). The hand 6/4/2/0 shield earns **+1,432 AUD per event** over the tuned scalar (exact p = 0.008; event CI [559, 2,337]; Holm 0.156), while the three-event validation winner (2/2/1/0) **loses 457 AUD**; the protective Feb+Oct leave-one-out ladder wins. All learned critics still choose mild and lose about 2,000 AUD to the hand shield; a causal full-LP DC-PCIS is statistically indistinguishable from static (+66 AUD, p = 0.95). The dual audit covers 767 perturbations, 448 identified, mean relative error 4.6e-13. The three-event selection bound is vacuous (42,792 AUD for a 1,567 AUD effect), so the validation rule, not the shield, is the binding statistical problem.
- **[New: V25.3 severe-validation shield, multi-seed critics and DC-PCIS](reports/v25_3/README.md)** · [DC-PCIS derivation](docs/v25_3_dc_pcis.md)
  - Moves February 2025 — two intervals above 15,000 AUD/MWh, maximum 17,500 — into shield validation, excludes it from critic training and baseline tuning, and retrains ten critics (seeds 42–51) on real January/April 2025 data. The severe block moves the hand continuous ladder from V25.2's 2.73/2.61/2.22/0.51 MWh to **6/4/2/0 MWh**, and the frozen test turns the V25.2 null into **+1,567 AUD per event** over the tuned scalar (exact paired sign-flip p = 0.008; event bootstrap CI [591, 2,629]; 18-controller Holm p = 0.133). All five per-seed critics and the ten-critic ensemble still select the mild 2/2/1/0 ladder; their seed-mean test revenue is 11,305 ± 406 AUD, 1,637 below the hand ladder, with the loss concentrated in January 2026 and October 2026 stress. The dual-calibrated shield (DC-PCIS) prices the reserve row against the ensemble risk premium with a trust region and a no-relaxation spike override, but it is **operationally inert**: only 25 of 2,304 scheduled recalibrations (1.09%) move the ladder, and the full rule is −49 AUD per event versus the static shield (p = 0.047). The 24 h recalibration arm is a proved no-op. No genuinely fresh post-2026-11-07 NEM data is available (AEMO archive 404 for 2026-11-08/09); the test panel is reused.
- **[New: V25 chronological validation and full-LP dual sensitivity](reports/v25_chronological/README.md)** · [dual derivation](docs/v25_full_lp_duals.md) · [theory page](website/theory.html)
  - Replaces V24's retrospective split with a strict pre-cutoff protocol: train Jan/Feb/Apr 2025, tune baselines on Jun/Jul 2025, select the shield on Sep/Oct 2025, then freeze everything and test every window from Nov 2025 onward. A fresh critic is trained only on real Jan/Feb/Apr 2025 data. The test panel is evaluated per event, per day and per interval, with paired day/event bootstrap intervals. **The strict test does not reproduce V24's dominance claim.** The clean V25 continuous/discrete ladders are slightly worse than the tuned scalar on event mean (paired event-bootstrap intervals include zero) and trade severe-stress revenue for calm-period revenue. The positive event-mean gains are confined to exposed prior baselines (V24 curve, audit ladder, grid4, prior critic + prior curve); none of the V25-clean controllers has an event-mean interval that excludes zero. V24 selected the prior curve on a validation set that included January 2026, a V25 test stress event; its advantage is consistent with validation leakage, not forward-time generalization. The fixed-threshold and quantile baselines are competitive but not dominant. The study also extracts reserve-row duals from the actual scenario LP, validates the HiGHS sign convention against finite differences (mean relative error \(8.3\times10^{-12}\)), and shows why the one-step illustrative shadow price is not the full-LP dual: the current-price one-step correlates only 0.09–0.11 with the actual dual, while the scenario-average diagnostic correlates 0.66–0.93; with a 5 MW battery and five-minute intervals, the shield is power-limited in 66–93% of intervals. The test windows are a reused-period chronological evaluation, not a project-level blind holdout; the exposure ledger is committed.
- **[New: V21 conditional reserve guarantee and learning-versus-optimization attribution](reports/v21_attribution/README.md)** · [guarantee proof](docs/v21_reserve_guarantee.md) · [reserve-level sweep](reports/v21_reserve_sweep/README.md)
  - Replaces the per-scenario reserve rows with one deterministic row over every ordinary-price band, proves the conditional inventory guarantee \(E_t\ge R \Rightarrow E_{t+1}\ge R\), and replaces the replay hybrid oracle with a true joint battery+solar+connection perfect-foresight LP. The six-controller attribution separates the reserve, scenario optimization, and learned critic: the reserve dominates, while the learned critic adds a modest calm/worst-window benefit over the **default** hand-designed value; V22's tuned hand value is competitive. A fair one-step selector shows the adaptive-reserve failure is credit assignment, not MLP capacity. A reserve-level sweep (R=0/2/4/6/8) shows the learned-critic stress premium over a hand-designed value falls monotonically as the reserve rises, consistent with the reserve substituting for learned inventory protection. A course-aligned dynamics lab adds the explicit state/action/transition/reward model, a phase portrait, learned value and shadow-price slices, and a discounted Bellman value-iteration check.
- **[New: V22 price-contingent inventory shield](reports/v22_pcis/README.md)** · [guarantee](docs/v22_pcis_guarantee.md) · [literature boundary](docs/v22_literature.md)
  - Adds a validated multi-threshold reserve ladder to the existing six-band scenario LP. The four-threshold grid-aligned shield moves the stress/mean frontier beyond scalar learned R=8 and beats the fixed-threshold R=8 rule on stress, calm and five-window mean, with a slightly worse worst window. All 90 runs had zero infeasible intervals. The fixed-threshold and hand-designed baselines were tuned on March/August/November 2025; the tuned hand value at R=6 is stress/mean-competitive with the learned critic, so the learning premium is not robust. The PCIS ladders themselves are an exploratory frontier comparison, not a tuned held-out result.
- **[New: V23 counterfactual reserve opportunity](reports/v23_reserve_opportunity/README.md)**
  - Paired-future study of scalar reserves over 12 h and 24 h. Most of the hindsight switching opportunity is explained by choosing a better fixed reserve for the held-out window; residual per-state switching is small (179 AUD at 12 h, 106 AUD at 24 h) and a causal RandomForest does not capture it. This is a negative result for per-state adaptive reserve learning in the scalar class, and supports the V22 structural shield / regime-level reserve direction. Following the audit's decision rule, we do not train a larger CRIC/Laya model yet.
- **[New: V24 continuous inventory shield and independent stress events](reports/v24_continuous_pcis/README.md)**
  - Learns a monotone continuous reserve curve (about 7.2 / 7.2 / 3.4 / 1.1 MWh at 350 / 1,500 / 5,000 / 15,000 AUD/MWh) on older real stress events, validates on newer ones, and tests on the five V21 windows plus two new held-out real stress events (Apr 2025 and Feb 2026) and a calm window. The continuous curve dominates scalar R=8 on stress, calm, mean and worst-window, while remaining a balanced point against the more aggressive grid4 shield. The explicit RL + control refinement (RL-CPCIS: learned critic + policy search) is worse on the independent test set; the hand value remains better, so the shield does not require the neural critic. All 64 test runs had zero infeasible intervals.
- **[New: V24 reserve–learning substitution theorem](docs/v24_substitution_theorem.md)** · [theory report](reports/v24_substitution/README.md) · [proof page](website/theory.html)
  - Proves the one-step KKT mechanism behind the empirical substitution effect: the reserve shadow price is π_R = (η_d(p−w) − λ(R))₊, protected value decomposes as unconstrained value minus the integral of the protection cost, and when the shield binds the learned value cannot change ordinary discharge. The theorem is a one-step local result; the scenario LP is the risk-weighted implementation. Numerical checks are in `tests/test_substitution_theorem.py`, with the empirical illustration in `reports/v24_substitution/fig_substitution.png`.
- **[V20 corrected stress accounting and adaptive reserve](reports/v20_adaptive_reserve/README.md)** · [protocol](docs/v20_accounting_and_reserve_protocol.md)
  - Fixes the V19 capture ratio (hybrid plant revenue was divided by a battery-only oracle), records every infeasible execution, re-evaluates October/June with battery-only capture and hybrid incremental revenue, and compares fixed reserves 0/2/4/6/8 MWh with causal adaptive rules and a battery-matched Spike Guard. Data provenance and a verification script are committed.
- **[V19 stress-aware bidding — spike-reserve carve-out](reports/v19_stress_dfl/README.md)** · [literature review](docs/v19_literature_review.md) · [protocol](docs/v19_stress_protocol.md)
  - Carves a fraction of stored energy out of normal arbitrage and offers it only in a high-price spike band. On the real October 2026 NEM event, the reserve lifts spike capture from 37% to 94% (4 MWh) or 100% (6 MWh); it also generalizes to the June 2025 NEM event. The synthetic holdout identifies the boundary: when the baseline already has charge, the reserve only costs opportunity. It is a stress hedge, not a universal improvement.
- **[V18 numerical correctness, causal isolation, and fresh evaluation](reports/v18_validation/README.md)** · [technical note](docs/v18_numerical_validation.md)
  - Removes the LP/QP fallback mismatch, certifies full QP KKT residuals, expands independent Clarabel validation from 2 to 38 cases, matches initialization exactly, isolates the co-state cap and detached backbone in a 2x2x2 factorial, and evaluates a frozen untouched November 2026 window. Headline: training improves over identical initialization on 5/5 seeds, but the V17 Method C advantage does not generalize to the fresh calm window.
- **[New: DAB-Net — Differentiable Adaptive BDU Network Benchmark](reports/dab_net_benchmark/README.md)** · [Mathematical Formulation](docs/research/dab_net_formulation.md)
  - Our novel neuro-symbolic deep architecture mapping market context directly to compliant 20-band AEMO IESS bid curves. Guarantees 0 physical infeasibilities via dynamic softmax headroom allocation, enforces AEMO cross-direction convexity via cumulative simplex projection, and trains end-to-end through temperature-relaxed differentiable market clearing. Achieves AUD 122,377.48 under extreme December 2025 spikes with a record 70.5% spike capture rate and only 0.90 full cycles (a 6x–14x battery wear reduction over rolling MPC and deep RL).
- **[Deep RL vs MPC Benchmark (SAC & PPO)](reports/rl_benchmark/README.md)**
  - Hard constraint-safety evaluation proving that unconstrained RL collapses (100% violation rate), while action-projected Safe PPO beats point MPC in calm markets (AUD 61,219 vs 57,655) and spikes (AUD 100,493 vs 89,994).
- **[V9 Market-Consistent Bid Curves & Constraint-Safe Execution Study](reports/v9_bidding_study/README.md)** · [BDU DRO Literature Review](docs/research/distributionally_robust_bdu_bidding_literature.md)
  - Enforces combined inverter power limits ($\max(c, d+r) \le P^{\max}$) with zero silent clipping; causal bid curve formation without lookahead price leakage; AEMO EMMS cross-direction bid convexity ($\max P^c \le \min P^d$); clean 7-policy ablation across 3 regimes showing 20-band BDU curves beat simple 2-band bids in all regimes (+AUD 2,665 to +AUD 6,527 in spikes; max AUD 123,888.22), with 0.000000 AUD ledger reconciliation and zero physical infeasibilities across 6,048 intervals.
- **[Distributionally Robust SPI & AEMO IESS 20-Band BDU Bidding Study](reports/distributionally_robust_study/bdu_dr_spi_report.md)**
  - Compliant AEMO Scheduled Bidirectional Unit (BDU) bidding under NER Clause 3.8.6 with physical SOC coupling; zero physical infeasibility; automated opportunistic spike capture drives net returns to AUD 117,225 (+AUD 61,531 / +110.5% over passive solar).
- **[Adaptive Safe Policy Improvement (SPI) Meta-Selector & Spike Headroom Guard](reports/adaptive_safe_selector/spi_evaluation_report.md)** · [SPI Literature Review](docs/research/safe_policy_improvement_literature.md)
  - Eliminates calm-market degradation (+AUD 343 over passive), matches negative-price arbitrage (+AUD 17,088 / +131.9%), and hits global maximum during extreme spikes (+AUD 43,061 / +77.3% over passive).
- **[Cross-Regime Storage Control & Spike Stress Study](reports/cross_regime_study/README.md)** · [Cross-Regime Literature Review](docs/research/cross_regime_spike_literature.md)
  - Multi-seasonal evaluation across Calm (Oct 2026), Winter Negative-Price (July 2025), and Extreme Spike (Dec 2025, up to AUD 14,001/MWh) regimes.
- [Research method enhancements — closed-loop recourse, persistence-anchored GBDT, and battery churn regularization](reports/research_enhancements/README.md)
- [Locked eight-week replication — block 1 complete (1/8), learned selectors underperform joint MPC](reports/mechanism_replication/README.md)
- [Implementation review and corrected V8 forecast/accounting audit](reports/review_2026_10_30/README.md)
- [Superseded V8 report, retained with correction warning](reports/v8_information_timing/README.md)
- [V7: controlled curtailment timing and the solar signal](reports/control_timing/README.md) · [protocol](docs/control_timing_protocol.md)
- [V6 economic-consistency audit: the block-1 passive-solar gap is a forecast/scheduling issue](reports/economic_consistency/README.md) · [protocol](docs/economic_consistency_protocol.md)

- [Signed full-week advantages versus short continuation](reports/signed_advantage/README.md)
- [20-paper method/evaluation review and next research design](docs/research/deep_review_2026_10_29/README.md)
- [Previous: rollout-label pairwise selector and failed promotion gate](reports/rollout_ranker/README.md)
- [Implementation re-audit and corrected training-tail interpretations](reports/training_tail_reaudit_2026_10_29/README.md)
- [Previous: fixed-policy continuation across training weeks](reports/training_tail/README.md)
- [Internal V1–V5 project review and paper assessment](docs/research/project_review_2026-10-28.md)
- [Previous: fixed-policy continuation and July expert rankings](reports/policy_tail/README.md)
- [Previous: V5 expert opportunity and inventory-continuation diagnosis](reports/expert_opportunity/README.md)
- [V5 assessment and targeted primary-source checks](docs/research/v5_assessment.md)
- [Previous: controlled value/advantage refinement](reports/advantage_selector/README.md)
- [Previous: state-aware fitted-Q expert selector](reports/expert_selector/README.md)
- [Previous: locked disjoint-date reserve validation](reports/reserve_validation/README.md)
- [Previous: spike forecast-channel forensics and simple correction](reports/spike_forensics/README.md)
- [Causal reserve-price persistence control](reports/reserve_persistence_control/README.md)
- [Previous: held-out inventory-value / reserve-filter experiment](reports/inventory_value/README.md)
- [Inventory-value method review and assumptions](docs/research/inventory_value_review.md)

- [Matched SPO+ coordinate / clipping-gradient intervention](reports/spo_intervention/README.md) (reused validation only)
- [Research behind the intervention and next method ideas](docs/research/spo_intervention_review.md)

- [V4 controlled mechanism decomposition](reports/mechanism/README.md) (exploratory, previously observed periods)
- [SPO+ clipping and conditioning diagnosis](reports/spo_conditioning/README.md)
- [Working paper draft](docs/paper/draft.md), [paper methods and proposition](docs/paper/method_decomposition.md), [working outline](docs/paper/outline.md), and [defense notes](docs/defense_notes.md)
- [V4 primary-source research review](docs/research/v4_mechanism_review.md)

- [Interactive project website](https://solar-battery-research-samir.starrymacaw7.chatgpt.site) (private, owner sign-in required)
- [V21 interactive reserve selector](website/reserve_selector.html) (static source; precomputed October 2026 trajectories at 0/2/4/6/8 MWh)
- [V21 dynamics and Bellman lab](reports/v21_dynamics/README.md) · [interactive page](website/dynamics.html) (state/action/transition model, value slices, phase portrait, browser DP)
- [A1 research poster](output/pdf/solar-storage-poster.pdf)
- [Website/poster build instructions and checks](website/README.md) · [public-review deployment checklist](website/DEPLOY.md)

- [Preserved: locked December/March evaluation](reports/confirmatory/README.md)

- [Previous: V3 reproduction, matched FCAS value and optimization checks](reports/v3_results.md)

- [One-page research narrative](docs/research_narrative.md)
- [Previous: conditional energy + R6 reserve experiment](reports/fcas/README.md)
- [Paper research agenda and novelty limits](docs/paper/research_agenda.md)
- [FCAS rules, related work and frozen protocol](docs/fcas_protocol.md)

- [Previous: decision-focused learning comparison](reports/decision_focus/README.md)
- [Decision-focused frozen protocol](docs/decision_focus_protocol.md)
- [FCAS next milestone contract](docs/fcas_next_milestone.md)
- [Previous: causal calibration and externally documented spike stress](reports/calibration/README.md)
- [Correction to the earlier interval-coverage interpretation](reports/calibration/coverage_correction.md)
- [Calibration research and frozen protocol](docs/calibration_protocol.md)

- [Previous: uncertainty-aware research and new 28-day experiment](reports/uncertainty/README.md)
- [Uncertainty research review](docs/research/uncertainty_review.md)
- [Frozen uncertainty protocol](docs/uncertainty_protocol.md)

- [Previous study: diagnosis and 80 held-out days](reports/study_results.md)
- [Detailed spike diagnosis](reports/diagnostics/README.md)
- [Frozen expanded-evaluation protocol](docs/expanded_protocol.md)
- [Glossary](docs/glossary.md)
- [Research and paper summaries](docs/research/literature_review.md)
- [Mathematical model, information timing and limitations](docs/formulation.md)
- [Work log, issue table and next phases](docs/roadmap.md)
- [Original pilot results](reports/pilot_results.md) — preserved under reports/archive/pilot_v1 with matching source snapshots
- [Original GPT notes, preserved](GPT_Notes/v1.md)

## Reproduce

Python 3.11+; CPU-only, SciPy HiGHS MILP, no commercial solver required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/download_data.py --days 2
# Inspect the small extract before expanding:
python scripts/download_data.py --days 14
python scripts/download_solar.py
python -m pytest -q
python scripts/run_experiment.py
python scripts/summarize_results.py
python scripts/verify_results.py
```

If running without editable installation, prepend `PYTHONPATH=src` to the final
commands. The checked-in configuration fixes dates, asset, split, horizon and seed.
Raw archives are cached and hash manifests are saved. Archive retention can change;
preserve raw ZIPs locally for exact replay. Data downloads use the public AEMO
endpoints and do not require credentials. Review source reuse terms before
redistributing data; raw ZIPs and processed data are excluded from Git.

## Layout

| Path | Contents |
|---|---|
| `configs/` | Explicit pilot configuration |
| `scripts/` | Download and experiment entry points |
| `src/solar_bidding/` | Data validation, forecasting, physics, optimizer |
| `tests/` | Accounting, feasibility, data-integrity and leakage checks |
| `docs/` | Research, assumptions, decisions and phase plan |
| `data/` | Cached raw/processed data and provenance manifests |
| `reports/` | Metrics, trajectories, run metadata and figures |

The final solar/reserve scope uses scaled measured solar telemetry and an assumed
enabled reserve capacity model. It does not simulate offer clearing or activation.
Interpret all revenue as simulated value under the documented assumptions.

## Reproduce the latest continuation diagnostic

```bash
PYTHONPATH=src:scripts python scripts/run_training_tail.py
PYTHONPATH=src:scripts python scripts/verify_training_tail.py
PYTHONPATH=src:scripts python scripts/analyze_training_tail.py
PYTHONPATH=src:scripts python scripts/report_training_tail.py
PYTHONPATH=src:scripts python scripts/verify_training_tail_report.py
```

The producer, analysis and report writers refuse overwrite. Use an isolated copy
with an empty `reports/training_tail` directory. The training-tail study reuses
the observed January/February/April/June 2025 grids and the frozen models; no
download or new market data are required.

## Reproduce the V6 economic-consistency audit

```bash
PYTHONPATH=src:scripts python scripts/audit_economic_consistency.py
PYTHONPATH=src:scripts python scripts/verify_economic_consistency.py
PYTHONPATH=src:scripts python scripts/report_economic_consistency.py
PYTHONPATH=src:scripts python scripts/verify_economic_consistency_report.py
```

This post-hoc audit reads existing trajectories only. It fits and selects
nothing, changes no frozen eight-block result, and requires no new download.

## Reproduce the V21 guarantee and attribution study

```bash
PYTHONPATH=src:scripts python scripts/v21_attribution_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v21_reserve_sweep.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v21_reserve_sweep.py
PYTHONPATH=src:scripts python scripts/build_v21_dynamics.py
PYTHONPATH=src:scripts python scripts/v22_pcis_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v22_tune_fixed_threshold.py
PYTHONPATH=src:scripts python scripts/report_v22_pcis.py
PYTHONPATH=src:scripts python scripts/v23_reserve_opportunity.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v23.py
PYTHONPATH=src:scripts python scripts/v24_continuous_pcis.py --workers 3
PYTHONPATH=src:scripts python scripts/v24_rl_curve.py --workers 3
PYTHONPATH=src:scripts python scripts/build_substitution_figure.py
PYTHONPATH=src:scripts python scripts/report_v24.py

# V25: strict pre-cutoff tuning, frozen post-cutoff test, full-LP reserve duals
PYTHONPATH=src:scripts python scripts/v25_train_critic.py --seed 42 --epochs 30
PYTHONPATH=src:scripts python scripts/v25_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_extend_scalar.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_test.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_dual_study.py
PYTHONPATH=src:scripts python scripts/report_v25.py

# V25.3: severe validation, ten critics, and DC-PCIS
PYTHONPATH=src:scripts python scripts/v25_3_train_critic.py --seeds 42 43 44 45 46 47 48 49 50 51 --epochs 30
PYTHONPATH=src:scripts python scripts/v25_3_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_fix_ensemble.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_patch_seed_scores.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_dc_tune.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_test.py --workers 4
PYTHONPATH=src:scripts python scripts/v25_3_dc_analysis.py
PYTHONPATH=src:scripts python scripts/report_v25_3.py
PYTHONPATH=src:scripts python scripts/v25_3_manifest.py
PYTHONPATH=src:scripts python scripts/v21_train_selector_onestep.py
PYTHONPATH=src:scripts python scripts/v20_eval_mlp.py --workers 3 \
  --checkpoint reports/v21_selector/selector_mlp_onestep.pt --prefix v21_mlp_onestep
PYTHONPATH=src:scripts python scripts/report_v21.py
PYTHONPATH=src:scripts python scripts/build_reserve_selector_data.py
```

The attribution uses the existing V19 checkpoints and five windows, so it needs
no new market download. `tests/test_stress_reserve.py` enumerates every
ordinary-band clearing subset and checks the conditional transition;
`tests/test_v21_attribution.py` checks the hand-designed baselines and verifies
that the joint hybrid oracle dominates the replay schedule with no simultaneous
charge/discharge. The interactive reserve selector is
`website/reserve_selector.html`, backed by the precomputed
`website/reserve_data.json`.

## Reproduce the V20 accounting and adaptive-reserve study

```bash
PYTHONPATH=src:scripts python scripts/build_v20_data_provenance.py
PYTHONPATH=src:scripts python scripts/verify_v20_data.py
PYTHONPATH=src:scripts python scripts/v20_accounting_audit.py --workers 3
PYTHONPATH=src:scripts python scripts/v20_reserve_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v20_train_reserve_selector.py
PYTHONPATH=src:scripts python scripts/v20_eval_mlp.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v20.py
```

The expanded market CSVs remain gitignored; `reports/v20_data_provenance.json`
records their SHA256 hashes and acquisition instructions.

## Reproduce the V19 stress study

```bash
PYTHONPATH=src:scripts python scripts/v19_stress_dfl.py --seed 42 --epochs 30
PYTHONPATH=src:scripts python scripts/v19_benchmark.py --workers 3
PYTHONPATH=src:scripts python scripts/v19_stress_holdout.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v19.py
```

The October 2026 window is a development stress event; June 2025 and the
held-out synthetic seeds are the stress holdouts.

## Reproduce the V18 validation

```bash
PYTHONPATH=src:scripts python scripts/download_v18_fresh.py
PYTHONPATH=src:scripts python scripts/v18_diagnose_v17_pipeline.py
PYTHONPATH=src:scripts python scripts/v18_initialization_baselines.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_gradient_diagnostics.py --samples 48
PYTHONPATH=src:scripts python scripts/v18_factorial_study.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_six_regime.py --workers 3
PYTHONPATH=src:scripts python scripts/v18_fresh_holdout.py --workers 3
PYTHONPATH=src:scripts python scripts/report_v18.py
```

The V18 fresh window is acquired once, frozen with hashes, and evaluated once.
The factorial and six-regime runs are development evidence, not holdouts.

## Reproduce the V8 information-timing audit

```bash
PYTHONPATH=src:scripts python scripts/run_v8_information_timing.py
PYTHONPATH=src:scripts python scripts/verify_v8_information_timing.py
PYTHONPATH=src:scripts python scripts/report_v8_information_timing.py
```

The V8 audit uses only existing block1 forecast points and one AEMO P5 archive
day. It fits and selects nothing and changes no controller.

## Reproduce the V7 control-timing audit

```bash
PYTHONPATH=src:scripts python scripts/correct_v6_forecast_report.py
PYTHONPATH=src:scripts python scripts/audit_economic_consistency.py
PYTHONPATH=src:scripts python scripts/verify_economic_consistency.py
PYTHONPATH=src:scripts python scripts/report_economic_consistency.py
PYTHONPATH=src:scripts python scripts/verify_economic_consistency_report.py
PYTHONPATH=src:scripts python scripts/probe_solar_availability.py
PYTHONPATH=src:scripts python scripts/run_control_timing.py
PYTHONPATH=src:scripts python scripts/verify_control_timing.py
PYTHONPATH=src:scripts python scripts/report_control_timing.py
PYTHONPATH=src:scripts python scripts/verify_control_timing_report.py
```

The V7 contracts hold saved battery actions and SOC fixed; they are
counterfactual information contracts, not retrained policies. No future
eight-block data is acquired.

## Reproduce the expanded study

These commands preserve the original pilot outputs. Local raw ZIPs are reused.
The downloaders keep at most four requests active. No credentials or GPU are used.

```bash
PYTHONPATH=src python scripts/diagnose_spike.py
PYTHONPATH=src python scripts/download_expanded.py
PYTHONPATH=src python scripts/run_expanded.py
PYTHONPATH=src python scripts/verify_expanded.py
PYTHONPATH=src python scripts/report_expanded.py
PYTHONPATH=src python scripts/download_full_months.py
# The recorded August offline hindsight solve needed a longer deadline:
mkdir -p reports/full_months/august
PYTHONPATH=src python scripts/finish_offline_oracle.py
PYTHONPATH=src python scripts/run_full_months.py
PYTHONPATH=src python scripts/verify_full_months.py
PYTHONPATH=src python scripts/report_study.py
```

The first phase uses 14 training + 7 validation + 7 test days per seasonal window.
The separate extension uses 14 training + 7 validation days before each full
February/August test month. Six-hour planning and terminal multiplier 1 were
selected on January validation and frozen. The extension was added after the
initial three test weeks showed no spikes; that adaptive coverage decision is
explicit in the protocol and combined report.

Runs checkpoint each completed controller and record source/config fingerprints.
An interrupted run can resume from completed controllers. If core source changes,
start a new output folder or preserve the old run first; do not silently mix code
versions. Model fitting uses only local pretest history. Test battery energy is
continuous across days, and all candidates share a common reporting inventory value.

The old root-level pilot source_manifest describes its original source version;
use the preserved matching source under reports/archive/pilot_v1/source to replay
that version exactly. New run specifications identify the expanded study's code.
The currently installed runtime's observed package versions are recorded in
requirements-observed.txt; this is an environment snapshot rather than a complete
cross-platform dependency lock.

The offline oracle helper records a separate 120-second solver deadline and source
fingerprint for the full August hindsight problem. The original ten-second offline
attempt timed out on this host; all online-controller solves retained their original
settings. If a run was interrupted at that oracle, complete the helper and resume
run_full_months.py; completed controllers are read from checkpoints.

## Reproduce the uncertainty experiment

Research and protocol are frozen separately in docs/uncertainty_protocol.md and
configs/uncertainty.json. This study uses 14 training, 7 calibration, 7 validation
and 14 test days per window. Forecasts are not refit after collecting calibration
errors. It compares tuned rules, a point forecast, bootstrap-mean and joint
scenario controls using the same fractional solar-curtailment actuator.

```bash
PYTHONPATH=src python scripts/download_uncertainty.py
PYTHONPATH=src python scripts/run_uncertainty.py
PYTHONPATH=src python scripts/verify_uncertainty.py
PYTHONPATH=src python scripts/report_uncertainty.py
```

Core source fingerprints and each completed controller's trajectory, daily values,
metrics and residual library are retained under reports/uncertainty. Completed
controllers are reused on resume. The validation grid is small, uses May validation
only, and is frozen before either test. A zero selected risk penalty is allowed.
The independent verifier reconstructs the calibration errors, checks chronology
and disjoint test timestamps, and recomputes daily CVaR independently.

This open-loop scenario planner shares all future controls across paths, which
prevents anticipatory scenario-specific actions but is conservative. Eight paths
provide only two effective CVaR tail paths at alpha 0.75. Its empirical forecast
intervals have no formal coverage guarantee. The results are not pooled with the
older 80-day study because actuator and calibration protocols differ.

## Reproduce causal calibration and spike stress

```bash
PYTHONPATH=src python scripts/audit_ensemble_coverage.py
PYTHONPATH=src python scripts/download_calibration.py
PYTHONPATH=src python scripts/run_calibration.py
PYTHONPATH=src python scripts/verify_calibration.py
PYTHONPATH=src python scripts/report_calibration.py
```

The first command reproduces the original interval diagnostics under both quantile
conventions and adds a correction link to the older report. It changes no trading
outcomes. Run it after regenerating the old uncertainty report to retain that notice.
New methods use a mature-error rolling bank and an ECC-Q variant. CRPS, coverage
with matched conventions, trading value, empirical downside and causal access
traces are saved together. The independent verifier checks every error-access log,
recomputes daily values/CVaR and verifies that new test dates do not overlap the
previous studies. Financial controllers retain the prior matched fractional actuator.

December 18–24, 2025 is an explicitly event-targeted stress week selected from
AEMO/AER reports; it is reported separately from June 1–14 and October 15–21, 2026
calendar holdouts. Forecast-method selection uses the earliest December validation
block's empirical CRPS, not test profits. A forecast-score winner can lose trading
value; all variants and the negative stress result remain in the report.

## Reproduce the Cross-Regime Storage Control & Spike Study

```bash
PYTHONPATH=src:scripts python scripts/cross_regime_study.py
PYTHONPATH=src:scripts python scripts/verify_cross_regime.py
PYTHONPATH=src:scripts python scripts/report_cross_regime.py
```

Runs a 3-regime cross-market benchmark across Calm (Oct 2026), Winter Negative-Price (July 2025),
and Extreme Spikes (Dec 2025). Fully verified with 0.000000 AUD ledger discrepancy.

## Reproduce the Adaptive Safe Policy Improvement (SPI) Study

```bash
PYTHONPATH=src:scripts python scripts/adaptive_safe_selector.py
PYTHONPATH=src:scripts python scripts/verify_adaptive_safe_selector.py
PYTHONPATH=src:scripts python scripts/report_adaptive_safe_selector.py
```

Evaluates dynamic Safe Policy Improvement meta-selection with degradation hurdles, model
agreement, and spike headroom preservation. Outperforms individual baselines across all regimes
and eliminates calm-market degradation.

## Reproduce the Distributionally Robust SPI & AEMO IESS BDU Study

```bash
PYTHONPATH=src:scripts python scripts/distributionally_robust_study.py
PYTHONPATH=src:scripts python scripts/verify_distributionally_robust_study.py
PYTHONPATH=src:scripts python scripts/report_distributionally_robust_study.py
```

Runs the post-March 2025 AEMO Scheduled Bidirectional Unit (BDU) 20-band bidding benchmark
with physical inventory coupling and Wasserstein ambiguity dynamic hurdles. Fully verified with
zero physical infeasibilities across 6,048 intervals and exact 0.000000 AUD ledger reconciliation.

## Repository contents

GitHub repository: [mohamedsamirx/RL_Final_Project](https://github.com/mohamedsamirx/RL_Final_Project).

Code, tests, experiment configurations, research notes, reports, figures, provenance
manifests and saved evaluation trajectories are versioned. Downloaded raw archives,
processed input datasets, virtual environments and tool caches stay local. The
`data/raw` and `data/processed` placeholders retain the expected folder layout.
Use the download scripts and recorded archive hashes to recover the input data.
Saved reports retain the evidence for the completed experiments, including negative
results and the documented coverage-interpretation correction.
