# FCAS extension: evidence review and research direction

Research date: 25 October 2026 (America/Toronto). This is a targeted review, not an
exhaustive systematic review. Searches cover the supplied Li papers, battery
reserve DFL, recent PV–battery DFL, joint-market RL and official AEMO technical
and settlement documents. Query logs are summarized below. Metadata and abstract
screening are distinguished from reading a model or result section. No outside
paper's gains are treated as reproduced results.

## Research question and current scope

**How does explicit reserve activation affect the relative value of forecasting-
trained and decision-trained solar–battery controllers in a conditional Australian
energy-plus-R6 allocation model?**

The immediate study compares fixed controller families across identical market
data, battery, observations, accepted-capacity assumption and activation requests.
A fresh calendar block separates this extension from reusing every old test.
The November block is explicitly a regression replay. Publication is an aspiration;
this experiment cannot establish commercial returns or general method superiority.

## Closest work and why the contribution must be narrower

| Source | Evidence inspected | Relevance and boundary |
|---|---|---|
| [Li et al., 2024, Temporal-Aware DRL](https://arxiv.org/abs/2402.19110) | Full PDF retrieved; system-model equations (3), (10), (11) inspected | Joint Australian energy/contingency markets and contingency-indicator energy changes are already modeled. We cannot claim to be first to account for activation. Their transformer/SAC system is not reproduced here. |
| [Li et al., 2024, solar-storage](https://arxiv.org/abs/2401.15853) | Primary abstract and previously saved project review | Solar/storage co-operation is established prior work; this extension adds a limited reserve-delivery experiment to our existing solar model. |
| [Paredes et al., 2025, reserve DFL](https://doi.org/10.1016/j.segan.2025.101677) | Full publisher-version PDF from [University of Mons](https://orbi.umons.ac.be/bitstream/20.500.12907/52795/1/1-s2.0-S2352467725000591-main.pdf); model, real-time adjustment and conclusion inspected | Belgian aFRR DFL predicts prices and event durations and handles real-time correction. This rules out a first-DFL-for-battery-reserves claim. Its convex primal–dual formulation differs from our MILP oracle and Australian case. |
| [Smets et al., EEM 2025](https://doi.org/10.1109/EEM64765.2025.11050194) | Primary DOI metadata/abstract screened | Storage SPO+ and overfitting/regularization are already studied. Our negative result needs a mechanism and stronger evaluation, not just an overfitting label. Full algorithm not reproduced. |
| [Depoortere, Kazmi & Driesen, 2026](https://doi.org/10.1016/j.est.2026.121152) | Publisher abstract, discussion and limitations screened | PV–battery DFL and sensitivity to other uncertain inputs are close precedents; residential cost minimization differs from NEM merchant control. Full quantitative methods not audited. |
| [Hendrickx, Pavirani & Develder, ACM 2026](https://doi.org/10.1145/3765611.3815430) | Publisher abstract and results excerpt screened | Multi-market battery control with time-varying European FCR commitments is already studied. FCR commitments are not Australian R6. |
| [Cardo-Miota et al., Applied Energy 2025](https://doi.org/10.1016/j.apenergy.2025.125561) | Publisher abstract screened | TD3 for co-located renewable/storage and Irish energy/DS3 services further limits broad novelty claims. Different market and technical service. |
| [Elmachtoub & Grigas, SPO](https://arxiv.org/abs/1710.08005) | Prior project derivation and gradient tests | Methodological source for the surrogate. A new application/extension does not make SPO+ itself our contribution. |

A 2026 UNSW thesis record was also screened; its full text is embargoed until
2028, so no algorithm or empirical claim is based on reading that thesis. Search
results about LLM-coordinated bidding were not used as a reason to add LLM agents
to this numerical control problem.

## Official rule-to-model ledger

| Source and locator | Verified fact | Treatment here |
|---|---|---|
| [AEMO MASS v8.2](https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/ancillary_services/2024/market-ancillary-services-specification---v82-effective-3-june-2024.pdf), effective 3 June 2024, §§5.2, 6.3–6.4, Table 8 | Headroom is required; fast-service assessment uses 1–6 s and 6–60 s windows; dispatch enablement differs from an offer. | A full five-minute energy guard is our conservative envelope, not a prescribed R6 sustain time. Capacity is conditionally assumed enabled. |
| [BESS guide v4.0](https://www.aemo.com.au/-/media/Files/Electricity/NEM/Security_and_Reliability/Ancillary_Services/Battery-Energy-Storage-System-requirements-for-contingency-FCAS-registration.pdf), effective 28 June 2024, §2 | Registration needs response/control tests and suitable measurements; nameplate alone does not establish eligible capacity. | Illustrative 4 MW limit is an assumption, not an approved plant capability. We omit charging-to-discharge reserve modes. The September 2026 v5 guide is not retroactively applied to 2025. |
| [AEMO settlement guide v7.2](https://www.aemo.com.au/-/media/files/electricity/nem/data/ancillary_services/2025/settlements-guide-to-ancillary-services-and-frequency-performance-payments.pdf), §2.3 and version history | Capacity payment uses enabled MW × service price / 12 for a five-minute interval. v7.1 preceded v7.2; v7.2 starts 2 December 2025. | No efficiency multiplier on enabled MW; activation energy is counted separately exactly once in energy cash. The accessible guide postdates October/November; historical-version retrieval limits are disclosed rather than claiming v7.1 was fully inspected. Official NER §3.15.6A search excerpts independently agree on the capacity formula, but exact historical rule-version selection was not established. |

Official PDFs were successfully read through the web PDF reader after direct
HTTP download returned 403. Consequently `fcas_sources.json` contains failed local
download records for those PDFs; they do not have fabricated byte hashes. Li and
Paredes PDFs have local SHA256 hashes. Relevant official document sections were
read, not merely inferred from file names. This does not constitute a registration
or settlement-compliance assessment. Loss factors, recovery charges and PFR/FPP
payments are excluded from gross operating value.

## Public frequency-data feasibility probe

The official [electricity data-model documentation](https://nemweb.com.au/Reports/Current/MMSDataModelReport/Electricity/Electricity%20Data%20Model%20Report_files/Elec78.htm)
identifies `FPP_REGION_FREQ_MEASURE` as curated four-second frequency data. A
64 KiB HTTP range probe of the November 2025 consolidated ZIP confirmed fields
`FREQ_DEVIATION_HZ`, `HZ_QUALITY_FLAG`, `FREQ_MEASURE_HZ`, timestamps, region and
version. The file is 408,775,812 bytes; its first records concern April revisions,
so the filename is not proof that every row is a November observation.

We do not substitute `FREQ_MEASURE_HZ` for raw frequency: it is a processed FPP
measure. No historical activation trace is claimed from this probe. A later
frequency reconstruction needs interval coverage, revision/version selection,
quality flags and an explicit device-response map. Four-second data also cannot
certify subsecond fast-service metering. The current financial activation cases
are therefore explicitly synthetic engineering sensitivities.

## Bias and alternative explanations

The old forecast-score loss and new SPO+ loss can reflect limited training data,
small ensembles, a weak linear class, finite-horizon terminal values, open-loop
scenario conservatism and objective mismatch. A negative DFL result alone does
not distinguish these causes. Similarly, synthetic activation can expose an
accounting failure without establishing its real-world frequency or materiality.
No individual prior paper is accused of a defect on the basis of our prototype.

The useful next contribution would combine a reproducible failure benchmark,
mechanistic ablations, and prospective month-level tests. A new algorithm is only
worth proposing after those ablations identify a failure that it can target.

## Search record

Searches included: `battery solar energy FCAS bidding reinforcement learning
decision focused 2025 2026 activation reserve Australia`; `battery decision focused
learning regret reserve activation forecasting optimization 2025 2026`;
`AEMO market ancillary service specification fast raise sustain`; `BESS contingency
FCAS registration`; and `FPP_REGION_FREQ_MEASURE frequency data model`.
Search snippets were followed to primary publisher, author/university, arXiv and
AEMO sources. We did not verify citation counts, journal rankings, universal
novelty, all references' competing interests, or all reported gains. The review
is sufficient to reject broad novelty claims, not to prove a narrow one.

## Evaluation-design details from the closest full texts

Paredes et al. §3.1 uses 2023 Belgian observations, reserving 20% of days randomly
for testing (292 training, 73 testing), and reports linear interpolation of missing
data. Its data-availability statement offers data on request. We do not infer
leakage or an error from that design; random-day and forward-block tests answer
different generalization questions. Our future comparison should preserve strict
forward chronology and an auditable gap policy, and should not describe this
paper as an independently reproduced open benchmark.

Li et al.'s experimental settings reserve the last two months after training on
the first ten, with five-minute episodes. That supports chronological comparison
as an established practice, rather than a new idea of this project. Its model
explicitly includes contingency indicators and service-specific energy durations.
The new prototype's full-interval guard is our own conservative experiment choice,
not a direct transcription or a claim that Li et al. ignores activation.
