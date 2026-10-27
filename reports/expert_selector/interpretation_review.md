# Expert-selector development: interpretation review

## Material Passport

VERIFIED for separate computational/input/model/report checks; ANALYZED for scientific interpretation. Observed-date development, one reused July validation week, no acquired August test. No external replication, new algorithm or general superiority claim.

## Judgment

The first model-based batch RL selector is a meaningful implementation step. All three SOC-aware FQI seeds improve on their no-SOC pairs and the training-selected constant in July development. The sequential comparison is weaker: median +4.46 AUD over the identical first-update myopic control, with a negative seed and a positive seed much larger than that median. The median final value remains 19.55 below original joint. Upholding the fixed gate rather than promoting seed44 prevents a post-hoc winning-seed claim.

The lower empirical daily CVaR score is useful descriptive evidence, but training was risk neutral and seven daily outcomes do not establish reliable tail protection. The gate was not rewritten around that favorable secondary result. A fresh period remains reserved for a future separately justified method.

## Statistical fallacy scan — 11/11 checked

| Pattern | Assessment |
|---|---|
| Simpson's paradox | Each seed and request case is retained; paired medians and marginal medians are distinguished. No favorable summary replaces the declared median gate. |
| Ecological fallacy | One hypothetical asset/week in NSW1 does not represent actual operators, other regions or a plant population. |
| Berkson/selection bias | Training and July validation were already observed and informed the direction. Counterfactual SOC/rare-event sampling is explicitly a designed development distribution, not independent market sampling. |
| Collider bias | No regression conditioned on realized profitability is claimed to identify a real-market causal effect. State/continuation differences are controlled algorithm comparisons within the simulator. |
| Base-rate neglect | pi=1/96/full-interval calls are specified engineering assumptions; no historical call-rate claim. |
| Regression to mean | The prototype is not judged solely by recovering the bad June baseline. The July median fails the required comparison despite favorable component results. |
| Survivorship bias | All nine models/36 validation replays are retained, including the unfavorable FQI seed. Existing controls and aliases are explicit. |
| Look-elsewhere effect | Fixed features/trees/iterations/seeds and go/no-go precede fitting. The score decomposition is labeled post-outcome and does not select a policy. |
| Forking paths | No seed/checkpoint/feature search follows validation. The August test is conditional and remains unacquired after gate failure. A new advantage-focused policy is only a proposal. |
| Correlation versus causation | SOC ablation shows a conditional model-class effect, not a unique physical mechanism or broad causal benefit. Common predicted-score variation is not proven to cause ranking error. |
| Reverse causality | Training rewards precede July. Policy features use issued forecasts and past signals; current actual price/solar appear only in training labels/settlement, and next context only in transition targets. |

Forest seeds share the transition dataset; request paths share the same market week. Synthetic grid states and two activation branches are not extra observed market episodes. The no-SOC comparison does not by itself identify a long-term benefit: removing SOC affects immediate value estimation too, which is why the paired myopic control is also required.

## Numerical and procedural review

The separate implementation checks inverse-propensity sampling, cached forecast reconstruction and future-signal invariance, every same-state expert proposal and two-branch physical/reward label, all first-control/bound certificates, training-only constant selection, deterministic retraining of all 144 fitted updates, all saved policy scores/choices/cash and the fixed gate. A separate report audit verifies 72 case contrasts, paired seed medians and choice shares. The seven new tests include nonlinear branch continuation, potential telescoping, exact same-state expert calls and a finite-horizon Bellman toy; the full suite has 112 passes.

The reward/terminal convention is checked independently. Learned Q scores never enter realized income. Twenty-four updates are finite-lookahead approximation, not proof of infinite-horizon convergence. An increasing training MSE across updates can reflect changing targets/horizons; it is not automatically divergence. Compressed observations, coarse SOC coverage, tree approximation and unmodeled market acceptance remain limitations.

Five actual verifier failures are retained. They concern conditional-date indexing, repeated cache traversal, CSV parser/reserialization differences in aggregate summaries, handling intentionally absent metadata in those summaries, and function definition order. Aggregate cash differences were at most 2.91e−11 AUD; numeric comparison uses identical missing-value masks and absolute 1e−9 tolerance only for that reserialized summary. Exact SOC hex/cache identities and model target/prediction hashes remain exact. No model source, data, policy result or hypothesis threshold was changed to pass the audit. The focused Bellman toy also uses a small mathematical comparison tolerance for an 8.9e−16 floating-point rounding difference; repeated seeded model traces are still checked exactly.

## Internal delivery review

Accuracy 4/5: audited method and evidence boundaries, limited market fidelity. Completeness 4/5: all prespecified development cells and gate, no fresh test after failure. Clarity 4/5: sequential versus myopic and paired versus marginal comparisons explicit. Actionability 4/5: reproducible data/model artifacts and a specific unimplemented follow-up. Conciseness 4/5: main report with separate detailed records. Overall 4/5 is internal, not publication readiness or a prediction of research success.
