# Inventory-value experiment: interpretation review

## Material Passport

VERIFIED for separate numerical/physical/cash/cache/filter checks; ANALYZED for
the scientific interpretation. This is not external replication or a new isolated
end-to-end reproduction. Course/poster and customer work are out of scope.

## Evidence and primary judgment

All 66 specified trajectories and three predefined IID paths per week are
retained. Contextual curve minus mean curve averages +AUD 0.76 in February and
−AUD 27.59 in June. The extra curve shape contributes about +AUD 1.23 / 0.06 over
the contextual scalar. Better global value prediction is therefore not enough
to claim an economically useful learning improvement in this implementation.

The June large gap versus nominal joint MPC is mostly already present for the
energy-only controller. A zero-call ledger gives −AUD 6,502.56 joint minus energy-
only, including −AUD 7,208.85 battery schedule cash and +AUD 836.00 reserve cash.
Energy-export cash differences on the 62 high-price intervals account for
−AUD 7,387.00; other intervals offset some of it. These are exact accounting
differences, not a unique identification of a forecast-error mechanism. In
particular, activation depletion cannot explain a zero-activation loss.

The next investigation should identify which energy decisions change when reserve
is admitted, what forecast tradeoffs motivate them and what a stronger planning
control can fix. Simply increasing value-model complexity or attributing the
large baseline gap to learning would not be supported by this evidence.

## Statistical/methodological fallacy scan — 11/11 checked

| Item | Assessment |
|---|---|
| Simpson's paradox | Two weeks and each activation path are shown separately; no pooled winner is claimed across the regime reversal. |
| Ecological fallacy | Path/controller outcomes do not establish behavior of actual plants or a market population. |
| Berkson/selection bias | Historical dates were chosen without reading their signals and checked against prior exposure. Only two NSW weeks are covered. |
| Collider bias | No causal regression adjusts for SOC, clipping or realized revenue; state-based diagnostics are explicitly conditional proxies. |
| Base-rate neglect | Activation probability is declared engineering pi=1/96, not inferred from FCAS events. None is a counterfactual planning misspecification condition. |
| Regression to mean | The method is not judged by a recovery from a chosen bad period; all fixed controls and both weeks are retained. |
| Survivorship bias | All 66 runs completed. Six zero-reserve physical/cash aliases are explicit. No failed/bad method was removed. |
| Look-elsewhere effect | Primary contrasts were declared and all results shown. Post-outcome margin/ledger diagnostics are labeled exploratory, with no p-values. |
| Forking paths | Date/method specs precede acquisition; source execution spec precedes fits/outcomes. Global design used later-calendar prior research, so the evaluation is retrospective, not prospective or publicly preregistered. |
| Correlation versus causation | Higher target accuracy is not claimed to cause gains/losses. Algorithm contrasts are conditional experiments; they do not identify a real-market causal intervention or a unique source of scheduling loss. |
| Reverse causality | Local fitting labels precede local tests, causal features are checked and future request paths are withheld from policies. Prices remain exogenous by assumption. |

Three paths reuse the same price week; they are not three independent market
regimes. Sixty-two high-price intervals may be serially clustered and are not
62 independent events. Teacher curves are energy-only six-hour hindsight targets,
not actual infinite-horizon joint values. The 24-origin margin diagnostic uses
an energy-only reference state and a one-step proxy, not realized episode regret.

## Numerical review and remaining limitations

96 tests pass. The independent arithmetic implementation checks 133,056 intervals,
112,896 exact reserve optima, every cache identity and 12,518 original solver
records. Restoring initial inventory marks is tested and checked against objective
certificates. Ridge fits and forecast arrays reproduce exactly under the frozen
input-parser convention; saved SOC records use round-trip parsing. The initial
parser audit failure is retained and no numerical tolerance was loosened.

All realized values use the same linear terminal mark. Learned values are not
added to revenue, and policies keep a fixed forecast horizon through the scoring
boundary. That mark still approximates economic continuation. Learning uses
51 coarse teacher origins, a fixed ridge class and no shape constraints; no
statement about all value-learning methods follows. Real acceptance, activation
statistics, hardware response and a stronger joint activation-aware planner remain
outside the experiment.

## Delivery self-review

Following `ecc:agent-self-evaluation`: accuracy 4/5 (full numerical evidence,
limited real-world contract), completeness 4/5 (all fixed cells and held-out
diagnostics, no general winning method), clarity 4/5 (matched controls and baseline
decomposition, technical notation still necessary), actionability 4/5 (sources,
data manifests and artifacts retained, full preservation audit needs old caches),
conciseness 4/5 (main report with detailed files, assumptions repeated for standalone
use). Overall 4.0/5 is an internal judgment, not a publication prediction. Human
scientific review and stronger independent coverage remain appropriate before
a broad research claim.
