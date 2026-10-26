# Inventory-dependent reserve value: frozen experiment

## Material Passport

Research experiment; no course-deliverable or customer work. Two previously
unprocessed historical windows are fixed before signals are acquired. This is
retrospective held-out evaluation with local chronological training, not a
prospective deployment backtest: global design choices were informed by later
calendar experiments. There is no public preregistration or actual FCAS acceptance.

## Question and estimands

Does a forecast of inventory-dependent continuation value improve a reserve
allocation decision beyond fixed market forecasts and the training-median
terminal mark? Separate context conditioning from inventory-curve shape with a
2x2 comparison, retaining simpler cash/constant-value controls and a joint-MPC
baseline. No hyperparameters or test winners are selected on these outcomes.

Each window uses 14 local fitting days, seven days of causal context and seven
held-out test days. The price/solar forecaster is the same alpha=100 ridge and
six-hour horizon used previously. All learning targets and scalers remain inside
local fitting data. Forecasts are shared across methods. All policies replan from
realized SOC; identical conditional energy planners need not produce identical
commands after different reserve deliveries.

## Value targets and predictor

At training origin t, compute energy-only continuation optima for each initial
energy 0,1,...,20 MWh using actual prices/solar from t+1 through t+72 and the common
training-median terminal mark. Every target ends strictly before fitting row 4032.
The existing solver reports return minus initial marked inventory; **add v*E back**
before centering the curve at its value for 10 MWh. Otherwise one would learn the
wrong marginal energy value. Targets subtract a common passive-solar baseline,
which disappears from within-origin inventory differences.

Fit a multi-output ridge (alpha=100) to those centered curves using the existing
causal standardized lag/clock features. Piecewise-linear interpolation over SOC
is used without an imposed monotonicity/concavity projection. The baseline mean
curve averages training targets without conditioning on features. Context/mean
linear controls use the secant between 9 and 11 MWh of their respective curves.
They share the same labels and grid, so contextual conditioning and nonlinear
inventory shape have explicit controls. Perfect-information training labels are
not an inference-time oracle or the actual full-horizon continuation value.

## Policy and exact reserve filter

For each first step, solve the common **energy-only** MPC with the unchanged
linear terminal mark. Hold its charge/discharge/curtailment-fraction command fixed
while choosing reserve. Existing execution may increase curtailment to protect
peak export; this extra current cost is included in the filter's forecast cash.

Known engineering activation probability pi=1/96 models a full five-minute call
or zero. For a candidate r, expected incremental return over r=0 is

    cash_no_call(r) - cash_no_call(0)
    + pi * [cash_full_call(r) - cash_no_call(r)]
    + pi * [V(E_nominal-r*dt/eta_discharge) - V(E_nominal)].

Current cash includes capacity, activation energy, wear and extra curtailment
exactly once. V is a next-interval continuation prediction conditioned on current
information, not a separately added terminal payment in realized accounting.

Power/mode and full-call energy guards restrict r. With piecewise-linear V and
curtailment, the optimum lies among 0, r_max, a connection-curtailment breakpoint,
and the SOC-grid crossing breakpoints. Evaluate them exactly; deterministic ties
prefer smaller reserve. This is a first-action reserve filter, not a new joint
multi-stage bidding optimizer. Energy-first and joint-MPC baselines are both shown.

Methods: energy-only; original joint nominal; capacity-only (pi=0); delivery-cash
(pi known, V=0); fixed mark; mean linear; mean curve; contextual linear; contextual
curve. The last four create the context x inventory-shape comparison. The primary
contrasts are contextual curve minus mean curve, contextual linear and fixed mark.
All other comparisons remain available and are not discarded for unfavorable signs.

## Activation paths and counts

Generate three IID request paths per block from the prespecified seeds. They are
synthetic engineering paths, independent of price/time; pi is a declared model
parameter, **not learned from real FCAS activation**. All methods see the same
realized requests and may use pi, never the future requests. A none condition uses
zero actual calls while retaining the same planning assumptions. Capacity-only
and joint nominal intentionally use zero-activation planning.

Nine methods x four cases x two blocks gives 72 logical cells. Energy-only has
zero delivered reserve, so three activated outcomes per block reuse its none
physical/cash trajectory explicitly; request columns are not asserted identical.
There are 66 actual controller trajectories / 133,056 actual intervals. Seed paths
are repeated engineering realizations on the same prices, not independent market
weeks. Report every cell, path, daily value, reserve exposure and paired contrast.

## Numerical cache and audits

Cache only exact inputs: origin, SOC encoded by float.hex, reserve limit, with
common frozen forecasts/terminal/battery. Every query records its source solve
and cache status. Do not round states or reuse approximate policies. Caching
saves duplicate optimization calls, not controller executions. Record original
primal/dual certificates for every unique solve, teacher and fixed probe.

Before execution: filter limiting-case/dense-grid tests, value-target restoration,
common baseline equivalence, input validity, exposure inventory and source hashes.
After execution: independent physical/cash reconstruction, curve predictions,
query/state identity, source certificates, exact piecewise filter optimum and
factorial arithmetic. At 24 fixed complete-horizon test origins per block, create
held-out energy-value teacher curves only **after controller outcomes**; report
value-prediction error without refitting or selecting. Any implementation/data
failure is retained; never change dates or tune to improve test value.

## Scope

Continuation teachers cover energy/solar over six hours, not true infinite-horizon
or activation-aware values. Learned value can be inaccurate; no generic guarantee
of improvement, economic calibration or shape is made. Raw solar is observed
NYNGAN1 output scaled to a hypothetical co-located plant, not unconstrained
availability. Reserve acceptance, ideal response and full-interval guards remain
model assumptions. No clearing, registration, emissions, commercial profit or
statistical significance claim follows. Preserve all prior results and selectors.
