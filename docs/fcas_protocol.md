# Frozen conditional energy + R6 protocol

Numerical configuration: `configs/fcas.json`. The runner hashes configuration,
all numerical modules, itself and both exact processed market CSVs. Changing any
of these requires archiving the run; cached weights and trajectories cannot be
silently reused. Hyperparameters and calendar selection are specified before any
new controller test is evaluated. Downloaded values are consolidated event-time
observations, with no claim to reconstruct publication vintages.

## Data and chronology

| Block | Training | Error calibration | Selection validation | Controller evaluation |
|---|---|---|---|---|
| `october_fcas_fresh` | Sep 3–16, 2025 | Sep 17–23 | Sep 24–30 | Oct 1–14 |
| `november_dfl_stress` | Oct 28–Nov 10, 2025 | Nov 11–17 | Nov 18–24, not used to reselect | Nov 25–Dec 1 |

All days are 288 five-minute intervals in NEM UTC+10, represented by their interval
end timestamp. The first test block has not appeared in prior controller tests.
The November block has already been inspected by earlier work and is a regression
replay. Its market values must not be presented as pristine new generalization.
Only the first block's validation chooses settings globally. The November model
is trained locally on its own training days, using those frozen settings.

Inputs: previous RRP, RAISE6SECRRP and solar observations at the existing five lags,
plus clock/day features. No current realized prices, current realized solar or
activation request enters an online action. Evaluation uses actual interval prices
and solar, after the action is fixed. Solar is NYNGAN1 SCADA scaled from 102 MW to
20 MW, which is observed production rather than unconstrained availability.

## Conditional market model

Only one raise contingency capacity product is modeled. The optimizer's reserve
variable is **assumed accepted and enabled MW**, not an offer that is proven to
clear. Illustrative eligible capacity is capped at 4 MW. We have not certified
that the notional plant can register this amount. The scalar is an experimental
asset parameter, not an inference from nameplate or a statement about an actual
Nyngan battery. The solar/battery co-location itself is hypothetical.

At each five-minute boundary, energy charge/discharge, solar curtailment fraction
and enabled reserve are chosen jointly. Reserve may be offered only while idle
or discharging. This conservative restriction avoids changing signed battery
operating mode during response; real batteries may have additional capabilities.
The enabled quantity is locked for the interval. There is no within-interval
cancellation to evade an event. Capacity income is paid whether or not activation
occurs; activation energy reduces actual SOC and earns interval energy cash once.
No separate European-style activation price is invented.

For charge c, discharge d, reserve r, solar s, curtail fraction f and interval dt:

    E_nominal_next = E + eta_charge*c*dt - d*dt/eta_discharge
    d+r <= power_limit
    s*(1-f)+d-c+r <= connection_limit
    E_nominal_next >= r*dt/eta_discharge

Scenario grid constraints cover every issued solar path. Actual solar can increase
curtailment to retain peak connection headroom. No enabled reserve is silently
projected downward. An infeasible commitment raises an error and prevents a
completed-run claim. For realized time-average request a in [0,1]:

    activation_energy = r*a*dt
    E_actual_next = E_nominal_next - activation_energy/eta_discharge
    cash = p*(base_export*dt + activation_energy) + q*r*dt
           - wear*((c+d)*dt + activation_energy)

The full-interval SOC guard deliberately covers any request up to 300 seconds.
It is a conservative modeling envelope, not a claim that R6 has a mandatory
five-minute sustain duration. Nominal future plans assume zero activation; every
realized interval replans from actual energy. This is not a multi-event robust
plan without feedback, and no actual fast-response waveform compliance is proven.
Within the restricted discharge mode, integrating any bounded response with the
same mean gives the same energy, cash and wear; peak constraints use full r.

## Activation cases and exposure

`none`: no activation, useful for checking capacity-only accounting.

`synthetic_stress`: every day, full-interval requests at timestamps 12:00, 12:05
and 12:10, plus a request at 18:00 that ramps from zero to full over six seconds
and holds through second 60. Its integral is 57 full-power-equivalent seconds.
There is no request after the committed interval, including the final test step.

These are shared **synthetic** requests chosen without using interval market prices; their fixed time of day can still correlate with daily market patterns. Their daily
frequency is an engineering stress design, not an estimate of contingency rates.
The scalar trace is integrated energy accounting, not an implementation of MASS
verification filters, reference ramps, hardware delay or a droop controller.
The public curated frequency archive was probed for feasibility, but no measured
historical activation claim is made. Controllers do not receive future requests.

## Controllers and selection

- `energy_only`: ridge point MPC with reserve upper bound zero; joint-market
  physics otherwise identical.
- `rule`: causal train-quantile energy rule (0.4/0.6, retained from V2); idle spare
  capacity is enabled subject to the same guard. It has no test tuning.
- `A_point`: ridge MSE forecasts for energy and R6 prices; point joint MPC.
- `B_scenario`: joint three-signal residual paths; family fixed/rolling/ECC chosen
  by September validation mean normalized empirical CRPS. Same causal maturity
  contract, eight scenarios, CVaR alpha 0.75 and weight 0.25 as V2. The risk penalty covers forecast price/solar paths, not a learned distribution of contingency requests.
- `C_joint_spo`: actual joint price-model weight training through the energy/R6
  MILP oracle, then point joint MPC. Five checkpoints (init plus epochs 1/3 at
  learning rates 0.1/1) compete by mean validation value across the two activation
  cases. If init wins, report failure to improve validation rather than claiming
  a trained-model gain.
- `D_value_ridge`: ridge alpha 1/100/10000 selected by the same validation-value
  criterion. Solar forecasts stay fixed at alpha 100 for A/C/D.

Global selections freeze before either test block. Equal weighting of the two validation activation cases is an experimental choice, not an estimated contingency probability. Local model fitting uses only
14 training days; complete six-hour training labels must end before calibration.
SPO+ uses 52 training origins at six-hour stride and rotating 2/10/18 MWh states,
with actual energy/R6 prices as **offline training labels**. Solar context is a
common training-only ridge forecast. Reflected auxiliary costs are unbounded;
online issued energy prices are bounded to [-1000,20300], R6 to [0,20300], solar
to [0,20]. This supports numerical comparability; administered-price intervals
are not reconstructed. One Adam seed and three epochs do not establish optimal
training or a universal statement about DFL.

The joint training oracle optimizes **nominal zero-activation** capacity value with
physical delivery guards. It is not activation-aware end-to-end training. Value
selection sees both validation activation cases; the surrogate gradient does not
differentiate through their entire feedback trajectories. No direct RL policy is
trained. A future paper must distinguish these objectives explicitly.

## Outcomes and interpretation

Primary engineering output: completed commitments with zero delivery shortfall,
correct cash/energy accounting and the decomposition of energy, capacity,
activation and degradation. Primary economic table: each method × activation
case × block, without combining the 14 fresh days and seven replay stress days
into a new-generalization total.

Report inventory-adjusted gross operating value at the common training-median
terminal mark; also show raw cash, incremental value over passive solar, worst
day, daily empirical CVaR, reserve MW-hours and activation MWh. Inventory continues
across days and starts at 10 MWh only once per block. No day is treated as an
independent replicated experiment for significance. No full-block joint oracle
upper bound is claimed in this bounded extension.

The experiment excludes NEMDE clearing, bid bands, trapeziums, ramped energy
reference trajectories, control dynamics, telemetry verification, registration,
network constraints, marginal losses, PFR/FPP incentives, recovery charges, capex
and detailed degradation. Gross conditional value is not commercial profit.
