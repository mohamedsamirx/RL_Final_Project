# October spike diagnosis

## Confirmed observations

On October 12, the learned controller was empty before **10 of 12**
intervals above AUD 1,000/MWh. Mean pre-action energy during those intervals was
0.139 MWh. It paid AUD
8,332.22 to charge during spike intervals. The rule
retained enough inventory to discharge at full power during all 12 spike intervals.
These are proximate observed mechanisms, not proof that one design change fixes them.

At 14:30 the actual energy price was AUD 23,107/MWh; the ridge battery had zero
energy. At 15:35 it requested 10 MW charging while the actual price was AUD
9,998.66/MWh. Decisions use lagged information: the controller does not know those
realized prices before choosing. See exact forecast curves and snapshots rather
than assuming it knowingly bought at a currently visible spike.

The previous-day controller paid AUD 44,161.18 in
gross battery charging costs during spike intervals. Yesterday's profile can be
particularly misleading during an exceptional event.

## Receding-horizon postponement is reproducible

At the original persistence controller's 14:30 state and flat joint forecast,
the original optimal plan starts with zero discharge. Forcing 10 MW immediate
discharge yields the **same primary plan value**: AUD
7,030.757096. The forced plan is feasible and
has value AUD 7,030.757096.
This is optimizer degeneracy and a controller tie-design weakness, not a physics
violation. Replanning can repeatedly defer an equally valued action.

The new comparator first solves the economic problem, then prefers earlier net
export within AUD 1e-6 of its optimum. Its primary plan value in this check is AUD
7,030.757095, with 10 MW initial discharge.
It uses no future realized prices. On the full original four-day joint replay it
earns AUD 16,338.87, versus the preserved original persistence
value AUD 16,211.28. **The tie rule alone does not rescue the spike result:** it
changes the entire preceding trajectory, not just the one inspected decision.

## Horizon and terminal sensitivity

The 3x3 October **validation-only** grid varies 1/2/6-hour horizons and planning
terminal multipliers 0.5/1/1.5. All candidates are scored with one inventory value,
estimated from training only. The best validation setting here is
1 hour(s), multiplier 1.5, with
AUD 30,461.22. A longer horizon is not uniformly better.
These exploratory October results are not used to choose settings for the new
seasonal test weeks. The January grid does that before any new test evaluation.

## Evidence

- [Prices, energy, actions and event cash](figures/spike_audit.png)
- [Issued forecasts versus realizations](figures/forecasts.png)
- [Validation sensitivity](figures/validation_sensitivity.png)
- [Exact decision snapshots](decision_snapshots.csv)
- [Inventory and spike accounting](spike_inventory.csv)
- [Equal-objective postponement check](postponement_check.json)
- [Tie-rule full replay](persistence_tie_metrics.json)

Preserved pilot outputs and source are under ../archive/pilot_v1. This diagnosis
is retrospective. No special spike override was tuned on this event and added to
the held-out controllers.
