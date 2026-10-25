# Next bounded FCAS milestone: readiness contract

V2 keeps the original solar-plus-battery joint-market direction (Option A in the
review). The decision-focused experiment comes first; its energy-only results
must not be presented as validated energy-plus-reserve bidding.

The first extension should use one contingency service, with historical price
fields already available, while making enablement assumptions explicit.
Before claiming completion:

1. Read the period-appropriate AEMO MASS and BESS registration guide and record
   response, sustain, measurement and eligibility assumptions. A service name such
   as "6-second" must not be mistaken for its required energy-sustain duration.
2. Define commitment timing, accepted/enabled capacity, cancellation and delivery.
   A published service price does not establish that a hypothetical offer clears.
3. Start with a conservative offering regime that avoids ambiguous simultaneous
   charging/activation accounting. Define actual signed battery power first, then
   compute charge/discharge efficiency from that net physical operating mode.
4. Check connection headroom, reserve power, SOC deliverability and terminal reserve
   obligations. Include zero, partial and sustained activation tests; do not pay
   reserve income while ignoring energy withdrawn during an event.
5. Report energy cash, enabled-capacity income, activation energy/settlement and
   wear separately. Prevent double-counting activation energy or ignored commitments.
6. Compare A/B/C under exactly the same conditional enablement and activation traces.
   Label conditional price-taking allocation as such. It does not establish NEMDE
   clearing, registration approval or actual commercial returns.

The existing pilot's five-minute reserve-duration choice is an experimental
assumption, not verified compliance. It remains archived. New numerical durations
must be sourced and tested rather than inferred from that older code.

The deliverable is a limited, physically checked joint-market simulation and a
clear list of unresolved market mechanisms. It is not a production bidder or a
claim that the current project already meets actual FCAS participation requirements.

## Implementation status after this milestone

The [conditional energy + R6 study](../reports/fcas/README.md) now implements the
bounded physics/accounting part of this contract: locked enabled MW, reserve
power/grid/energy headroom, explicit activation energy and wear, causal A/B/C
comparison and independent verification. It uses an illustrative eligible-capacity
ceiling, idealized response and explicitly synthetic requests. This does not
complete the registration, measured-delivery or actual-enablement requirements
above. See the [protocol](fcas_protocol.md) and [paper agenda](paper/research_agenda.md)
for the remaining market-validation and research questions.
