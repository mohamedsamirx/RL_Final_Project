# Website and poster verification — 25 October 2026

This milestone communicates existing scientific results. It adds no new
optimization experiment, selection procedure or claim about generalization.

## Checks completed

- `scripts/verify_presentation.py`: 24 exported replays, 72,576 intervals; every
  exported numeric value/timestamp equals its source CSV; all input hashes match;
  288-interval day boundaries and the copied poster bytes verified.
- Firefox browser: all 24 controller/period/case selections loaded; four signal
  charts and eight selected-interval readouts displayed in each case; final daily
  cursor matched the saved next-day midnight timestamp.
- All 12 result-control combinations matched the exact rounded CSV values.
- Keyboard ArrowRight advanced the scrubber from 0 to 1; play advanced it and
  pause stopped it. All local download links returned successful responses.
- Desktop 1440 × 1000 and mobile 390 × 844: no document-wide horizontal overflow.
  Mobile chart panels intentionally scroll horizontally. Representative rendered
  screenshots are `desktop.png` and `mobile.png`.
- Browser console: no errors or warnings in the checked session.
- JavaScript syntax check passed. Existing Python suite: **59 passed**.
- Poster: rendered and visually inspected; single A1 landscape page, native text
  and vector data graphics; no clipping or overlap seen in the rendered page.

## Scientific boundaries retained

The two periods have different lengths and no new extreme price spikes. The
site states modeled reserve eligibility/enablement, synthetic activation, observed
solar, terminal marking and excluded costs. C is an explicit A alias. Complete
pipelines are compared; A/B does not isolate uncertainty information alone.
Neither commercial profit, actual market clearing/registration, statistical
significance, general superiority nor emissions reduction is established.

## Presentation limitations

Browser checks cover Firefox at two sizes, not every device or assistive
technology. Keyboard controls, labels, table fallback, reduced-motion styling
and exact-value readouts are implemented, but no formal accessibility certification
is claimed. A1 size and author name follow the current project identity and an
ordinary research-poster format; verify any final course template before submission.
The private Site requires a deliberate audience change before public review.

## Self-evaluation

Using the `ecc:agent-self-evaluation` skill, the presentation scores 4/5 on each
axis (overall 4.0): accuracy is supported by a complete export comparison, but
copy still deserves human scientific review; completeness covers site/poster but
not course submission; clarity uses one narrative but retains technical terms;
actionability includes downloadable PDF and reproducible sources but private
sharing needs a later audience decision; conciseness is balanced against the
assumptions readers need. Highest-value improvements are course-template review,
public-sharing choice and a broader device/accessibility review. The user should
assess these as reviewable deliverables, not an independently validated paper.
