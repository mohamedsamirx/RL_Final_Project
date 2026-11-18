# Interactive research presentation

The homepage is the final V49.3.2 interactive research experience: an exact
reserve-boundary lab, a three-policy saved-trajectory replay, a matched-state
counterfactual fork, and the corrected representability evidence. The earlier
V21–V25 forecast, reserve-selector and dynamics source pages remain in the
repository as unlinked provenance; there is no website archive page. The site is static: no controller
fitting, policy recomputation, accounts, database or market submission occurs
in its interface. Browser controls select actual saved runs.

Public submission site, no login required:
**https://mohamedsamirx.github.io/rl-final-project-site/**

It is published from the separate public repository
`mohamedsamirx/rl-final-project-site`, which contains only the built
`website/dist/` output plus `.nojekyll`. The older
`solar-battery-research-samir.starrymacaw7.chatgpt.site` deployment remains
owner-private and is not used for the poster QR.

## Rebuild and preview

From the repository root, with the existing Python environment:

```bash
python -m pip install -r website/requirements.txt
python scripts/export_v49_website.py
python scripts/export_v21_learning.py
python scripts/export_v49_downloads.py
python scripts/final_report_build.py
python scripts/final_deck.py
soffice --headless --convert-to pdf --outdir reports/final reports/final/presentation.pptx
python scripts/poster_assets.py
python scripts/build_v49_poster.py
python scripts/build_reserve_selector_data.py
python scripts/build_v21_dynamics.py
python scripts/build_presentation.py
python scripts/verify_presentation.py
node --check website/app.js
node --check website/v49.js
python -m http.server 8765 --bind 127.0.0.1 --directory website/dist
```

Open http://127.0.0.1:8765. Opening `index.html` directly as a file will not load
JSON through browser fetch. No JavaScript dependencies or external font/network
requests are required. The site works without internet once served locally.

`dist/` is generated and ignored. Its 24 lazy-loaded replay JSON files contain
all 72,576 five-minute rows, with original numeric precision for the selected
signals. `scripts/verify_presentation.py` independently compares every exported
value and timestamp with the source CSVs and verifies source SHA256 hashes.
`data_manifest.json` records all scientific inputs. The full-precision source
CSVs and independent scientific audits remain authoritative.

## V49 interactive research experience

The homepage contains eight verified research surfaces, organized as a five-part
narrative (problem → what we built → experiments → findings → next steps):

- **Learning experiments.** Verified V21/V22 results for learned critics,
  decision-focused selection and CEM, including the regime-dependent seed
  comparison and a learned-critic versus hand-value full-trajectory lab.
- **Boundary Lab.** Sliders for stored energy and release slope update the exact
  effective allowance and maximum protected-band offer.
- **Bidding microscope.** Actual precomputed LP discharge offers by price band
  for scalar `R = 16`, tuned `R = 15.80`, and V46, with cleared quantities and
  reserve duals.
- **Saved-trajectory replay.** Three reused V27 events, seven days each. The
  cumulative chart is terminal-adjusted net value; timestamps are fixed NEM
  UTC+10 and never converted by the browser.
- **Empirical atlas.** All 14 paired events against both scalar baselines,
  with selection/complement grouping and operating, terminal, net, spike and
  cycle decomposition.
- **Counterfactual fork.** February 2024 `t = 443` and `t = 516`, exported to
  the end of the event. The cumulative endpoint includes the terminal mark and
  reconciles with −584.50 / +833.91 AUD. A 24 h ↔ full-event toggle is provided.
- **Inverse-optimization lab.** Event and slope-cap selection, converged vs
  unresolved joint certificates, reduced/full status, and the reduced-model
  CVaR certificate.
- **Research ledger.** Hypothesis → method → outcome for the research families.
- **Primary downloads.** Poster and research code; slides, V49 CSV/JSON,
  public site source code and provenance live in an expandable reproducibility
  panel.

`scripts/export_v49_website.py` regenerates `website/v49_data.json` (schema 2)
from the simulator and reports, including `experiment`, `bids`, `inverse` and
full-horizon `counterfactuals`. The browser reads precomputed arrays; it never
runs the LP. `tests/test_v49_website.py` verifies accounting, counterfactual
endpoint reconciliation, all-14 aggregates, bid-grid provenance, certificate
qualification, timezone handling, and required controls.

The homepage links the V49 A1 poster, public site source code and research
code, plus the dedicated `v49_events14.csv`, `v49_verification.json` and
`v49_provenance.json`. The report and archive are deliberately not linked from
the homepage. The public GitHub Pages site is live and was tested in a clean
browser session at desktop and mobile widths.

## Presentation behavior

- The result controls cover both periods, all three reserve conditions, absolute
  operating value and matched enabled-minus-disabled effects. Exact values stay
  available in the adjacent table and downloadable CSVs.
- Dispatch controls select period, controller, condition and operating day.
  Playback and keyboard-accessible scrubbing follow the saved trajectory.
- A day is 288 interval-ending observations, 00:05 through next-day 00:00 in
  fixed NEM UTC+10. There is no browser-local timezone conversion.
- Mobile charts scroll horizontally to preserve legible labels; numeric
  readouts and result tables remain available. Animation is user initiated.
- C's initialization equals A and is disclosed as an alias. No extra independent
  run or trained-SPO+ gain is invented. Stress activation is explicitly synthetic.

## Final course report and deck

The main navigation and the Evidence downloads row link the final deliverables:

- `downloads/final_report.pdf` — 16-page final course report (V49.3.2). The
  Markdown source is `reports/final/final_report.md`.
- `downloads/presentation.pdf` — 15-slide rendered deck. The editable
  `reports/final/presentation.pptx` carries speaker notes on every slide.
- `downloads/solar-storage-poster.pdf` — A1 landscape V49 poster, generated
  by `scripts/build_v49_poster.py`.

Both PDFs are tracked in `website/downloads/`. `scripts/build_presentation.py`
copies every `website/downloads/*.pdf` into `dist/downloads/` alongside the CSV
and audit downloads; `website/dist/` remains generated and ignored. The eight
V26 figures in `website/assets/v26/` are tracked source and are copied with the
rest of `assets/` by the same build.

## V21 reserve selector

`dynamics.html` is a separate static page linked from the main navigation. It
presents the controlled-system boundary, state/action/transition/reward model,
an interactive learned value/shadow-price explorer with a SOC slider, an
interactive October phase portrait with an interval slider, and a browser
value-iteration lab with discount, wear and high-price controls. Its figures are generated by
`scripts/build_v21_dynamics.py` and live in `website/assets/v21_dynamics/`.

`theory.html` contains the reserve–learning substitution theorem, proof sketch,
KKT interpretation, empirical figure, the V25 full-LP dual section, and the
V25.3 dual-calibrated shield section. V25 figures are generated by
`scripts/v25_dual_study.py` and `scripts/report_v25.py` and live in
`website/assets/v25_chronological/`. V25.3 figures are generated by
`scripts/v25_3_dc_analysis.py` and `scripts/report_v25_3.py` and live in
`website/assets/v25_3/`. The V25 page states the mixed result explicitly: the
strict chronological retest does not reproduce V24's dominance claim, and the
prior V24 curve's advantage is consistent with validation exposure on January
2026. The V25.3 section adds the severe-validation result: the hand continuous
ladder earns +1,567 AUD per event over the tuned scalar (exact p = 0.008;
18-controller Holm p = 0.133), the multi-seed critics still select the mild
ladder and lose 1,637 AUD per event, and the dual-calibrated feedback is
operationally inert (25 of 2,304 scheduled updates, 1.09%, move the ladder).

`reserve_selector.html` is a separate static page linked from the main navigation.
It loads `reserve_data.json`: 10,080 precomputed rows covering five reserve levels
(0, 2, 4, 6 and 8 MWh) across the 2,016 five-minute intervals of the October 2026
stress window. The five buttons switch the saved trajectory; the page draws price,
stored energy and battery discharge, and reports October uplift, spike capture,
June uplift, calm cost, five-window mean, worst window, pre-spike SOC and missed
spike intervals.

The October trajectories are generated from
`reports/v19_stress_dfl/checkpoints/qp_grid6_seed_42.pt`. June, calm and
five-window context uses the V20 fixed-reserve summary. The page does not run a
policy, solve a bid or claim that the conditional guarantee creates spike revenue.
Regenerate the data with `python scripts/build_reserve_selector_data.py`; the
presentation build copies both the page and JSON into `dist/`.

The guarantee text and the V21 attribution findings are in
`reports/v21_attribution/README.md` and `docs/v21_reserve_guarantee.md` in the
repository. The reserve-level learning sweep is in
`reports/v21_reserve_sweep/README.md`; the V22 shield, V23 opportunity study and
V24 continuous-shield/independent-event study are linked from the dynamics page
and live in `reports/v22_pcis/`, `reports/v23_reserve_opportunity/` and
`reports/v24_continuous_pcis/`.

## Poster

`reports/final/poster.pdf` is the final V49 **A1 landscape** poster,
841 × 594 mm, with a system diagram, four evidence figures, conclusion-oriented
captions, and a QR code to the interactive site. The build is
`python scripts/poster_assets.py` followed by `python scripts/build_v49_poster.py`;
it is copied to `website/downloads/solar-storage-poster.pdf`. The earlier V21
poster builder remains in `scripts/build_poster.py` for provenance only.

## Publication

The public submission is GitHub Pages:

`https://mohamedsamirx.github.io/rl-final-project-site/`

The public repository `mohamedsamirx/rl-final-project-site` contains only the
built `dist/` output plus `.nojekyll`. To update it after rebuilding:

```bash
rm -rf /tmp/rl-final-project-site
mkdir -p /tmp/rl-final-project-site
cp -a website/dist/. /tmp/rl-final-project-site/
touch /tmp/rl-final-project-site/.nojekyll
cd /tmp/rl-final-project-site
git init -b main
git add .
git commit -m "V49 site update"
git remote add origin https://github.com/mohamedsamirx/rl-final-project-site.git
git push --force origin main
```

GitHub Pages rebuilds automatically. The poster QR is regenerated from
`V49_SITE_URL=https://mohamedsamirx.github.io/rl-final-project-site/` before
building the poster.

`.openai/hosting.json` and `reports/presentation/deployment.json` preserve the
older owner-private ChatGPT Sites deployment. That URL returns 401 and is not
used for the poster or course reviewers.
