# Code structure

## Top level

```text
src/solar_bidding/      core library: model, bids, CVaR, forecasting, RL environments
scripts/                experiment drivers, analyses, exports and document builders
tests/                  unit, artifact, inverse and website tests
reports/                audited results and experiment-specific READMEs
docs/                   mathematics, structure, reproducibility, experiment index
data/                   tracked manifests and small inputs; large raw data ignored
website/                one-page interactive site and generated data bundles
deliverables/           final poster, public website copy, report, slides and evidence
```

## Core library

| Module | Role |
|---|---|
| `src/solar_bidding/model.py` | Battery, dispatch, reward and interval accounting |
| `src/solar_bidding/scenario_lp.py` | Scenario mean-CVaR bid LP and hypograph continuation |
| `src/solar_bidding/bdu_bidding.py` | Price-band bid clearing |
| `src/solar_bidding/fcas.py` | Joint energy/reserve execution and activation accounting |
| `src/solar_bidding/baseline_bids.py` | Fixed threshold and hand-value bid builders |
| `src/solar_bidding/adaptive_reserve.py` | Adaptive reserve controllers |
| `src/solar_bidding/dab_net.py`, `dab_net_v2.py` | Learned concave value critics |
| `src/solar_bidding/decision_learning.py` | Decision-focused / SPO+ components |
| `src/solar_bidding/forecast.py` | Price and solar forecasting |
| `src/solar_bidding/rl_env.py` | RL environment wrapper |
| `src/solar_bidding/scenario.py`, `stress.py` | Scenario generation and stress metrics |

## Experiment scripts

Scripts are grouped by research family. The most important final-stage files
are:

| Script | Purpose |
|---|---|
| `scripts/v46_reserve_sweep.py` | V46 rule definition and reserve sweep |
| `scripts/v47_boundary.py` | Corrected boundary, boundary-local equivalence, slopes |
| `scripts/v47_matched_state.py` | Matched-state LP audit |
| `scripts/v47_scalar_challenge.py` | Fine constant-reserve challenge |
| `scripts/v49_equivalence.py` | Effective-constraint equivalence |
| `scripts/v49_spike_decompose.py` | Delayed-spike interval decomposition |
| `scripts/v49_advantage.py` | Counterfactual long-term advantage scan |
| `scripts/v49_representability.py` | Reduced inverse test |
| `scripts/v49_representability_full.py` | Single-state full KKT + corrected forward check |
| `scripts/v49_representability_joint.py` | Controlled joint three-state test |
| `scripts/v49_representability_joint_robust.py` | Multi-initialization robustness |
| `scripts/v49_inverse_common.py` | CVaR subdifferential membership, projection, hyperplane reconstruction |

Older experiment families have their own drivers (`v21_*`, `v22_*`, `v25_*`,
`v33_*`–`v45_*`) and reports under `reports/`. The experiment index maps them.

## Export and presentation scripts

| Script | Output |
|---|---|
| `scripts/export_v49_website.py` | `website/v49_data.json` (replay, bids, 14-event atlas, inverse lab, full counterfactuals) |
| `scripts/export_v21_learning.py` | `website/v21_learning.json` (learned critic vs hand value, five seeds) |
| `scripts/export_v49_downloads.py` | `website/downloads/v49_events14.csv`, verification JSON, provenance JSON |
| `scripts/build_presentation.py` | Builds `website/dist/` |
| `scripts/final_assets.py` | Report figures |
| `scripts/final_report_build.py` | 16-page report PDF via Chrome |
| `scripts/final_deck.py` | 15-slide deck |
| `scripts/poster_assets.py` | Poster figures and QR |
| `scripts/build_v49_poster.py` | A1 poster PDF |
| `scripts/v27_manifest.py` | Provenance manifest |
| `scripts/verify_manifest.py` | Manifest verification |

## Tests

The full local suite is `pytest -q`. It covers:

- model and dispatch accounting;
- scenario LP and bid clearing;
- KKT and inverse certificates;
- V46/V47/V49 economic and boundary results;
- website data accounting, counterfactual endpoints, 14-event aggregates,
  learning trajectories and UI controls;
- final report, deck and poster artifacts.

Data-free tests include `tests/test_v49_website.py`, `tests/test_final.py`,
`tests/test_v49.py` and the core synthetic LP/model tests. Tests that load
V27 event CSVs require the data layout described in `data/README.md`.

## Reports and artifacts

- `reports/v46/` — reserve sweep and audit.
- `reports/v47/` — corrected boundary, matched states, constant challenge.
- `reports/v48/` — frozen prospective protocol, provenance only.
- `reports/v49/` — equivalence, spike decomposition, advantage,
  representability and the V49.3.2 audit.
- `reports/final/` — report, deck, poster and reproducible figures.
- `reports/v27/v27_manifest.json` — provenance hashes.

## Website and deliverables

`website/index.html` is the one-page research experience. `website/v49.css`
and `website/v49.js` implement the editorial layout and interactions.
`website/v49_data.json` and `website/v21_learning.json` are precomputed data;
the browser never solves an LP. `deliverables/` is the submission package.
