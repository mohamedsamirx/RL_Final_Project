# When Does a Constraint Improve a Policy?

**Battery bidding through optimal control, inverse optimization, and long-term advantage.**

IFT6162 final project · Mohamed Samir · Mila / Université de Montréal

- **Public interactive site:** https://mohamedsamirx.github.io/rl-final-project-site/
- **Public site source:** https://github.com/mohamedsamirx/rl-final-project-site
- **Final A1 poster:** [`reports/final/poster.pdf`](reports/final/poster.pdf)
- **V49.3.2 audit:** [`reports/v49/v49_3_2_audit.md`](reports/v49/v49_3_2_audit.md)

> A constraint can change the feasible bid without changing the cleared
> action, and a locally profitable-looking discharge can destroy future value.
> This repository isolates those steps and tests when one common continuation
> value can represent an entire inventory-dependent policy.

## What the project studies

A 20 MWh / 5 MW battery bids price-contingent charge and discharge curves into
a scenario-based mean-CVaR electricity-market LP. A reserve row protects
inventory offered below AUD 5,000/MWh. The project asks four distinct
questions:

1. Does changing the reserve curve `R(E)` change the **feasible bid**?
2. Does the changed bid change the **cleared action**?
3. Does the cleared action improve **long-term value**?
4. Can **one common concave continuation value** represent the whole
   inventory-dependent policy?

## Headline results

| Result | Value |
|---|---:|
| Corrected effective boundary width | **0.4392067575 MWh** |
| V46 gain over scalar `R = 16` | **+147.218 AUD/event**, 14/14 |
| Share captured by tuned constant `R = 15.80` | **90.1%** |
| Residual V46 advantage over tuned constant | **+14.55 AUD/event**, 5/14 |
| Matched states / bid differences / cleared differences | **19,488 / 1,294 / 100** |
| Counterfactual advantages at `t=443` / `t=516` | **−584.50 / +833.91 AUD** |
| Spearman: local shadow vs realized advantage | **−0.098** |
| Joint full-model inverse certificates | **13/18 converged, 5 unresolved** |
| Robust joint audit | **49/63 converged, 14 unresolved, 0 representable** |
| Reduced CVaR certificate | finite **18.190476 AUD**; continuous **24.706516 AUD** |

The strongest economic statement is deliberately negative: the V46 rule beats
the coarse scalar, but a tuned constant explains most of the gain. The residual
feedback advantage is small, event-concentrated, and not statistically strong.

## What is in this repository

| Path | Purpose |
|---|---|
| `src/solar_bidding/` | Core simulator, bid LPs, CVaR, models and baselines |
| `scripts/` | Experiment drivers, analyses, exports and build scripts |
| `tests/` | 524 unit, artifact, inverse and website tests |
| `reports/` | Audited results, JSON/CSV evidence and experiment notes |
| `website/` | One-page interactive research site and data bundle |
| `deliverables/` | Final poster, public website copy, report, slides and evidence |
| `docs/` | Mathematics, code structure, reproducibility and experiment index |

Detailed documentation:

- [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md) — model, boundary theorem,
  CVaR/inverse formulation, claims and limitations
- [`docs/CODE_STRUCTURE.md`](docs/CODE_STRUCTURE.md) — module and script map
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — setup and commands
- [`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md) — V18–V49 research map
- [`data/README.md`](data/README.md) — data layout and acquisition
- [`docs/research_log.md`](docs/research_log.md) — original chronological log

## Quick start

Python 3.11+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
pytest -q
```

The full local suite requires the market CSV files under `data/expanded/`.
Data-free artifact tests run without them:

```bash
pytest -q tests/test_v49_website.py tests/test_final.py
```

For a V49 data and website rebuild:

```bash
export PYTHONPATH=src:scripts:.
python scripts/export_v49_website.py
python scripts/export_v21_learning.py
python scripts/export_v49_downloads.py
python scripts/build_presentation.py
python -m http.server 8765 --directory website/dist
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the full command
set, expected values and artifact descriptions.

## The interactive research site

The site is one page organized as a five-part narrative and includes:

- exact reserve-boundary lab;
- actual LP bid microscope;
- three-policy saved-trajectory replay;
- all-14-event paired comparison;
- full-horizon counterfactual laboratory;
- inverse-optimization lab;
- learned-critic versus hand-value trajectory comparison;
- research ledger and limitations.

The browser only reads precomputed arrays. It never solves an LP. Times are
fixed NEM UTC+10 and are not converted to the viewer's timezone.

## Scope and limitations

- The 14-event V27 panel is **reused**. The nine-event complement was excluded
  from parameter selection but is not a pristine holdout. No FWER claim is made.
- The market model is price-taking and idealized; it is a research simulator,
  not a production bidding system.
- The December 2026 prospective branch is frozen and pending. V48 is provenance
  only.
- The joint inverse result is a fixed-weight numerical certificate with
  disclosed unresolved runs, not a universal CVaR-subgradient theorem.
- Representability is not profitability. Local shadow prices do not rank
  long-term advantage.
- The research repository is private; course reviewers must be invited by the
  owner. See [`deliverables/evidence/CODE_ACCESS.md`](deliverables/evidence/CODE_ACCESS.md).

## Reproducibility

The final audited release is tagged `final-v2-public`. The provenance manifest
is `reports/v27/v27_manifest.json`. Key scripts are listed in
[`docs/CODE_STRUCTURE.md`](docs/CODE_STRUCTURE.md), and the mathematical
statements are collected in [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md).

## Contact

Mohamed Samir · IFT6162 Reinforcement Learning & Optimal Control · November 2026.
