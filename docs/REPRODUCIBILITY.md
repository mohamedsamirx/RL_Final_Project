# Reproducibility guide

## Environment

- Python 3.11+ (tested on 3.13)
- Core: NumPy, pandas, SciPy, scikit-learn, matplotlib
- Research: PyTorch
- Tests: pytest
- Document builds: Chrome, LibreOffice, python-pptx, reportlab, qrcode

Install:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
```

For the report/deck/poster builders:

```bash
python -m pip install -r requirements-deliverables.txt
```

## Tests

Full local suite, with the V27 market data present:

```bash
PYTHONPATH=src:scripts:. pytest -q
```

Expected on the final release: **523 passed**.

Data-free checks that work on a clean clone:

```bash
PYTHONPATH=src:scripts:. pytest -q \
  tests/test_v49_website.py \
  tests/test_final.py \
  tests/test_v49.py \
  tests/test_scenario_lp.py \
  tests/test_model.py
```

Verify the provenance manifest:

```bash
PYTHONPATH=src:scripts:. python scripts/verify_manifest.py
```

## Data

The V27 event CSVs are not stored in Git because the full raw market archive is
large. See [`data/README.md`](../data/README.md) for the layout and acquisition
scripts. The final V49 scripts expect:

```text
data/expanded/v27_events/<event>/market.csv
```

including the 14 events listed in `scripts/v25_common.py`.

## Rebuild the V49 evidence and website

```bash
export PYTHONPATH=src:scripts:.

python scripts/export_v49_website.py
python scripts/export_v21_learning.py
python scripts/export_v49_downloads.py
python scripts/build_presentation.py
```

Generated files:

- `website/v49_data.json` — replay, bid grid, 14-event atlas, inverse lab,
  full-horizon counterfactuals.
- `website/v21_learning.json` — learned critic vs hand value, five seeds.
- `website/downloads/v49_events14.csv`
- `website/downloads/v49_verification.json`
- `website/downloads/v49_provenance.json`
- `website/dist/` — static site (ignored by Git).

Serve the site:

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory website/dist
```

Open `http://127.0.0.1:8765/`.

## Rebuild the report, deck and poster

```bash
export PYTHONPATH=src:scripts:.

python scripts/final_assets.py
python scripts/final_report_build.py
python scripts/final_deck.py
soffice --headless --convert-to pdf --outdir reports/final reports/final/presentation.pptx

python scripts/poster_assets.py
V49_SITE_URL='https://mohamedsamirx.github.io/rl-final-project-site/' \
  python scripts/build_v49_poster.py
```

The report uses Chrome print-to-PDF. The poster uses Chrome and CSS
`@page size: 841mm 594mm`. The QR is generated from `V49_SITE_URL`; the
current public URL is:

`https://mohamedsamirx.github.io/rl-final-project-site/`

A4 poster proof:

```bash
pdfjam --paper a4paper --landscape --outfile /tmp/poster_a4.pdf reports/final/poster.pdf
pdftoppm -png -r 150 /tmp/poster_a4.pdf /tmp/poster_a4
```

## Rebuild the submission package

```bash
rm -rf deliverables/website
cp -r website/dist deliverables/website
cp reports/final/final_report.pdf deliverables/report/
cp reports/final/presentation.pdf reports/final/presentation.pptx deliverables/slides/
cp reports/final/poster.pdf deliverables/poster/
cp reports/v49/v49_3_2_audit.md deliverables/evidence/
cp reports/v27/v27_manifest.json deliverables/evidence/
```

## Key expected values

| Quantity | Expected |
|---|---:|
| Boundary width | `0.43920675745948756` MWh |
| V46 vs `R=16` | `+147.217599` AUD/event, 14/14 |
| V46 vs `R=15.80` | `+14.551896` AUD/event, 5/14 |
| Counterfactual `t=443` | `-584.502035` AUD |
| Counterfactual `t=516` | `+833.907463` AUD |
| Reduced inverse slacks | `17.577 / 10.223 / 6.558` AUD |
| Full single-state regret | `< 3e-8` AUD |
| Joint main | `13/18` converged, `5` unresolved |
| Joint robust | `49/63` converged, `14` unresolved |

## Reproduction discipline

- Do not reinterpret V48 as completed prospective evidence; it is frozen and
  pending.
- Do not present older experiment metrics as V49 evidence without the caveats in
  the experiment index.
- The joint inverse result is fixed-weight and numerical; it is not a universal
  CVaR-subgradient theorem.
