# Reproducibility guide (V50 + V49.3.2)

## Environment

- Python 3.11+ (tested on 3.13, PyTorch 2.8.0+cu128, SciPy 1.16.1, scikit-learn 1.8.0)
- Core: NumPy, pandas, SciPy (HiGHS LP/MILP), scikit-learn, matplotlib
- Research: PyTorch
- Tests: pytest
- Document builds: Chrome, LibreOffice (`soffice`), python-pptx, reportlab, qrcode, pdftoppm

Install:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
python -m pip install -r requirements-deliverables.txt
```

## Tests

Full local suite (524 existing V49 tests + V50 joint co-optimization, physics, limiting-case, and causality tests):

```bash
PYTHONPATH=src:scripts:. pytest -q
```

Data-free checks on a clean clone without external archive files:

```bash
PYTHONPATH=src:scripts:. pytest -q \
  tests/test_joint_coopt.py \
  tests/test_v49_website.py \
  tests/test_final.py \
  tests/test_v49.py \
  tests/test_scenario_lp.py \
  tests/test_model.py
```

Verify the V49 provenance manifest:

```bash
PYTHONPATH=src:scripts:. python scripts/verify_manifest.py
```

## Reproduce V50 Joint Solar + Battery + 4-FCAS Co-Optimization Study

Reads pre-Feb 2025 training data (`data/expanded/v26_train_pre_feb_2025/market.csv`, 44,064 intervals), solves exact backward DP & Stationary Diurnal SDP, trains 3-seed Residual Concave Neural-ADP (`42, 43, 44`) and Multi-Horizon GBDT Dynamics Forecaster, and evaluates all controllers and ablations across 15 strictly unseen weeks (7 NSW1 chronological + 8 SA1 cross-region):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  python3 scripts/run_joint_coopt_study.py --run-full
```

(Uses `multiprocessing.get_context("spawn")` to avoid CUDA/fork deadlocks.)

Generated V50 artifacts:
- `reports/v50_coopt/v50_coopt_summary.json` & `v50_coopt_events15.csv`
- `website/v50_coopt.json`
- `website/downloads/v50_coopt_events15.csv` & `website/downloads/v50_coopt_verification.json`
- `reports/final/figures/v50_{controller_ladder,value_stacking,trajectory_dispatch}.{svg,png}`

## Rebuild the website, report, deck and A1 poster

```bash
export PYTHONPATH=src:scripts:.

python scripts/export_v49_downloads.py
python scripts/build_presentation.py
python scripts/final_report_build.py
python scripts/final_deck.py
soffice --headless --convert-to pdf --outdir reports/final reports/final/presentation.pptx

V49_SITE_URL='https://mohamedsamirx.github.io/rl-final-project-site/' \
  python scripts/build_v49_poster.py
```

Mirror built static site (`website/dist/`) to `deliverables/website/` and serve locally over HTTP:

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory deliverables/website
```

## Public Repositories

- **Public interactive website:** https://mohamedsamirx.github.io/rl-final-project-site/
- **Public static site source:** https://github.com/mohamedsamirx/rl-final-project-site
- **Public research & simulation code:** https://github.com/mohamedsamirx/RL_Final_Project
