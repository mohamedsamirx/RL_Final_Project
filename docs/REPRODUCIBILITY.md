# Reproducibility Guide

## Environment

- Python 3.11+ (verified locally on 3.13, PyTorch 2.8.0+cu128, SciPy 1.16.1 HiGHS LP/MILP, scikit-learn 1.8.0, NumPy, pandas, matplotlib)
- Optional document tools: Chrome, pdftoppm (`requirements-deliverables.txt`)

Install:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
```

---

## 1. Automated Verification Without Bulk Market Archives (Matches GitHub CI)

A clean clone includes all frozen verification tables (`reports/v50_coopt/`, `website/v50_coopt.json`, `website/downloads/`), unit/physics/limiting-case/future-mutation causality tests, website consistency checks, all 25 dataset manifests/quality schemas, and the frozen A1 poster PDF (Git blob `d9955d938b51fd46e628d81d393416d748c3ec8a`). Run the exact CI suite:

```bash
export PYTHONPATH=src:scripts:.
python3 scripts/reconstruct_coopt_data.py --check
pytest -q \
  tests/test_joint_coopt.py \
  tests/test_v49_website.py \
  tests/test_final.py \
  tests/test_v49.py \
  tests/test_scenario_lp.py \
  tests/test_model.py \
  tests/test_bdu_bidding.py

python3 scripts/verify_manifest.py
```

Running the full local **`535`-test suite** (`pytest -q`) additionally requires rebuilding the ignored `data/expanded/` AEMO CSVs as documented below.

---

## 2. Full Co-Optimization Study Reproduction (AEMO Archive → Results)

First reconstruct all 25 ignored `market.csv` files directly from their committed `manifest.json` + `quality.json` metadata (exact SHA-256 verified raw AEMO ZIPs and exact row counts/timestamps, including the `1,728`-row `november_fresh_2026` window and `2026-01-05T00:05` `sa1_test_2026_01_06` offset) via [`scripts/reconstruct_coopt_data.py`](../scripts/reconstruct_coopt_data.py), then run the main co-optimization study and controlled ablations (`multiprocessing` uses `spawn` to avoid CUDA fork deadlocks):

```bash
PYTHONPATH=src:scripts:. python3 scripts/reconstruct_coopt_data.py --run

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  python3 scripts/run_joint_coopt_study.py --run-full

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  python3 scripts/run_v50_ablations.py
```

Outputs written:
- `reports/v50_coopt/v50_coopt_summary.json` &amp; `reports/v50_coopt/v50_ablations.json`
- `website/v50_coopt.json`, `website/downloads/v50_coopt_events15.csv`, `website/downloads/v50_coopt_verification.json`

---

## 3. Rebuild Website Bundle (Preserving the Frozen Poster PDF)

> [!IMPORTANT]
> The presented A1 poster PDF (`reports/final/poster.pdf`, `deliverables/poster/poster.pdf`, `website/downloads/solar-storage-poster.pdf`, Git blob `d9955d938b51fd46e628d81d393416d748c3ec8a`) is **frozen as presented on December 3, 2026**. Do **not** overwrite it with `build_v49_poster.py` when refreshing website explanations.

Rebuild and preview the static website cleanly:

```bash
export PYTHONPATH=src:scripts:.
python3 scripts/export_v49_downloads.py
python3 scripts/build_presentation.py
rm -rf deliverables/website && cp -r website/dist deliverables/website
git hash-object reports/final/poster.pdf deliverables/poster/poster.pdf website/downloads/solar-storage-poster.pdf deliverables/website/downloads/solar-storage-poster.pdf
python -m http.server 8765 --bind 127.0.0.1 --directory deliverables/website
```

---

## Public Links

- **Research &amp; simulation repository (public):** https://github.com/mohamedsamirx/RL_Final_Project
- **Interactive project website (GitHub Pages):** https://mohamedsamirx.github.io/rl-final-project-site/
