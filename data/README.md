# Data Layout, Acquisition & Reconstruction

The repository tracks small manifests and metadata while gitignoring raw AEMO ZIPs and processed `market.csv` files (`data/raw/`, `data/processed/`, `data/expanded/*/market.csv`, `data/mechanism/`) so the Git history stays lightweight without redistributing bulk AEMO MMSDM archives.

---

## 1. Exact Reconstruction of All 25 Joint Co-Opt Datasets (`reconstruct_coopt_data.py`)

Running `scripts/run_joint_coopt_study.py --run-full` and `scripts/run_v50_ablations.py` uses the 25 `market.csv` windows summarized below (each containing 5-minute NEM `timestamp`, `RRP`, `RAISE6SECRRP`, `LOWER6SECRRP`, `RAISEREGRRP`, `LOWERREGRRP`, and `solar_mw = SCADAVALUE.clip(0) * 20 / 102`).

Every dataset already carries a committed `manifest.json` (archived AEMO URLs + SHA-256 digests) and `quality.json` (exact `rows`, `first`, `last`, `region`, `duid`). Because `november_fresh_2026` spans 6 days (`288` warmup + `1,440` eval = `1,728` rows, unlike 7-day `v29_build_daily_window.py`), `sa1_test_2026_01_06` uses exact 5-minute start `eval_start = 2026-01-05T00:05`, and `download_expanded.py` targets `configs/expanded.json` rather than `v27_events/`, use [`scripts/reconstruct_coopt_data.py`](../scripts/reconstruct_coopt_data.py) directly:

```bash
export PYTHONPATH=src:scripts:.

# Offline metadata & checksum-schema verification (also runs in GitHub Actions CI):
python3 scripts/reconstruct_coopt_data.py --check

# Full reconstruction on a fresh clone (downloads missing public AEMO ZIPs,
# verifies every SHA-256 digest against manifest.json, and writes exact market.csv spans):
python3 scripts/reconstruct_coopt_data.py --run
```

| Dataset Group | Purpose | Region &amp; Solar DUID | Exact `first` .. `last` (UTC+10) | Rows (Warmup + Eval) | Source &amp; Path Pattern |
|---|---|---|---|---:|---|
| **NSW1 Initial Training** | SDP, DP targets, $V_\phi$ &amp; HistGBDT fit | `NSW1` · `NYNGAN1` | `2024-09-01 00:05` – `2025-02-01 00:00` | `44,064` | Monthly MMSDM · `data/expanded/v26_train_pre_feb_2025/market.csv` |
| **NSW1 Reused 2025 Events** (`×6`) | Chronological NSW1 holdout | `NSW1` · `NYNGAN1` | `2025-02-03 00:05` – `2025-10-16 00:00` | `2,304` (`288+2,016`) | Monthly MMSDM · `data/expanded/v27_events/v27_val_2025_{02_short,03_cluster,04_short,05_long,06_long_highopp,10_single20k}/market.csv` |
| **NSW1 Fresh Nov 2026** (`×1`) | Prospective 5-day holdout | `NSW1` · `NYNGAN1` | `2026-11-01 00:05` – `2026-11-07 00:00` | `1,728` (`288+1,440`) | Daily NEMWEB · `data/expanded/november_fresh_2026/market.csv` |
| **SA1 Pre-2026 Adaptation** (`×9`) | Regional retraining (`run_v50_ablations.py`) | `SA1` · `CLARESF1` | `2024-02-19 00:05` – `2025-06-30 00:00` | `2,304` (`288+2,016`) | Monthly MMSDM · `data/expanded/sa1_val_{2024_02_21,2024_07_28,2024_08_05,2024_08_06,2024_09_23,2025_02_12,2025_04_calm,2025_06_12,2025_06_26}/market.csv` |
| **SA1 2026 Held-Out** (`×8`) | Cross-region evaluation | `SA1` · `CLARESF1` | `2026-01-04 00:05` – `2026-07-14 00:00` | `2,304` (`288+2,016`) | Daily NEMWEB · `data/expanded/sa1_test_2026_{01_06,01_18,01_26,02_07,03_calm,05_calm,06_22,07_08}/market.csv` |

*(Note: Individual `manifest.json` and `quality.json` files inside each folder store the exact per-window URLs, ZIP SHA-256 digests, and `eval_start` timestamps such as `2026-01-05T00:05` for `sa1_test_2026_01_06`. See [`data/expanded/v27_events/README.md`](expanded/v27_events/README.md) for the earlier 14-event NSW1 catalog used by the standalone 5 MW reserve-boundary study.)*

---

## 2. Automated Tests (CI vs. Full Local Suite)

- **Data-free CI suite (runs on GitHub Actions without bulk `market.csv` archives):**
  ```bash
  PYTHONPATH=src:scripts:. pytest -q \
    tests/test_joint_coopt.py \
    tests/test_v49_website.py \
    tests/test_final.py \
    tests/test_v49.py \
    tests/test_scenario_lp.py \
    tests/test_model.py \
    tests/test_bdu_bidding.py
  ```
- **Full local test suite (`535` tests, requires the reconstructed `data/expanded/` CSVs above):**
  ```bash
  PYTHONPATH=src:scripts:. pytest -q
  ```

## Reproducibility Discipline

- Do not synthesize evaluation windows from mismatched dates or mix post-2025 intervals into pre-Feb 2025 NSW1 training.
- Record source hashes in the provenance manifest (`scripts/verify_manifest.py`).
- Never commit credentials, local scratch notes, or raw third-party AEMO archives.
