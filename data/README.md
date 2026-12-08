# Data Layout, Acquisition & Reconstruction

The repository tracks small manifests and metadata while gitignoring raw AEMO ZIPs and processed `market.csv` files (`data/raw/`, `data/processed/`, `data/expanded/*/market.csv`, `data/mechanism/`) so the Git history stays lightweight without redistributing bulk AEMO MMSDM archives.

---

## 1. Joint Solar + Battery + 4-FCAS Co-Optimization Data Pipeline

Running `scripts/run_joint_coopt_study.py --run-full` and `scripts/run_v50_ablations.py` requires the 25 `market.csv` windows listed below (each containing 5-minute NEM `timestamp`, `RRP`, `RAISE6SECRRP`, `LOWER6SECRRP`, `RAISEREGRRP`, `LOWERREGRRP`, `solar_mw` scaled to $20\,\mathrm{MW}$ DC peak from AEMO `DISPATCH_UNIT_SCADA` via `SCADAVALUE * 20 / 102`, and supporting fields). All sources use public AEMO MMSDM / Dispatch_SCADA archives with zero credentials required.

| Dataset Group | Purpose | Region &amp; Solar DUID | Date Span (AEMO UTC+10) | Count &amp; Path Pattern |
|---|---|---|---|---|
| **NSW1 Initial Training** | SDP, DP targets, $V_\phi$ critic &amp; HistGBDT fit | `NSW1` · `NYNGAN1` (`data/solar_manifest.json`) | `2024-09-01` – `2025-01-31` (`44,064` rows) | 1 · `data/expanded/v26_train_pre_feb_2025/market.csv` |
| **NSW1 Reused 2025 Events** | Historical held-out evaluation (post-Jan 2025) | `NSW1` · `NYNGAN1` | `2025-02-03` – `2025-10-16` (`2,304` rows ea, `288` warmup) | 6 · `data/expanded/v27_events/v27_val_2025_{02_short,03_cluster,04_short,05_long,06_long_highopp,10_single20k}/market.csv` |
| **NSW1 Fresh Nov 2026** | Prospective post-development 5-day holdout | `NSW1` · `NYNGAN1` | `2026-11-01` – `2026-11-07` (`1,728` rows, `288` warmup) | 1 · `data/expanded/november_fresh_2026/market.csv` |
| **SA1 Pre-2026 Adaptation** | Regional retraining (`run_v50_ablations.py`) | `SA1` · `CLARESF1` | `2024-02-19` – `2025-06-30` (`2,304` rows ea, 9 windows) | 9 · `data/expanded/sa1_val_{2024_02_21,2024_07_28,2024_08_05,2024_08_06,2024_09_23,2025_02_12,2025_04_calm,2025_06_12,2025_06_26}/market.csv` |
| **SA1 2026 Held-Out** | Cross-region evaluation | `SA1` · `CLARESF1` | `2026-01-04` – `2026-07-14` (`2,304` rows ea, 8 windows) | 8 · `data/expanded/sa1_test_2026_{01_06,01_18,01_26,02_07,03_calm,05_calm,06_22,07_08}/market.csv` |

### Reconstruction Commands (from a Fresh Clone)

```bash
export PYTHONPATH=src:scripts:.

# 1. Build the pre-Feb 2025 NSW1 training series (Sep 2024 – Jan 2025, 44,064 steps, NYNGAN1):
python3 scripts/v26_build_training_panel.py

# 2. Download/rebuild the shared 2024–2025 NSW1 validation windows (creates v27_events/v27_val_*/market.csv):
python3 scripts/download_expanded.py
python3 scripts/v27_build_month_window.py --help   # build individual monthly/event slices from AEMO archives

# 3. Build any daily window (e.g. Nov 2026 NSW1 or the 9 pre-2026 / 8 2026 SA1 CLARESF1 windows):
python3 scripts/v29_build_daily_window.py --name november_fresh_2026 --eval-start 2026-11-02 --region NSW1 --duid NYNGAN1
python3 scripts/v29_build_daily_window.py --name sa1_test_2026_01_06 --eval-start 2026-01-05 --region SA1 --duid CLARESF1
```

Each builder records SHA-256 download checksums inside its local `manifest.json` and data-quality diagnostics inside `quality.json`. See [`data/expanded/v27_events/README.md`](expanded/v27_events/README.md) for the full 14-event NSW1 catalog used by both the 5 MW standalone-battery study (all 14 events) and the 6 post-Jan-2025 NSW1 co-optimization windows.

---

## 2. Automated Tests (CI vs. Full Local Suite)

- **Data-free CI suite (runs on GitHub Actions without raw/expanded `market.csv` archives):**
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
- **Full local test suite (`534 passed`, requires the reconstructed `data/expanded/` CSVs above):**
  ```bash
  PYTHONPATH=src:scripts:. pytest -q
  ```

## Reproducibility Discipline

- Do not synthesize evaluation windows from mismatched dates or mix post-2025 intervals into pre-Feb-2025 NSW1 training.
- Record source hashes in the provenance manifest (`scripts/verify_manifest.py`).
- Never commit credentials, local scratch notes, or raw third-party AEMO archives.
