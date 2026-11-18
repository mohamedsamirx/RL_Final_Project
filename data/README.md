# Data layout and acquisition

The repository tracks small manifests and metadata but excludes the large raw
market archive and most processed CSVs. This keeps the Git repository small and
avoids redistributing raw AEMO/AER archives without reviewing their terms.

## What is tracked

- `data/manifest.json`, `data/solar_manifest.json`: acquisition metadata.
- `data/expanded/v27_events/README.md` and the V27 catalog/metadata files.
- Small quality, provenance and window-definition files.

## What is ignored

- `data/raw/`: cached raw ZIPs and full monthly archives.
- `data/processed/`: generated processed data.
- `data/expanded/`: generated market windows, including the V27 event CSVs.
- `data/mechanism/`: generated mechanism-study data.

## Required layout for the V49 scripts

```text
data/expanded/v27_events/
  v27_val_2024_01_long_moderate/market.csv
  v27_val_2024_02_cluster/market.csv
  v27_val_2024_05_long_highopp/market.csv
  v27_val_2024_06_calm/market.csv
  v27_val_2024_08_highopp/market.csv
  v27_val_2024_09_single15k/market.csv
  v27_val_2024_11_long/market.csv
  v27_val_2024_12_short/market.csv
  v27_val_2025_02_short/market.csv
  v27_val_2025_03_cluster/market.csv
  v27_val_2025_04_short/market.csv
  v27_val_2025_05_long/market.csv
  v27_val_2025_06_long_highopp/market.csv
  v27_val_2025_10_single20k/market.csv
```

Each `market.csv` contains the five-minute NEM fields used by
`scripts/v25_common.py`: timestamp, RRP, raise-six-second reserve price, solar
MW, and the supporting dispatch fields.

## Acquisition commands

The downloaders use public AEMO endpoints and require no credentials. Network
availability and archive retention can change; persist raw ZIPs locally if
exact replay matters.

```bash
python scripts/download_data.py --days 14
python scripts/download_solar.py
python scripts/download_expanded.py
python scripts/download_full_months.py
```

Build a V27 monthly window:

```bash
PYTHONPATH=src:scripts python scripts/v27_build_month_window.py --help
```

The V27 catalog documentation is
[`data/expanded/v27_events/README.md`](../data/expanded/v27_events/README.md).

## Data-free tests

The following do not require the ignored market CSVs:

```bash
PYTHONPATH=src:scripts:. pytest -q \
  tests/test_v49_website.py \
  tests/test_final.py \
  tests/test_v49.py \
  tests/test_scenario_lp.py \
  tests/test_model.py
```

The full 523-test suite requires the V27 event windows and the other generated
data listed above.

## Reproducibility discipline

- Do not synthesize V27 windows from different dates.
- Keep the frozen December 2026 protocol separate from historical replay.
- Record source hashes in the provenance manifest.
- Never commit credentials or private AEMO exports.
