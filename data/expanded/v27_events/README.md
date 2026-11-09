# V27 NSW1 scarcity catalog and regime-diverse validation block

Generated 2026-11-09 from AEMO MMSDM consolidated monthly archives.  This
directory contains new, V27-only artifacts; no V26 window was overwritten.

## 1. Catalog definition and counts

- Region: NSW1.  Price: `DISPATCHPRICE` five-minute dispatch price.
- Period: **2021-01-01 through 2025-10-31**, 58 monthly archives, 508,320 intervals.
- Episode: contiguous cluster of intervals with RRP >= 5,000 AUD/MWh, where
  consecutive severe intervals may be at most 30 minutes apart.
- Episode start = first interval start (`SETTLEMENTDATE - 5 min`); end = last
  interval end.  Duration is end minus start.
- Opportunity-cost proxy = mean RRP in the 24 h before the episode start.
- Type labels: `single_interval_spike` (1 interval), `short_cluster`
  (<=30 min), `long_episode` (>30 min), `clustered_episode` (another episode
  starts within 6 h of this one; morphology is retained in `morphology`).

| Metric | Count |
|---|---:|
| Episodes | **148** |
| Intervals >= 5,000 | **543** |
| Intervals >= 15,000 | **155** |
| Episodes with >=1 interval >=15,000 | **56** |
| Single-interval spikes | 84 |
| Short clusters (<=30 min) | 41 |
| Long episodes (>30 min) | 23 |
| Episodes in 6 h clusters | 45 (19 cluster groups) |
| Episodes with pre24 mean >=500 | 18 |
| Episodes with pre24 mean >=1,000 | 4 |
| Episodes with pre24 mean <150 | 68 |
| Maximum price | 20,300 AUD/MWh (2025-10-10) |
| Longest episode | 255 min (2024-05-08) |
| Highest pre24 mean | 1,810 AUD/MWh (2024-05-08) |

By year:

| Year | Episodes | 5k intervals | 15k intervals | Max |
|---:|---:|---:|---:|---:|
| 2021 | 48 | 87 | 18 | 15,100 |
| 2022 | 20 | 52 | 16 | 15,500 |
| 2023 | 21 | 44 | 10 | 16,600 |
| 2024 | 33 | 233 | 84 | 17,500 |
| 2025 (to Oct) | 26 | 127 | 27 | 20,300 |

## 2. Monthly severity summary, 2024-01..2025-10

| Month   |   Episodes |   Severe eps |   5k ints |   15k ints | Max     | Longest (min)   |   Single |   Short |   Long |   In cluster |   High-opp |   Low-opp |
|:--------|-----------:|-------------:|----------:|-----------:|:--------|:----------------|---------:|--------:|-------:|-------------:|-----------:|----------:|
| 2024-01 |          2 |            0 |        13 |          0 | 11782.0 | 105.0           |        1 |       0 |      1 |            0 |          0 |         2 |
| 2024-02 |          3 |            2 |        14 |          5 | 16600.0 | 100.0           |        2 |       0 |      1 |            2 |          0 |         1 |
| 2024-03 |          0 |            0 |         0 |          0 | -       | -               |        0 |       0 |      0 |            0 |          0 |         0 |
| 2024-04 |          0 |            0 |         0 |          0 | -       | -               |        0 |       0 |      0 |            0 |          0 |         0 |
| 2024-05 |          6 |            4 |        86 |         27 | 16600.0 | 255.0           |        0 |       3 |      3 |            0 |          2 |         2 |
| 2024-06 |          0 |            0 |         0 |          0 | -       | -               |        0 |       0 |      0 |            0 |          0 |         0 |
| 2024-07 |          1 |            1 |         2 |          1 | 17290.0 | 10.0            |        0 |       1 |      0 |            0 |          0 |         0 |
| 2024-08 |          4 |            3 |        37 |         11 | 17500.0 | 120.0           |        1 |       1 |      2 |            0 |          1 |         1 |
| 2024-09 |          2 |            2 |         2 |          2 | 17307.0 | 5.0             |        2 |       0 |      0 |            0 |          0 |         2 |
| 2024-10 |          2 |            0 |         3 |          0 | 13919.0 | 15.0            |        1 |       1 |      0 |            0 |          0 |         2 |
| 2024-11 |          9 |            6 |        58 |         29 | 17500.0 | 210.0           |        2 |       5 |      2 |            2 |          1 |         4 |
| 2024-12 |          4 |            3 |        18 |          9 | 17500.0 | 45.0            |        1 |       2 |      1 |            0 |          1 |         1 |
| 2025-01 |          5 |            2 |         8 |          4 | 17500.0 | 15.0            |        3 |       2 |      0 |            4 |          0 |         3 |
| 2025-02 |          3 |            2 |         5 |          3 | 17500.0 | 15.0            |        2 |       1 |      0 |            0 |          0 |         2 |
| 2025-03 |          3 |            2 |         6 |          4 | 17480.0 | 50.0            |        2 |       0 |      1 |            2 |          0 |         2 |
| 2025-04 |          2 |            1 |         5 |          2 | 17499.0 | 20.0            |        0 |       2 |      0 |            0 |          0 |         2 |
| 2025-05 |          6 |            2 |        16 |          6 | 17480.0 | 60.0            |        4 |       1 |      1 |            2 |          1 |         3 |
| 2025-06 |          5 |            2 |        85 |          7 | 17026.0 | 250.0           |        2 |       1 |      2 |            4 |          2 |         0 |
| 2025-07 |          0 |            0 |         0 |          0 | -       | -               |        0 |       0 |      0 |            0 |          0 |         0 |
| 2025-08 |          0 |            0 |         0 |          0 | -       | -               |        0 |       0 |      0 |            0 |          0 |         0 |
| 2025-09 |          0 |            0 |         0 |          0 | -       | -               |        0 |       0 |      0 |            0 |          0 |         0 |
| 2025-10 |          2 |            1 |         2 |          1 | 20300.0 | 5.0             |        2 |       0 |      0 |            0 |          0 |         2 |

Zero-episode months: 2024-03, 2024-04, 2024-06, 2025-07, 2025-08, 2025-09.
`High-opp` counts episodes with pre24 mean >=500; `Low-opp` counts <150.
`In cluster` counts episodes with another episode within 6 h, not cluster groups.

## 3. Recommended regime-diverse validation block (10 windows)

The existing V26 windows cover Feb 2025, Apr 2025 and Oct 2025.  The
recommended V27 block keeps those and adds seven months.  Each new window is
2,304 intervals: **288-interval (24 h) warm-up + 2,016-interval (7 day)
evaluation**, saved as `data/expanded/v27_events/<name>/market.csv`.

| Date       | Window                       | Type                  | Duration (min)     | n>=15k   |   Max |   Pre24 mean | SCADA      | Path                                                  |
|:-----------|:-----------------------------|:----------------------|:-------------------|:---------|------:|-------------:|:-----------|:------------------------------------------------------|
| 2024-05-08 | v27_val_2024_05_long_highopp | long_episode          | 255                | 20       | 16600 |         1810 | downloaded | data/expanded/v27_events/v27_val_2024_05_long_highopp |
| 2024-09-29 | v27_val_2024_09_single15k    | single_interval_spike | 5                  | 1        | 17307 |           59 | local      | data/expanded/v27_events/v27_val_2024_09_single15k    |
| 2024-11-27 | v27_val_2024_11_long         | long_episode          | 70                 | 14       | 17500 |          334 | local      | data/expanded/v27_events/v27_val_2024_11_long         |
| 2024-12-06 | v27_val_2024_12_short        | short_cluster         | 30                 | 3        | 17500 |          149 | local      | data/expanded/v27_events/v27_val_2024_12_short        |
| 2025-02-05 | v27_val_2025_02_short        | short_cluster         | 15                 | 2        | 17500 |          150 | local      | data/expanded/v27_events/v27_val_2025_02_short        |
| 2025-03-15 | v27_val_2025_03_cluster      | clustered_episode     | 50 (cluster 95)    | 3 (4)    | 17480 |           97 | local      | data/expanded/v27_events/v27_val_2025_03_cluster      |
| 2025-04-09 | v27_val_2025_04_short        | short_cluster         | 15                 | 2        | 17499 |          131 | local      | data/expanded/v27_events/v27_val_2025_04_short        |
| 2025-05-13 | v27_val_2025_05_long         | long_episode          | 60                 | 5        | 17480 |          121 | downloaded | data/expanded/v27_events/v27_val_2025_05_long         |
| 2025-06-12 | v27_val_2025_06_long_highopp | clustered_episode     | 205 (cluster 255)  | 5        | 17026 |          602 | local      | data/expanded/v27_events/v27_val_2025_06_long_highopp |
| 2025-10-10 | v27_val_2025_10_single20k    | single_interval_spike | 5                  | 1        | 20300 |           66 | local      | data/expanded/v27_events/v27_val_2025_10_single20k    |

Notes:

- **2024-05-08**: 255-min long episode, 48 intervals >=5k, 20 >=15k, max
  16,600, pre24 mean 1,810.  This is the only clean pre-cutoff event that
  exercises the extreme high-opportunity-cost regime; without it the highest
  pre24 mean in the block is 602 (2025-06-12).
- **2024-09-29**: 5-min single spike at 17,307 with pre24 mean 59.  Low-cost
  single-interval regime.
- **2024-11-27**: 70-min long episode, 14 x 15k, pre24 mean 334.  The 7-day
  window also contains the Nov 26 10-min 2 x 15k episode and two later
  episodes, so it is a repeated-scarcity block.
- **2024-12-06**: 30-min short cluster, 3 x 15k, pre24 mean 149.
- **2025-02-05**: 15-min short cluster, 2 x 15k, pre24 mean 150.  The window
  also contains the Feb 8 single 17.5k spike.
- **2025-03-15**: clustered episodes 1.5 h apart: a 50-min long episode with
  3 x 15k followed by a 5-min 17.5k spike (cluster span 95 min, 4 x 15k).
- **2025-04-09**: 15-min short cluster, 2 x 15k, pre24 mean 131.
- **2025-05-13**: 60-min long episode, 5 x 15k, pre24 mean 121.  Low-cost long
  regime; the window also contains four small follow-on episodes.
- **2025-06-12**: 205-min long episode, 5 x 15k, pre24 mean 602; the 21:20
  single 45 min later makes it a 255-min 6 h cluster.  The Jun 11 short
  cluster is a separate companion in the same evaluation week.
- **2025-10-10**: 5-min single spike at the 20,300 cap with pre24 mean 66.

### Additional months and what they cover

| Added month | Scarcity type covered | Why it is not redundant |
|---|---|---|
| 2024-05 | High-opportunity-cost long episode (255 min; 20 x 15k; pre24 1,810) | Only extreme high-opp event before the validation cutoff |
| 2024-09 | Low-opportunity-cost single 15k spike (5 min; pre24 59) | Pure single-interval tail with no preceding scarcity |
| 2024-11 | Mid-opportunity-cost long episode (70 min; 14 x 15k; pre24 334) | Repeated severe intervals without extreme pre-event prices |
| 2024-12 | Short cluster (30 min; 3 x 15k; pre24 149) | Compact multi-interval cluster, distinct from single spikes |
| 2025-03 | Clustered episodes within 1.5 h (50 min + 5 min; 4 x 15k) | Tests replenishment/re-entry between two nearby spikes |
| 2025-05 | Low-opportunity-cost long episode (60 min; 5 x 15k; pre24 121) | Long duration without high pre-event opportunity cost |
| 2025-06 | High-opportunity-cost long episode (205 min; 5 x 15k; pre24 602) | Long duration with high pre-event prices; clustered follow-ons |

## 4. Chronology condition

The 10-window block is clean **only if V27 training ends before 2024-05-08**.
Recommended split:

| Role | Period | Episodes | 5k intervals | 15k intervals |
|---|---|---:|---:|---:|
| Train | 2021-01..2024-04 | 94 | 210 | 49 |
| Validation | 2024-05..2025-10 | 54 (25 covered by the 10 windows) | 333 | 106 (73 covered) |
| Test | 2025-11 onward | local V26/V27 windows | - | - |

If V27 retains the V26 critic-training panel (2024-09..2025-01), then the
2024-09, 2024-11, 2024-12 and 2025-02 windows are not clean validation.  Use
the 6-window fallback: Feb 2025, Mar 2025, Apr 2025, May 2025, Jun 2025 and
Oct 2025.  That block covers 16 episodes and 20 of the 23 x 15k intervals in
2025-02..2025-10, and needs only the 2025-05 SCADA download.

## 5. SCADA availability and downloads

Local `DISPATCH_UNIT_SCADA` before this build: 2024-09, 2024-10, 2024-11,
2024-12, 2025-01..2025-04, 2025-06, 2025-07, 2025-09..2025-12, 2026-02,
2026-03.  Missing: 2024-01..2024-08, 2025-05, 2025-08.

Downloaded for this validation block (only these two):

| Month | File | Bytes | Why |
|---|---|---:|---|
| 2024-05 | `data/raw/PUBLIC_DVD_DISPATCH_UNIT_SCADA_202405.zip` | 26,290,753 | 2024-05-08 high-opp window |
| 2025-05 | `data/raw/PUBLIC_ARCHIVE_DISPATCH_UNIT_SCADA_202505.zip` | 30,651,298 | 2025-05-13 window |

All other validation months reuse local SCADA.  The 2024-05 window uses only
2024-05 SCADA; 2024-09-29 uses 2024-09 and 2024-10; 2024-11-27 uses 2024-11
and 2024-12; 2024-12-06 uses 2024-12; 2025-02 uses 2025-02; 2025-03 uses
2025-03; 2025-04 uses 2025-04; 2025-06 uses 2025-06; 2025-10 uses 2025-10.
All are local.

## 6. Post-cutoff test additions available locally

These are existing local windows; no download is required.

| Window          | Start      |   Episodes |   5k ints |   15k ints |   Max |   Longest (min) | First event               | Last event                | Local path                                   |
|:----------------|:-----------|-----------:|----------:|-----------:|------:|----------------:|:--------------------------|:--------------------------|:---------------------------------------------|
| nov_2025_stress | 2025-11-20 |          4 |         8 |          5 | 20300 |              20 | 2025-11-20 13:20:00+10:00 | 2025-11-26 10:55:00+10:00 | data/expanded/november_dfl_stress/market.csv |
| dec_2025_stress | 2025-12-18 |          3 |         9 |          0 | 14001 |              65 | 2025-12-18 18:00:00+10:00 | 2025-12-19 13:45:00+10:00 | data/expanded/december_stress/market.csv     |
| jan_2026        | 2026-01-05 |          1 |        10 |          0 | 11938 |              50 | 2026-01-10 18:30:00+10:00 | 2026-01-10 18:30:00+10:00 | data/expanded/january/market.csv             |
| feb_2026        | 2026-02-01 |          5 |         9 |          2 | 20300 |              35 | 2026-02-05 14:25:00+10:00 | 2026-02-07 16:35:00+10:00 | data/expanded/february/market.csv            |
| oct_2026_stress | 2026-10-08 |          2 |        12 |          4 | 23200 |              80 | 2026-10-10 07:15:00+10:00 | 2026-10-12 14:15:00+10:00 | data/expanded/october_recent/market.csv      |

Minimal test additions: `nov_2025_stress`, `feb_2026`, `oct_2026_stress`.
They add 5, 2 and 4 x 15k intervals respectively, including 20,300 and 23,200
AUD/MWh maxima and the 80-min Oct 2026 long episode.  `dec_2025_stress` and
`jan_2026` are calmer additions (0 x 15k).

## 7. Byte accounting

| Item | Bytes | MiB |
|---|---:|---:|
| New DISPATCHPRICE downloads (46 months) | 86,319,385 | 82.3 |
| New DISPATCH_UNIT_SCADA downloads (2 months) | 56,942,051 | 54.3 |
| **Total new downloads** | **143,261,436** | **136.6** |
| Local SCADA reused by 10 windows | 250,918,177 | 239.3 |
| Local price reused by 10 windows | 23,156,986 | 22.1 |
| Window `market.csv` outputs (10 x 2,304 rows) | 9,688,737 | 9.2 |
| Catalog CSV | 49,765 | 0.05 |

The 10-window input working set is about 331.0 MB (315.7 MiB): 250.9 MB local
SCADA + 56.9 MB new SCADA + 23.2 MB local price.  The 62 price zips on disk
totals 120.3 MB: 58 catalog months plus four post-cutoff months.

## 8. Files

Catalog:

- `data/expanded/v27_events/catalog.csv` - one row per episode (148 rows)
- `data/expanded/v27_events/catalog_monthly.csv` - months with episodes (36 rows)
- `data/expanded/v27_events/catalog_monthly_2024_2025.csv` - all 22 months, including zeros
- `data/expanded/v27_events/catalog_metadata.json` - definitions and counts
- `data/expanded/v27_events/nsw1_prices_2021_2025.parquet` - parsed NSW1 price panel (508,320 rows)
- `data/expanded/v27_events/price_month_audit.csv` - per-month row/resolution/severity audit
- `data/expanded/v27_events/source_inventory.json` - local SCADA inventory and new download hashes

Windows (each `market.csv`, `manifest.json`, `quality.json`):

- `data/expanded/v27_events/v27_val_2024_05_long_highopp`
- `data/expanded/v27_events/v27_val_2024_09_single15k`
- `data/expanded/v27_events/v27_val_2024_11_long`
- `data/expanded/v27_events/v27_val_2024_12_short`
- `data/expanded/v27_events/v27_val_2025_02_short`
- `data/expanded/v27_events/v27_val_2025_03_cluster`
- `data/expanded/v27_events/v27_val_2025_04_short`
- `data/expanded/v27_events/v27_val_2025_05_long`
- `data/expanded/v27_events/v27_val_2025_06_long_highopp`
- `data/expanded/v27_events/v27_val_2025_10_single20k`

Candidate tables:

- `data/expanded/v27_events/event_table.csv` - combined task table (validation, train/retired, test)
- `data/expanded/v27_events/validation_block.json` - machine-readable 10-window block
- `data/expanded/v27_events/validation_candidates.csv` - 10 selected + 11 alternates/companions
- `data/expanded/v27_events/test_candidates.csv` - post-cutoff window aggregates
- `data/expanded/v27_events/test_catalog.csv` - post-cutoff episode detail

## 9. Caveats

- `DISPATCHPRICE` is a five-minute dispatch price in all 58 months.  The
  2021-09/10 five-minute settlement change does not change dispatch-price
  resolution.
- 2021-2023 is catalog/context data; price caps, fuel mix and market structure
  differ from 2024-2025.  A multi-year training panel should include a
  year/regime indicator or be evaluated for distribution shift.
- The opportunity-cost proxy is the pre-event 24 h mean RRP, as specified.  It
  is not the lost revenue from holding reserve during the event; V26's
  "April opportunity cost" is a different quantity.
- Intra-window companion episodes mean the 10 windows contain 25 catalog
  episodes, not 10.  The primary episode is identified in `quality.json`;
  `window_episode_ids` lists every episode in the evaluation slice.
- The windows use consolidated monthly archives, not publication vintages.
  They are event-time observations, suitable for economic evaluation, not for
  reconstructing real-time forecast availability.

## 10. Independent-block additions (2024-01 and 2024-06)

Two windows were added after the original 10-window build for the independent
selection check:

- `v27_val_2024_01_long_moderate` — built around the 2024-01-21 17:55-19:40
  episode (105 min, 12 intervals >=5k, zero >=15k, max 9,570). It is the
  closest same-label analogue to January 2026, but it is a **null separator**:
  no shield, mild 2/2/1/0 and 4/4/4/0 all earn exactly 50,980.56 AUD. The
  window is built from `PUBLIC_DVD_DISPATCHPRICE_202401010000.zip` and
  `PUBLIC_DVD_DISPATCH_UNIT_SCADA_202401010000.zip`.
- `v27_val_2024_06_calm` — a calm week (2024-06-03..10, zero intervals >=5k,
  max 432 AUD/MWh), added to give the independent block calm support. It is
  built from the matching 2024-06 DVD archives.

Both are 2,304 rows (288 warm-up + 2,016 evaluation), complete SCADA, zero
infeasible intervals. Their `market.csv` files are gitignored; `manifest.json`
and `quality.json` are tracked. The independent selection block is:
2024-01, 2024-05, 2024-06, 2024-09, 2024-11, 2024-12, 2025-03 and 2025-05.

### 10.1 V28 additions (2024-02 and 2024-08)

Two further clean windows were added for the ten-event V28 block:

- `v27_val_2024_02_cluster` — 2024-02-29 16:20-18:00 cluster (100 min,
  12 intervals >=5k, 4 >=15k, max 16,600). Built from the 2024-02 DVD
  archives; evaluation starts 2024-02-23 so the event is inside the week.
- `v27_val_2024_08_highopp` — 2024-08-05 17:10-19:10 long high-opportunity
  event (120 min, 15 intervals >=5k, 7 >=15k, max 17,500, pre-event 24 h mean
  1,255). Built from the 2024-08 ARCHIVE archives (the `#` separators are
  percent-encoded as `%23`).

Both are 2,304 rows and complete. They are used only in the V28 ten-event
robustness block; the eight-event V27 primary remains unchanged.
