# Interactive research presentation

The site presents the preserved locked December/March evaluation. It is a static
website: no controller fitting, policy recomputation, accounts, database or market
submission occurs in its interface. Browser controls select actual saved runs.

Production: https://solar-battery-research-samir.starrymacaw7.chatgpt.site

The Site is **private by default** and requires the owner's sign-in. A course
reviewer cannot be assumed to have access. Public course sharing remains a
separate audience choice. The repository's visibility is unchanged.

## Rebuild and preview

From the repository root, with the existing Python environment:

```bash
python -m pip install -r website/requirements.txt
python scripts/build_poster.py
python scripts/build_presentation.py
python scripts/verify_presentation.py
node --check website/app.js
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

## Poster

`output/pdf/solar-storage-poster.pdf` is a one-page **A1 landscape** vector PDF,
841 × 594 mm. Size is a project choice; no course-specific template or dimensions
were provided. Edit `scripts/build_poster.py` to revise the content and layout.
The poster uses native text and vector data graphics, with no rasterized charts.
It is a research presentation draft, not a submitted conference paper.

## Publication

`.openai/hosting.json` preserves the exact Sites project ID and static output
directory. Deployment uses the Sites source-workflow helper in a separate staging
checkout outside this repository, avoiding nested Git metadata here. The source
credential is supplied through hidden stdin and never saved in this repository.
`reports/presentation/deployment.json` identifies the deployed source version;
that provider source commit differs from the main GitHub repository commit.

See `reports/presentation/README.md` for verification and remaining boundaries.
