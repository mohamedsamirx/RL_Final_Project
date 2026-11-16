# Final course report and presentation

This directory contains the final deliverables for the reinforcement-learning /
control course project.

## Contents

| File | Description |
|---|---|
| `final_report.md` | Full report source, self-contained with figures and tables. |
| `final_report.pdf` | 17-page PDF report. |
| `presentation.pptx` | 15-slide editable slide deck with speaker notes. |
| `presentation.pdf` | Rendered slide deck for viewing/submission. |
| `figures/` | Reproducible figures used by both deliverables. |
| `final_report.html` | HTML rendering used to produce the report PDF. |

## One-paragraph summary

The project studies price-contingent inventory constraints for a 20 MWh / 5 MW
battery bidding into a scenario mean-CVaR electricity-market LP. The V46
SOC-release rule beats the scalar `R = 16` by **+147.2 AUD/event (14/14)**, but
a tuned constant `R = 15.80` captures **90.1%** of the total gain; the residual
feedback advantage is **+14.6 AUD/event**, only 5/14 event wins, and a day
interval that includes zero. The effective reserve intervention is a
**0.4392 MWh boundary layer** (`16 < E < 16.439207`), and a boundary-local
policy reproduces V46 exactly. Local reserve shadow prices do **not** rank
long-term advantage: in 28 action-differing states the Spearman correlation is
**−0.098**, with realized advantages from **−584.5** to **+833.9 AUD**. The
controlled joint three-state full CVaR/charging inverse test is
**nonrepresentable in 63/63** configurations, while single-state zero KKT slack
fails forward-LP verification. Representability is not profitability.

## Build

```bash
cd /home/anovate/Master/Fall2026/reinforcement_learning/Final_Project_Reinforcment_Learning
export PYTHONPATH=src:scripts:.

# figures
python scripts/final_assets.py

# report Markdown -> HTML -> PDF
python scripts/final_report_build.py

# slide deck -> PDF
python scripts/final_deck.py
soffice --headless --convert-to pdf --outdir reports/final reports/final/presentation.pptx
```

`python-pptx` and LibreOffice are required for the deck; `matplotlib` and
`Pillow` are required for figures.

## Verification

- Full test suite: **504 passed**.
- PPTX validation: **all validations passed**.
- Report: **17 pages**; deck: **15 slides**.
- Provenance manifest: **492 artifacts** before the final deliverables; the
  final commit includes the report/deck additions.
- V48 prospective branch is not pursued; its files remain provenance only.

## Suggested talk track

1. Motivation: a reserve curve is not automatically a policy improvement.
2. Model and data.
3. Headline economic result and the tuned-constant challenge.
4. The boundary layer and exact equivalence.
5. Matched-state audit and slope sensitivity.
6. Local shadow versus long-term advantage.
7. Decision-point gate as a diagnostic.
8. Representability: reduced, single-state, controlled joint test.
9. CVaR certificate.
10. Negative results and boundaries of the claims.
11. Conclusion: constraint relevance, realized action, long-term value, and
    representability are four different questions.

Speaker notes are embedded in each slide of `presentation.pptx`.
