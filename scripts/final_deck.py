"""Build the final course presentation."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/final"
FIG = OUT / "figures"
PPTX = OUT / "presentation.pptx"

NAVY = RGBColor(0x1E, 0x27, 0x61)
TEAL = RGBColor(0x1C, 0x72, 0x93)
AMBER = RGBColor(0xC7, 0x7C, 0x02)
RED = RGBColor(0xB0, 0x3A, 0x2E)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xEA, 0xF2, 0xF7)
PALE = RGBColor(0xF7, 0xF9, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x11, 0x18, 0x27)


def add_text(slide, text, x, y, w, h, size=16, color=DARK, bold=False,
             font="Calibri", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font
    run.font.italic = italic
    return box


def add_bullets(slide, items, x, y, w, h, size=15, color=DARK,
                bullet_color=TEAL, space_after=8):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.level = 0
        bullet = p.add_run()
        bullet.text = "•  "
        bullet.font.size = Pt(size)
        bullet.font.color.rgb = bullet_color
        bullet.font.name = "Calibri"
        bullet.font.bold = True
        run = p.add_run()
        run.text = item
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = "Calibri"
    return box


def add_title(slide, section, title, dark=False):
    color = WHITE if dark else NAVY
    add_text(slide, section.upper(), 0.7, 0.38, 9.0, 0.28, 10.5,
             TEAL if not dark else RGBColor(0x9F, 0xD8, 0xE8), True)
    add_text(slide, title, 0.7, 0.66, 12.0, 0.9, 29, color, True, "Cambria")


def add_footer(slide, index, dark=False):
    color = RGBColor(0xB8, 0xC4, 0xD6) if dark else GRAY
    add_text(slide, "V49.3.2  ·  Final course project  ·  November 2026",
             0.7, 7.12, 8.5, 0.22, 8.5, color)
    add_text(slide, f"{index:02d}", 12.1, 7.12, 0.55, 0.22, 8.5, color,
             align=PP_ALIGN.RIGHT)


def add_kpi(slide, x, y, w, h, value, label, color=NAVY, fill=LIGHT):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.10)
    tf.margin_bottom = Inches(0.06)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = value
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = color
    run.font.name = "Cambria"
    p2 = tf.add_paragraph()
    p2.space_before = Pt(2)
    run2 = p2.add_run()
    run2.text = label
    run2.font.size = Pt(10)
    run2.font.color.rgb = GRAY
    run2.font.name = "Calibri"
    return shape


def add_picture_fit(slide, path, x, y, w, h):
    with Image.open(path) as img:
        iw, ih = img.size
    scale = min(w / iw, h / ih)
    tw, th = iw * scale, ih * scale
    left = x + (w - tw) / 2
    top = y + (h - th) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                             Inches(tw), Inches(th))


def add_table(slide, data, x, y, w, h, col_widths=None, font_size=11,
              header=True):
    rows, cols = len(data), len(data[0])
    table_shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y),
                                         Inches(w), Inches(h))
    table = table_shape.table
    if col_widths:
        for j, cw in enumerate(col_widths):
            table.columns[j].width = Inches(cw)
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(font_size)
                p.font.name = "Calibri"
                if i == 0 and header:
                    p.font.bold = True
                    p.font.color.rgb = WHITE
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = NAVY
                else:
                    p.font.color.rgb = DARK
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = WHITE if i % 2 else PALE
    return table


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def slide_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY

    add_text(slide, "FINAL COURSE PROJECT  ·  RL / CONTROL", 0.8, 0.55, 8.0, 0.3,
             11, RGBColor(0x9F, 0xD8, 0xE8), True)
    add_text(slide, "Price-Contingent\nBattery Shields", 0.8, 1.15, 7.6, 1.8,
             42, WHITE, True, "Cambria")
    add_text(slide, "Identifiability, long-term advantage,\nand representability",
             0.8, 3.05, 7.6, 1.2, 22, RGBColor(0xCA, 0xDC, 0xFC), False, "Calibri")
    add_text(slide, "20 MWh / 5 MW NSW1 battery  ·  scenario mean-CVaR LP  ·  14-event reused panel",
             0.8, 4.55, 10.5, 0.4, 12, RGBColor(0xB8, 0xC4, 0xD6))
    add_text(slide, "November 2026", 0.8, 5.35, 4.0, 0.35, 12,
             RGBColor(0x9F, 0xD8, 0xE8), True)

    # Battery motif: state-of-charge bar with the corrected boundary marker.
    outer = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.85),
                                   Inches(1.55), Inches(3.55), Inches(1.35))
    outer.fill.background()
    outer.line.color.rgb = RGBColor(0xCA, 0xDC, 0xFC)
    outer.line.width = Pt(2.0)
    inner = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.08),
                                   Inches(1.82), Inches(2.95), Inches(0.80))
    inner.fill.solid()
    inner.fill.fore_color.rgb = TEAL
    inner.line.fill.background()
    marker_x = 9.08 + 2.95 * (16.0 / 20.0)
    marker = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(marker_x),
                                    Inches(1.64), Inches(0.035), Inches(1.18))
    marker.fill.solid()
    marker.fill.fore_color.rgb = AMBER
    marker.line.fill.background()
    add_text(slide, "16.0", marker_x - 0.28, 2.95, 0.6, 0.25, 10, WHITE, True)
    add_text(slide, "0.4392 MWh\nboundary layer", 8.9, 3.35, 3.5, 0.7,
             10.5, RGBColor(0xCA, 0xDC, 0xFC))
    add_text(slide, "2.20% of capacity", 8.9, 4.05, 3.0, 0.3, 10.5, AMBER, True)
    add_notes(slide, "This is the final course project. The one-line story: a reserve curve can change bids without changing value, and a policy family can fail representability even when individual bids look rationalizable.")


def slide_question(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Motivation", "A reserve curve is not automatically a policy improvement")
    cards = [
        ("01", "Constraint relevance", "Does R(E) change the optimizer's feasible actions?"),
        ("02", "Decision representability", "Can one common concave V rationalize the inventory-dependent bids?"),
        ("03", "Economic value", "Does the cleared action improve long-term revenue, and at what tail risk?"),
    ]
    for i, (num, head, body) in enumerate(cards):
        x = 0.7 + i * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.0),
                                       Inches(3.75), Inches(3.05))
        shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
        shape.line.fill.background(); shape.shadow.inherit = False
        add_text(slide, num, x + 0.25, 2.2, 0.8, 0.45, 22, AMBER, True, "Cambria")
        add_text(slide, head, x + 0.25, 2.75, 3.2, 0.6, 18, NAVY, True)
        add_text(slide, body, x + 0.25, 3.45, 3.2, 1.3, 13.5, DARK)
    add_text(slide, "The project tests each link. The answers are not the same.",
             0.7, 5.45, 11.8, 0.5, 16, TEAL, True)
    add_footer(slide, idx)
    add_notes(slide, "Three distinct questions. The first is a feasibility question, the second is an inverse-optimization question, and the third is an economic/tail question. Most of the project is about keeping them separate.")


def slide_model(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Model & data", "A price-contingent LP with an explicit reserve row")
    add_bullets(slide, [
        "20 MWh / 5 MW battery; η = 0.94868; 10 AUD/MWh degradation.",
        "52 trailing price scenarios; 6 discharge + 4 charge bands.",
        "Mean-CVaR objective: β = 0.05, α = 0.20.",
        "Reserve row protects bands below 5,000 AUD/MWh.",
        "Policies: scalar R=16, V46 SOC-release, constant R=15.80.",
    ], 0.75, 1.85, 7.2, 3.8, 15.5)
    # Right card with the reserve row equation.
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.2),
                                   Inches(1.85), Inches(4.4), Inches(3.6))
    shape.fill.solid(); shape.fill.fore_color.rgb = PALE
    shape.line.fill.background(); shape.shadow.inherit = False
    add_text(slide, "The only reserve-dependent row", 8.45, 2.05, 3.9, 0.3, 11, TEAL, True)
    add_text(slide, "(Δt / ηd) · Σ q_b  ≤  max(0, E − R(E))", 8.45, 2.5, 3.9, 0.4, 14, NAVY, True)
    add_text(slide, "Protected bands: p_b < 5,000 AUD/MWh.\nEverything else in the LP is unchanged.",
             8.45, 3.15, 3.8, 0.9, 12, DARK)
    add_text(slide, "Data: V27 panel 5 + complement 9. Reused; no fresh holdout; no FWER claim.",
             8.45, 4.45, 3.8, 0.9, 11, GRAY)
    add_text(slide, "Key consequence: the reserve row is the only channel through which R(E) can change the bid.",
             0.75, 5.65, 11.8, 0.5, 13, TEAL, True)
    add_footer(slide, idx)
    add_notes(slide, "The LP is a scenario mean-CVaR bid curve. The reserve row is the only place where the reserve policy enters. That is why the boundary-layer result is exact: all other constraints are fixed.")


def slide_economic(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Economic result", "The rule wins against R=16 — but the baseline matters")
    add_kpi(slide, 0.7, 1.75, 2.55, 1.35, "+147.2", "AUD/event vs R=16", NAVY)
    add_kpi(slide, 0.7, 3.25, 2.55, 1.35, "14/14", "event wins (13/13 informative)", TEAL)
    add_kpi(slide, 0.7, 4.75, 2.55, 1.35, "+21.0", "AUD/day; cluster CI [12.9, 30.6]", NAVY)
    add_picture_fit(slide, FIG / "fig1_economic.png", 3.6, 1.55, 9.0, 4.55)
    add_text(slide, "Operating gain, not a terminal mark. Terminal adjustment −13.3/event. Spike revenue exactly unchanged in the 14 historical events.",
             3.65, 6.25, 8.8, 0.55, 10.5, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The headline against R=16 is +147.2 AUD/event, 14/14, with a cluster-robust day interval entirely above zero. But the correct question is whether a tuned constant can do the same.")


def slide_constant(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Fine constant challenge", "Most of the gain is a lower reserve level")
    add_picture_fit(slide, FIG / "fig3_constant_challenge.png", 0.55, 1.55, 7.7, 4.6)
    add_kpi(slide, 8.55, 1.65, 3.9, 1.05, "R = 15.80", "best fine constant (panel five)", AMBER)
    add_text(slide, "83.2%", 8.55, 2.92, 2.8, 0.45, 23, NAVY, True, "Cambria")
    add_text(slide, "of panel gain", 8.55, 3.35, 3.4, 0.25, 10.5, GRAY)
    add_text(slide, "92.3%", 8.55, 3.68, 2.8, 0.45, 23, TEAL, True, "Cambria")
    add_text(slide, "of complement gain", 8.55, 4.11, 3.4, 0.25, 10.5, GRAY)
    add_text(slide, "90.1%", 8.55, 4.44, 2.8, 0.45, 23, NAVY, True, "Cambria")
    add_text(slide, "of total 14-event gain", 8.55, 4.87, 3.4, 0.25, 10.5, GRAY)
    add_text(slide, "Residual: +17.0 panel / +13.2 complement; 5/14 wins; day CI [−3.3, 8.0].",
             8.55, 5.35, 4.0, 0.75, 11.0, DARK)
    add_text(slide, "Panel day CVaR95 is better than the constant (−11.2 vs −61.2): a mean–tail tradeoff, not dominance.",
             8.55, 6.1, 4.0, 0.75, 10.0, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The tuned constant is the right benchmark. It captures 83.2% of the panel gain and 90.1% of the total gain. The residual feedback advantage is small and event-concentrated; the day interval includes zero. The 14/14 against R=16 is real but not evidence of adaptive superiority.")


def slide_boundary(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Boundary layer", "The effective intervention is a 0.44 MWh layer")
    add_text(slide, "δ = Pmax·Δt / ηd = 0.4392067575 MWh", 0.75, 1.65, 6.2, 0.4, 17, NAVY, True)
    add_text(slide, "V46 row redundant at 16.087841  ·  scalar at 16.439207", 0.75, 2.1, 7.0, 0.35, 13, TEAL, True)
    add_bullets(slide, [
        "Only reserve-dependent row: protected-band inventory.",
        "Equal effective allowance a_R(E) ⇒ identical feasible sets.",
        "V46 ≡ boundary-local slope −4, exactly on all 14 events.",
        "V46 and constant 15.80 cross at 16.05; rejoin at 16.239207.",
        "R(20)=0 is algebra, not the operational mechanism.",
    ], 0.75, 2.75, 5.8, 3.3, 13.5)
    add_picture_fit(slide, FIG / "fig2_allowance.png", 6.55, 1.65, 6.2, 4.2)
    add_text(slide, "The boundary layer is 2.20% of capacity. Outside it, the reserve row is identical in effect.",
             0.75, 6.2, 11.7, 0.4, 12, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The reserve row is the only place R(E) enters. The physical power row caps the protected-band inventory at delta. The effective constraint is the minimum of delta and E minus R. V46 is equivalent to a boundary-local policy; the line above 16.0878 cannot change bids.")


def slide_matched(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Matched-state audit", "Bids change exactly where the theory says")
    add_kpi(slide, 0.75, 1.75, 3.6, 1.3, "1,294 / 1,294", "boundary states differ", NAVY)
    add_kpi(slide, 0.75, 3.25, 3.6, 1.3, "0 / 18,194", "outside states differ", TEAL)
    add_kpi(slide, 0.75, 4.75, 3.6, 1.3, "0.0", "boundary-local revenue difference", AMBER)
    add_bullets(slide, [
        "19,488 matched states: same E, same market history.",
        "Boundary: mean +1.543 MW protected discharge; max +3.999 MW.",
        "Total charge/discharge unchanged; the rule reallocates into protected bands.",
        "Reserve shadow lower under the rule (mean −43.19 AUD/MWh).",
        "Exact equivalence on all 14 events: revenue, spike, cycles = 0.0.",
    ], 4.75, 1.8, 7.8, 4.8, 14.0)
    add_footer(slide, idx)
    add_notes(slide, "The matched-state audit isolates the reserve rule from accumulated SOC. At the same energy and history, only boundary states differ. The rule moves the same total discharge into protected low-price bands; it does not add total discharge.")


def slide_slope(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Slope sensitivity", "The slope matters only inside the layer")
    data = [
        ["Local policy", "Mean diff vs V46", "Max abs diff"],
        ["Slope −4", "0.000", "0.000"],
        ["Slope −3", "−27.154", "79.890"],
        ["Slope −5", "−10.448 (11/14 wins)", "424.659 (cliff)"],
        ["Slope −10", "−90.481", "1,929.665"],
        ["Full release", "−82.328", "1,878.829"],
    ]
    add_table(slide, data, 0.8, 1.8, 7.6, 3.5, [2.1, 2.8, 2.7], 12.5)
    add_text(slide, "Slope −5 wins 11 of 14 events but loses 424.66 AUD on the June 2025 cliff.",
             8.7, 1.9, 3.9, 1.2, 15, RED, True)
    add_text(slide, "The cliff is a boundary-layer intertemporal sensitivity, not a consequence of the region above 20 MWh.",
             8.7, 3.25, 3.9, 1.3, 12.5, DARK)
    add_text(slide, "Slope −4 is a compromise; the full-family empirical cliff begins at −4.5.",
             0.8, 5.7, 11.8, 0.4, 13, TEAL, True)
    add_footer(slide, idx)
    add_notes(slide, "Inside the layer the exact slope matters. Slope -5 is better on most events but catastrophic on the one cliff. This is why the zero-crossing at 20 is not the right explanation: the difference between -4 and -5 lives entirely in the boundary layer.")


def slide_advantage(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Long-term advantage", "Local shadow does not rank realized value")
    add_picture_fit(slide, FIG / "fig4_advantage.png", 0.5, 1.55, 8.0, 4.7)
    add_kpi(slide, 8.75, 1.65, 3.7, 1.15, "21 / 7", "positive / negative states", TEAL)
    add_kpi(slide, 8.75, 3.0, 3.7, 1.15, "−0.098", "Spearman(shadow, advantage)", RED)
    add_text(slide, "+833.9", 8.75, 4.4, 1.3, 0.4, 20, TEAL, True, "Cambria")
    add_text(slide, "vs −584.5", 10.1, 4.4, 1.6, 0.4, 20, RED, True, "Cambria")
    add_text(slide, "two interventions in the same cluster event,\nboth with positive shadow",
             8.75, 4.9, 3.8, 0.8, 10.5, GRAY)
    add_text(slide, "28 counterfactual states, selected from 100 action-differing boundary states.",
             0.75, 6.35, 11.8, 0.35, 10.5, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "This is the strongest RL result. We branch at the same state: take the V46 action for one interval, then follow the scalar policy. The reserve shadow is positive everywhere, but the realized one-step advantage is negative in 7 of 28 states. Spearman is -0.098. A local dual is not a long-term value.")


def slide_decision(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Decision-point gate", "A diagnostic, not a deployable controller")
    add_text(slide, "Gate: cleared action differs  ∧  95% LCB on advantage > 0  ∧  shadow > 0",
             0.75, 1.7, 11.8, 0.45, 16, NAVY, True)
    add_kpi(slide, 0.75, 2.55, 3.5, 1.2, "−12.74", "normal 95% LCB (AUD)", RED)
    add_kpi(slide, 4.55, 2.55, 3.5, 1.2, "−31.20", "t 95% LCB (AUD)", RED)
    add_kpi(slide, 8.35, 2.55, 3.5, 1.2, "28 / 28", "shadow positive (no discrimination)", AMBER)
    add_text(slide, "What would be needed", 0.75, 4.1, 5.0, 0.35, 15, TEAL, True)
    add_bullets(slide, [
        "Repeated or within-state counterfactuals.",
        "Hierarchical advantage model with state and event uncertainty.",
        "Calibration/validation split and a pre-registered gate.",
    ], 0.75, 4.55, 11.8, 1.7, 14)
    add_text(slide, "The 28-state audit is a negative feasibility check, not a trained policy.",
             0.75, 6.35, 11.8, 0.4, 12, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The obvious gate does not work yet. The shadow condition is satisfied everywhere, the pooled lower bound is negative, and each state has one counterfactual. A real controller needs repeated data, a calibrated lower bound, and held-out validation.")


def slide_representability(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Representability", "Can one common V rationalize the policy?")
    add_text(slide, "Reduced 3-state, risk-neutral", 0.75, 1.75, 5.5, 0.35, 15, NAVY, True)
    add_text(slide, "Slacks: 17.58 / 10.22 / 6.56 AUD  →  nonrepresentable", 0.75, 2.15, 5.8, 0.4, 13, RED, True)
    add_text(slide, "Single-state full CVaR/charging", 0.75, 3.0, 5.5, 0.35, 15, NAVY, True)
    add_text(slide, "0.000 slack; the repaired forward LP reproduces the bid with <3×10⁻⁸ AUD objective regret. A valid single-state certificate.",
             0.75, 3.4, 5.6, 1.35, 12.5, DARK)
    add_text(slide, "Controlled joint 3-state full CVaR/charging", 0.75, 4.9, 6.2, 0.35, 15, NAVY, True)
    add_text(slide, "No representable case in 18; 13/18 converged certificates, 5/18 unconverged. Robust: 49/63 converged, 14/63 unconverged, 0 representable.",
             0.75, 5.3, 5.8, 1.05, 12.5, RED, True)
    add_picture_fit(slide, FIG / "fig5_representability.png", 6.7, 1.65, 6.0, 4.5)
    add_text(slide, "A bid can look rationalizable in isolation while the inventory-dependent family may fail to be representable by one common V.",
             0.75, 6.45, 11.8, 0.4, 11, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The single-state full model is representable once the supporting-hyperplane reconstruction is repaired; the old 5 MW mismatch was a reconstruction bug. The joint test is the controlled one: same three energies, one common V. No tested configuration is representable; 13/18 are converged certificates and 5/18 are unconverged. Across seven initializations and three caps, 49/63 are converged and 14/63 unconverged. Representability is a family property, and the joint claim is qualified by the unconverged runs.")


def slide_meaning(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "What it means", "Three questions, three different answers")
    labels = [
        ("Constraint relevance", "A tiny boundary layer changes feasible bids.", TEAL),
        ("Long-term value", "A cleared action can still lose money.", RED),
        ("Representability", "A family can fail even when one bid passes KKT.", NAVY),
    ]
    for i, (head, body, color) in enumerate(labels):
        x = 0.75 + i * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x),
                                       Inches(1.8), Inches(3.75), Inches(2.2))
        shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
        shape.line.fill.background(); shape.shadow.inherit = False
        add_text(slide, head, x + 0.25, 2.0, 3.2, 0.5, 17, color, True)
        add_text(slide, body, x + 0.25, 2.65, 3.2, 1.1, 13, DARK)
    # Pipeline
    stages = ["constraint\nchange", "feasible\naction", "realized\naction", "long-term\nvalue"]
    for i, text in enumerate(stages):
        x = 1.1 + i * 3.0
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x),
                                       Inches(4.7), Inches(2.2), Inches(0.9))
        shape.fill.solid(); shape.fill.fore_color.rgb = NAVY if i < 3 else AMBER
        shape.line.fill.background()
        tf = shape.text_frame; tf.word_wrap = True
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        run = p.add_run(); run.text = text; run.font.size = Pt(12); run.font.bold = True
        run.font.color.rgb = WHITE; run.font.name = "Calibri"
        if i < 3:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.3),
                                           Inches(5.0), Inches(0.6), Inches(0.3))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = GRAY
            arrow.line.fill.background()
    add_text(slide, "Each arrow can fail. The project supplies diagnostics, not a deployable controller.",
             0.75, 6.15, 11.8, 0.4, 12, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The synthesis: constraint relevance, realized action, long-term value, and representability are separate. A method needs all four. This project provides the diagnostics and a negative feasibility result, not a controller.")


def slide_cvar(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "CVaR certificate", "The reduced-model extension is certified")
    add_kpi(slide, 0.75, 1.8, 4.4, 1.4, "18.1905", "finite 17-candidate value (AUD)", GRAY)
    add_kpi(slide, 0.75, 3.45, 4.4, 1.4, "24.7065", "continuous value (AUD)", NAVY)
    add_text(slide, "bracket [24.7065155467, 24.7065155772], width 3.05×10⁻⁸ AUD",
             5.55, 2.2, 6.8, 0.4, 12, TEAL, True)
    add_text(slide, "The old q=(0,0.57,0,0,0,5) / 315.09 AUD witness is invalid and withdrawn.",
             5.55, 3.0, 6.8, 0.5, 13, RED, True)
    add_text(slide, "Actual worst continuous bid: q=(0,0.57,4.43,0,0,5) at E=4.",
             5.55, 3.65, 6.8, 0.4, 12, DARK)
    add_text(slide, "Scope: three scenarios, two energies, six bands, mean-CVaR β=0.5, α=0.2. Not full-market.",
             0.75, 5.35, 11.8, 0.5, 11.5, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The finite 18.19 is a lower bound; the continuous reduced-model value is 24.7065 with a 3e-8 bracket. The earlier 315.09 witness was wrong. This is a reduced-model certificate, not a full-market claim.")


def slide_negative(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Negative results", "What fails, and what we do not claim")
    add_text(slide, "What fails out-of-sample", 0.75, 1.7, 5.5, 0.35, 15, RED, True)
    add_bullets(slide, [
        "Threshold 627/1500: +1,568 in-sample, −985 on complement.",
        "Window 85–5,000: 103 panel, 170 complement (below 173).",
        "Floors 2/4/8: identical to base.",
        "Curvature and gate-passers: no promotion.",
        "Baseline-anchored hybrids: panel −229 to −328.",
        "Delayed spike: −1,636 vs scalar at 24 h.",
        "Decision-point gate: not calibrated.",
        "Joint representability: 13/18 converged, 5/18 unconverged.",
    ], 0.75, 2.15, 6.1, 4.0, 12.5)
    add_text(slide, "What we do not claim", 7.1, 1.7, 5.2, 0.35, 15, TEAL, True)
    add_bullets(slide, [
        "No fresh holdout; no FWER correction.",
        "No universal spike-safety theorem.",
        "No adaptive-controller superiority.",
        "No full-market continuous CVaR certificate.",
        "No decision-point controller.",
        "No representability ⇒ profitability claim.",
    ], 7.1, 2.15, 5.4, 4.0, 12.5)
    add_footer(slide, idx)
    add_notes(slide, "The negative results are part of the contribution. The threshold trap is especially clear: it looks excellent in-sample and loses badly on the complement. The delayed spike is a real tail cost, not a first-spike failure.")


def slide_conclusion(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid(); bg.fore_color.rgb = NAVY
    add_text(slide, "CONCLUSION", 0.8, 0.6, 4.0, 0.3, 11,
             RGBColor(0x9F, 0xD8, 0xE8), True)
    add_text(slide, "The reserve rule is real.\nThe adaptive-superiority story is not.",
             0.8, 1.1, 11.5, 1.4, 30, WHITE, True, "Cambria")
    add_bullets(slide, [
        "V46 beats R=16 by +147.2 AUD/event, 14/14.",
        "The tuned constant R=15.80 captures 90.1% of the total gain.",
        "The effective intervention is a 0.4392 MWh boundary layer.",
        "Local shadow does not rank long-term advantage (Spearman −0.098).",
        "The joint family has no representable case (13/18 converged; 5/18 unconverged).",
        "Representability is not profitability.",
    ], 0.8, 3.0, 11.6, 2.7, 14.5, WHITE, RGBColor(0x9F, 0xD8, 0xE8), 6)
    add_text(slide, "511 tests passed  ·  provenance manifest regenerated  ·  tag v49.3.2",
             0.8, 6.55, 11.5, 0.3, 10.5, RGBColor(0xB8, 0xC4, 0xD6))
    add_notes(slide, "Final sentence: the historical economic gain is real against R=16, but most of it is a lower reserve level, the residual feedback advantage is small, the local dual does not rank value, and the joint family has no representable case in the tested configurations. We do not claim an adaptive controller.")


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_title(prs)
    slide_question(prs, 2)
    slide_model(prs, 3)
    slide_economic(prs, 4)
    slide_constant(prs, 5)
    slide_boundary(prs, 6)
    slide_matched(prs, 7)
    slide_slope(prs, 8)
    slide_advantage(prs, 9)
    slide_decision(prs, 10)
    slide_representability(prs, 11)
    slide_meaning(prs, 12)
    slide_cvar(prs, 13)
    slide_negative(prs, 14)
    slide_conclusion(prs, 15)
    prs.save(PPTX)
    print("wrote", PPTX, PPTX.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
