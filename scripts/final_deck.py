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

NAVY = RGBColor(0x1C, 0x1C, 0x1A)
TEAL = RGBColor(0x1F, 0x6F, 0x63)
AMBER = RGBColor(0xB4, 0x5F, 0x3C)
RED = RGBColor(0xB4, 0x5F, 0x3C)
GRAY = RGBColor(0x6E, 0x6C, 0x65)
LIGHT = RGBColor(0xF1, 0xEF, 0xE9)
PALE = RGBColor(0xF7, 0xF6, 0xF3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1C, 0x1C, 0x1A)
PAPER = RGBColor(0xF7, 0xF6, 0xF3)


def add_text(slide, text, x, y, w, h, size=16, color=DARK, bold=False,
             font="Helvetica Neue", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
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
        bullet.font.name = "Helvetica Neue"
        bullet.font.bold = True
        run = p.add_run()
        run.text = item
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = "Helvetica Neue"
    return box


def add_title(slide, section, title, dark=False):
    color = WHITE if dark else NAVY
    add_text(slide, section.upper(), 0.7, 0.38, 9.0, 0.28, 10.5,
             TEAL if not dark else RGBColor(0x9F, 0xD8, 0xE8), True)
    add_text(slide, title, 0.7, 0.66, 12.0, 0.9, 29, color, True, "Georgia")


def add_footer(slide, index, dark=False):
    color = RGBColor(0xB8, 0xC4, 0xD6) if dark else GRAY
    add_text(slide, "Co-Opt + Reserve Audit  ·  IFT6162 Final Project  ·  November 2026",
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
    run.font.name = "Georgia"
    p2 = tf.add_paragraph()
    p2.space_before = Pt(2)
    run2 = p2.add_run()
    run2.text = label
    run2.font.size = Pt(10)
    run2.font.color.rgb = GRAY
    run2.font.name = "Helvetica Neue"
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
                p.font.name = "Helvetica Neue"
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
    bg.fore_color.rgb = PAPER

    add_text(slide, "IFT6162  ·  REINFORCEMENT LEARNING & OPTIMAL CONTROL", 0.8, 0.55, 9.0, 0.3,
             10.5, TEAL, True, "Helvetica Neue")
    add_text(slide, "Learning to Co-Optimize\nSolar, Storage & Reserves.", 0.8, 1.05, 8.2, 2.0,
             39, NAVY, True, "Georgia")
    add_text(slide, "Value-function approximation, learned MPC, and reserve diagnostics\non real Australian NEM Energy + 4-FCAS markets",
             0.8, 3.15, 7.8, 1.15, 18, GRAY, False, "Helvetica Neue")
    add_text(slide, "20 MW PV + 20 MWh/10 MW BESS · 15 MW connection · 15 held-out NSW1 & SA1 windows (29,664 steps)",
             0.8, 4.55, 11.4, 0.4, 11, GRAY)
    add_text(slide, "Mohamed Samir  ·  Co-Opt + Boundary Audit  ·  November 2026  ·  github.com/mohamedsamirx/RL_Final_Project",
             0.8, 5.35, 11.4, 0.35, 10.5, TEAL, True)

    add_kpi(slide, 8.85, 1.35, 3.7, 1.2, "57.0% Bm", "Causal L-MPC+Vφ NSW1 (7/7 wins)", TEAL)
    add_kpi(slide, 8.85, 2.75, 3.7, 1.2, "0 / 29,664", "physical & FCAS violations", NAVY)
    add_kpi(slide, 8.85, 4.15, 3.7, 1.2, "+37,072", "SA1-Adapted N-ADP (8/8 vs ZS)", AMBER)
    add_notes(slide, "Final project: strictly causal joint 20 MW solar + 20 MWh/10 MW battery co-optimization in AEMO energy and 4 FCAS markets, paired with 5 MW standalone-battery reserve-boundary diagnostics.")


def slide_question(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Control Formulation · x_{t+1} = f(x_t, u_t, w_t)", "Joint Energy, Solar & 4-FCAS behind a 15 MW connection")
    cards = [
        ("01", "Causal State & Bids", "SOC E_t + 33 past-only features F_{t-1} choose 10 energy bands (c_t·d_t=0) + R6, L6, RReg, LReg (≤4 MW each)."),
        ("02", "Solar Recourse & Physics", "Online PV curtailment prevents neg-price losses; charging c_t expands behind-the-meter headroom 1-for-1."),
        ("03", "Why Myopic (H=1) Fails", "Greedy V=0 ignores option value & PV clipping, capturing only 7.4% of MILP benchmark (+10,777 AUD/win)."),
    ]
    for i, (num, head, body) in enumerate(cards):
        x = 0.7 + i * 4.15
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.85),
                                       Inches(3.75), Inches(3.25))
        shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
        shape.line.fill.background(); shape.shadow.inherit = False
        add_text(slide, num, x + 0.25, 2.05, 0.8, 0.45, 22, AMBER, True, "Georgia")
        add_text(slide, head, x + 0.25, 2.6, 3.2, 0.55, 17, NAVY, True)
        add_text(slide, body, x + 0.25, 3.25, 3.2, 1.65, 12.5, DARK)
    add_text(slide, "Hard Guarantee: Inverter trapezium + worst-case FCAS sustainment (δ_joint=0.877 MWh) ⇒ 0 violations across 29,664 steps.",
             0.7, 5.55, 11.8, 0.5, 14, TEAL, True)
    add_footer(slide, idx)
    add_notes(slide, "Formulated directly in the IFT6162 discrete-time control framework with strict separation of causal observations from clearing disturbances and exact sustainment guarantees.")


def slide_model(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Baselines & Learning Stack", "Same causal observations, physics & activations across every policy")
    add_bullets(slide, [
        "Stationary Diurnal SDP (Zheng et al. 2023): 288×21 periodic Bellman DP on pre-Feb 2025 data.",
        "Rolling MILP MPC (Li et al. 2024): H=36 steps, diurnal/persistence forecast + linear terminal mark.",
        "Residual Concave Neural-ADP Vφ (3 seeds): PAVA-concave value adjustments on discretized DP slopes.",
        "Causal Learned-MPC + Vφ: H=12 HistGBDT forecasts + Vφ(x_t, τ_{t+H}, E) (zero future leakage).",
        "5 MW standalone diagnostic model: 20 MWh/5 MW NSW1 LP, 52 scenarios, β=0.05, α=0.20.",
    ], 0.75, 1.75, 7.6, 4.1, 14.0)
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.6),
                                   Inches(1.75), Inches(4.05), Inches(3.9))
    shape.fill.solid(); shape.fill.fore_color.rgb = PALE
    shape.line.fill.background(); shape.shadow.inherit = False
    add_text(slide, "Training & Split Disclosure", 8.85, 1.95, 3.6, 0.3, 11.5, TEAL, True)
    add_text(slide, "Train: 44,064 steps\n(Sep 2024 – Jan 2025)", 8.85, 2.35, 3.6, 0.65, 13.5, NAVY, True)
    add_text(slide, "DP targets computed pre-85/15 split; 15 external windows (7 NSW1 + 8 SA1) are strictly disjoint.",
             8.85, 3.1, 3.55, 1.4, 11.5, DARK)
    add_text(slide, "29,664 Held-Out Steps:\n6 reused + Nov 5d NSW1 · 8 SA1",
             8.85, 4.65, 3.55, 0.75, 11, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "Fair apples-to-apples comparison across published baselines (MILP MPC and SDP), learned value/dynamics controllers, and the hindsight oracle.")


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
    add_text(slide, "83.2%", 8.55, 2.92, 2.8, 0.45, 23, NAVY, True, "Georgia")
    add_text(slide, "of panel gain", 8.55, 3.35, 3.4, 0.25, 10.5, GRAY)
    add_text(slide, "92.3%", 8.55, 3.68, 2.8, 0.45, 23, TEAL, True, "Georgia")
    add_text(slide, "of complement gain", 8.55, 4.11, 3.4, 0.25, 10.5, GRAY)
    add_text(slide, "90.1%", 8.55, 4.44, 2.8, 0.45, 23, NAVY, True, "Georgia")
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
    add_text(slide, "Adaptive row redundant at 16.087841  ·  scalar at 16.439207", 0.75, 2.1, 7.0, 0.35, 13, TEAL, True)
    add_bullets(slide, [
        "Only reserve-dependent row: protected-band inventory.",
        "Equal effective allowance a_R(E) ⇒ identical feasible sets.",
        "Adaptive rule ≡ boundary-local slope −4, exactly on 14 events.",
        "Adaptive rule and constant 15.80 cross at 16.05; rejoin 16.239.",
        "R(20)=0 is algebra, not the operational mechanism.",
    ], 0.75, 2.75, 5.8, 3.3, 13.5)
    add_picture_fit(slide, FIG / "fig2_allowance.png", 6.55, 1.65, 6.2, 4.2)
    add_text(slide, "The boundary layer is 2.20% of capacity. Outside it, the reserve row is identical in effect.",
             0.75, 6.2, 11.7, 0.4, 12, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "The reserve row is the only place R(E) enters. The physical power row caps the protected-band inventory at delta. The effective constraint is the minimum of delta and E minus R. The adaptive rule equals a boundary-local policy; the line above 16.0878 cannot change bids.")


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
    add_title(slide, "Held-Out 15-Window Benchmark", "Causal L-MPC + Vφ wins 7/7 NSW1 windows (57.0% Benchmark)")
    add_picture_fit(slide, FIG / "v50_controller_ladder.png", 0.55, 1.55, 8.2, 4.55)
    add_kpi(slide, 8.95, 1.65, 3.65, 1.15, "+79,792", "NSW1 Causal L-MPC+Vφ", TEAL)
    add_kpi(slide, 8.95, 2.95, 3.65, 1.15, "+15,798", "over Rolling MPC (7/7 wins)", NAVY)
    add_kpi(slide, 8.95, 4.25, 3.65, 1.15, "+11,385", "Vφ ablation gain (13/15)", AMBER)
    add_text(slide, "All 15 win (29,664 steps): Causal L-MPC+Vφ +47,844 (33.0%) · N-ADP +39,226 (12/15 vs SDP) · SA1 Adapted N-ADP #1 (+37,072, 8/8).",
             0.75, 6.25, 11.8, 0.55, 10.8, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "Across 7 held-out NSW1 windows, strictly causal Learned-MPC + V_phi beats Rolling MPC (+15,798 AUD/win, 7/7, CI [+2,437, +32,526]). Across all 15 windows, causal V_phi adds +11,385 (13/15, CI [+4,107, +20,590]) over linear-terminal L-MPC, and SA1 adaptation lifts N-ADP 8/8 (+18,678) to +37,072.")


def slide_advantage(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, "Long-term advantage", "Local shadow does not rank realized value")
    add_picture_fit(slide, FIG / "fig4_advantage.png", 0.5, 1.55, 8.0, 4.7)
    add_kpi(slide, 8.75, 1.65, 3.7, 1.15, "21 / 7", "positive / negative states", TEAL)
    add_kpi(slide, 8.75, 3.0, 3.7, 1.15, "−0.098", "Spearman(shadow, advantage)", RED)
    add_text(slide, "+833.9", 8.75, 4.4, 1.3, 0.4, 20, TEAL, True, "Georgia")
    add_text(slide, "vs −584.5", 10.1, 4.4, 1.6, 0.4, 20, RED, True, "Georgia")
    add_text(slide, "two interventions in the same cluster event,\nboth with positive shadow",
             8.75, 4.9, 3.8, 0.8, 10.5, GRAY)
    add_text(slide, "28 counterfactual states, selected from 100 action-differing boundary states.",
             0.75, 6.35, 11.8, 0.35, 10.5, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "This is the strongest diagnostic result. We branch at the same state: take the adaptive action for one interval, then follow the scalar policy. The reserve shadow is positive everywhere, but the realized one-step advantage is negative in 7 of 28 states. Spearman is -0.098. A local dual is not a long-term value.")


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
    add_title(slide, "Value Stacking & Verification", "Solar, FCAS & strictly causal verification checks")
    add_picture_fit(slide, FIG / "v50_value_stacking.png", 0.55, 1.55, 7.8, 4.4)
    add_kpi(slide, 8.6, 1.65, 3.95, 1.1, "+7,979 AUD/win", "Over battery-only+PV (+11.7%)", TEAL)
    add_kpi(slide, 8.6, 2.95, 3.95, 1.1, "52.0 MWh/win", "Clipped PV recovered (NSW1 L-MPC)", NAVY)
    add_kpi(slide, 8.6, 4.25, 3.95, 1.1, "533 passed", "Future-mutation causal & MILP checks", AMBER)
    add_text(slide, "4-FCAS adds +3,750 AUD/win in Causal L-MPC (+5,669 in NSW1); negative-price curtailment adds +4,850 AUD/win across 15 windows.",
             0.75, 6.2, 11.8, 0.45, 11, GRAY)
    add_footer(slide, idx)
    add_notes(slide, "Value stacking shows negative-price curtailment, clipped-solar charging behind the 15 MW connection, and 4-FCAS stacking, verified by limiting-case and end-to-end future-mutation causality tests.")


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
    bg.solid(); bg.fore_color.rgb = PAPER
    add_text(slide, "CONCLUSION · CO-OPT + BOUNDARY AUDIT", 0.8, 0.6, 5.5, 0.3, 11, AMBER, True, "Helvetica Neue")
    add_text(slide, "Causal value + MPC excels in-region;\nregional retraining & proofs explain why.",
             0.8, 1.05, 11.7, 1.4, 28, NAVY, True, "Georgia")
    add_bullets(slide, [
        "Causal L-MPC + Vφ captures 57.0% of Benchmark on 7 NSW1 windows (+79,792 AUD/win, 7/7 vs MPC).",
        "Controlled ablation attributes +11,385 AUD/win (13/15, +17,055 NSW1) to replacing linear mark with Vφ.",
        "Zero-shot SA1 favors MPC (+27,289); pre-2026 adaptation lifts N-ADP to #1 (+37,072, 8/8 vs zero-shot).",
        "All 29,664 intervals satisfy 0 constraint violations; 533 checks include end-to-end causality (≤1e-10).",
        "5 MW audit: R=15.80 captures 90.1%; local shadows Spearman −0.098; 13/18 & 49/63 inverse certificates.",
    ], 0.8, 2.85, 11.6, 3.0, 14.0, DARK, TEAL, 6)
    add_text(slide, "533 tests passed  ·  public repo: github.com/mohamedsamirx/RL_Final_Project  ·  mohamedsamirx.github.io/rl-final-project-site",
             0.8, 6.55, 11.5, 0.3, 10.5, GRAY)
    add_notes(slide, "Final synthesis: strictly causal Learned-MPC + concave V_phi delivers strong in-region NSW1 gains with zero violations, SA1 regional retraining lifts Neural-ADP to #1, and the 5 MW audit proves why local rules fail.")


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
