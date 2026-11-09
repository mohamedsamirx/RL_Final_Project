"""Build the V21 A1 research poster from audited CSVs.

The poster is a one-page vector PDF.  It presents the reserve guarantee, the
six-controller learning-versus-optimization attribution, and the reserve-level
learning-premium sweep.  No controller is executed or fitted here.
"""

from __future__ import annotations

from pathlib import Path
import json

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A1, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf/solar-storage-poster.pdf"
W, H = landscape(A1)

INK = HexColor("#162c36")
MUTED = HexColor("#53666c")
GOLD = HexColor("#b96a19")
LINE = HexColor("#cbd1cb")
PAPER = HexColor("#f7f5ee")
PANEL = HexColor("#fffdf7")
RED = HexColor("#ae4937")
BLUE = HexColor("#226b91")
GREEN = HexColor("#267a62")
GRAY = HexColor("#687b80")

KIND_COLORS = {"fixed": GRAY, "hand": BLUE, "learned": GREEN}
KIND_LABELS = {"fixed": "Fixed threshold", "hand": "Hand value + LP", "learned": "Learned critic + LP"}
CONTROLLERS = [
    ("fixed_threshold_R0", "fixed", "R=0"),
    ("fixed_threshold_R6", "fixed", "R=6"),
    ("heuristic_value_R0", "hand", "R=0"),
    ("heuristic_value_R6", "hand", "R=6"),
    ("learned_critic_R0", "learned", "R=0"),
    ("learned_critic_R6", "learned", "R=6"),
]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(ROOT / "reports/v21_attribution/v21_summary.csv").set_index("controller")
    premium = pd.read_csv(ROOT / "reports/v21_reserve_sweep/v21_learning_premium.csv")
    reserve_payload = json.loads((ROOT / "website/reserve_data.json").read_text())
    reserve_trajectories = {
        float(item["reserve_mwh"]): item["trajectory"]
        for item in reserve_payload["reserves"]
    }

    c = canvas.Canvas(str(OUT), pagesize=(W, H), pageCompression=1)
    c.setTitle("When learning misses the spike — IFT6162")
    c.setAuthor("Mohamed Samir")
    c.setFillColor(PAPER)
    c.rect(0, 0, W, H, fill=1, stroke=0)

    def text(x, y, value, size=25, color=INK, bold=False):
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, y, value)

    def text_right(x, y, value, size=25, color=INK, bold=False):
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawRightString(x, y, value)

    def para(x, top, width, value, size=25, color=INK, leading=None):
        style = ParagraphStyle(
            "body",
            fontName="Helvetica",
            fontSize=size,
            leading=(leading or size * 1.38),
            textColor=color,
            alignment=TA_LEFT,
        )
        p = Paragraph(value, style)
        _, height = p.wrap(width, H)
        p.drawOn(c, x, top - height)
        return top - height

    def rule(y, x0=85, x1=W - 85, color=LINE, width=1.0, dash=None):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        if dash:
            c.setDash(dash)
        c.line(x0, y, x1, y)
        c.setDash()

    def panel(x, top, width, height):
        c.setFillColor(PANEL)
        c.setStrokeColor(LINE)
        c.setLineWidth(1)
        c.rect(x, top - height, width, height, fill=1, stroke=1)

    def fmt(value):
        return f"{value:,.0f}"

    def arrow(x1, y1, x2, y2, color, width=1.4):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        c.line(x1, y1, x2, y2)
        # small arrow head
        c.setFillColor(color)
        dx, dy = x2 - x1, y2 - y1
        length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        size = 7
        c.setStrokeColor(color)
        c.setFillColor(color)
        path = c.beginPath()
        path.moveTo(x2, y2)
        path.lineTo(x2 - ux * size + px * size * 0.5, y2 - uy * size + py * size * 0.5)
        path.lineTo(x2 - ux * size - px * size * 0.5, y2 - uy * size - py * size * 0.5)
        path.close()
        c.drawPath(path, fill=1, stroke=0)

    # ------------------------------------------------------------------ header
    text(85, H - 85, "SOLAR × STORAGE   /   IFT6162 RESEARCH PROJECT", 22, MUTED, True)
    text(85, H - 185, "When learning misses", 79, INK, True)
    text(85, H - 278, "the spike", 79, GOLD, True)
    text(85, H - 330, "Inventory-aware battery bidding under extreme electricity prices", 30, MUTED)
    para(
        85,
        H - 365,
        W - 170,
        "A six-band battery bid can hold energy back for rare high-price intervals. "
        "A controlled attribution separates the explicit reserve, scenario optimization, "
        "and learned inventory value across five Australian NEM windows.",
        27,
    )
    text(85, H - 465, "Mohamed Samir  ·  November 2026  ·  Historical Australian NEM data", 24, MUTED)
    rule(H - 500)

    # ------------------------------------------------------- top chart panels
    chart_top = H - 535
    chart_h = 430
    left_x, left_w = 85, 760
    mid_x, mid_w = 890, 720
    right_x, right_w = 1660, 640
    for x, w in ((left_x, left_w), (mid_x, mid_w), (right_x, right_w)):
        panel(x, chart_top, w, chart_h)

    # 1. risk-return scatter
    x0, y0 = left_x + 78, chart_top - 382
    x1, y1 = left_x + left_w - 24, chart_top - 92
    xmin, xmax = 24000.0, 46000.0
    ymin, ymax = 0.0, 190000.0

    def sx(value):
        return x0 + (value - xmin) / (xmax - xmin) * (x1 - x0)

    def sy(value):
        return y0 + (value - ymin) / (ymax - ymin) * (y1 - y0)

    text(left_x + 24, chart_top - 35, "Learning vs optimization", 31, INK, True)
    text(left_x + 24, chart_top - 66, "Stress total vs calm revenue  ·  R=0 and R=6", 20, MUTED)
    for value in (25000, 30000, 35000, 40000, 45000):
        xx = sx(value)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.7)
        c.line(xx, y0, xx, y1)
        text(xx, y0 - 24, f"{value/1000:.0f}k", 17, MUTED)
    for value in (0, 50000, 100000, 150000):
        yy = sy(value)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.7)
        c.line(x0, yy, x1, yy)
        text(x0 - 10, yy - 6, f"{value/1000:.0f}k", 17, MUTED)
    text((x0 + x1) / 2, y0 - 54, "Calm revenue (AUD)", 20, MUTED)
    c.saveState()
    c.translate(left_x + 22, (y0 + y1) / 2)
    c.rotate(90)
    text(0, 0, "Stress total (AUD)", 20, MUTED)
    c.restoreState()

    points = {}
    for controller, kind, reserve in CONTROLLERS:
        row = summary.loc[controller]
        points[controller] = (
            float(row["calm_total_dec_jul_nov"]),
            float(row["stress_gain_oct_jun"]),
            kind,
            reserve,
        )
    for kind in ("fixed", "hand", "learned"):
        pair = [(key, value) for key, value in points.items() if value[2] == kind]
        if len(pair) == 2:
            (_, a), (_, b) = pair
            arrow(sx(a[0]), sy(a[1]), sx(b[0]), sy(b[1]), KIND_COLORS[kind], 1.8)
    for controller, kind, reserve in CONTROLLERS:
        calm, stress, _, _ = points[controller]
        px, py = sx(calm), sy(stress)
        c.setFillColor(KIND_COLORS[kind])
        c.circle(px, py, 8, fill=1, stroke=0)
        if controller == "fixed_threshold_R0":
            text(px + 11, py - 20, "fixed R=0", 16, MUTED)
        elif controller == "fixed_threshold_R6":
            text(px + 11, py + 10, "fixed R=6", 16, MUTED)
        elif controller == "heuristic_value_R0":
            text(px + 11, py + 10, "hand R=0", 16, MUTED)
        elif controller == "heuristic_value_R6":
            text_right(px - 11, py + 10, "hand R=6", 16, MUTED)
        elif controller == "learned_critic_R0":
            text(px + 11, py + 10, "learned R=0", 16, MUTED)
        else:
            text(px + 11, py - 20, "learned R=6", 16, MUTED)
    # legend
    lx, ly = left_x + 24, chart_top - 355
    for index, kind in enumerate(("fixed", "hand", "learned")):
        c.setFillColor(KIND_COLORS[kind])
        c.circle(lx + index * 190, ly, 6, fill=1, stroke=0)
        text(lx + index * 190 + 12, ly - 6, KIND_LABELS[kind], 15, MUTED)

    # 2. learning premium vs reserve
    px0, py0 = mid_x + 78, chart_top - 370
    px1, py1 = mid_x + mid_w - 24, chart_top - 100
    pxmin, pxmax = -0.4, 8.4
    pymin, pymax = -3000.0, 14000.0

    def pxx(value):
        return px0 + (value - pxmin) / (pxmax - pxmin) * (px1 - px0)

    def pyy(value):
        return py0 + (value - pymin) / (pymax - pymin) * (py1 - py0)

    text(mid_x + 24, chart_top - 35, "The reserve substitutes for learning", 31, INK, True)
    text(mid_x + 24, chart_top - 66, "Learned critic minus hand value  ·  paired by seed", 20, MUTED)
    for value in (-2000, 0, 2000, 4000, 6000, 8000, 10000, 12000, 14000):
        yy = pyy(value)
        c.setStrokeColor(RED if value == 0 else LINE)
        c.setLineWidth(0.9 if value == 0 else 0.7)
        if value == 0:
            c.setDash(4, 3)
        c.line(px0, yy, px1, yy)
        c.setDash()
        text(px0 - 9, yy - 6, f"{value/1000:+.0f}k" if value else "0", 16, MUTED)
    for level in range(0, 9, 2):
        xx = pxx(level)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.7)
        c.line(xx, py0, xx, py1)
        text(xx, py0 - 24, f"R={level}", 16, MUTED)
    text((px0 + px1) / 2, py0 - 54, "Reserve R (MWh)", 20, MUTED)
    c.saveState()
    c.translate(mid_x + 22, (py0 + py1) / 2)
    c.rotate(90)
    text(0, 0, "Premium (AUD)", 20, MUTED)
    c.restoreState()

    series = [
        ("premium_stress", GREEN, "Stress, Oct+Jun"),
        ("premium_five_window", BLUE, "Five-window mean"),
        ("premium_calm", GOLD, "Calm, Dec+Jul+Nov"),
    ]
    for column, color, _label in series:
        c.setStrokeColor(color)
        c.setFillColor(color)
        c.setLineWidth(2.0)
        last = None
        for row in premium.itertuples(index=False):
            point = (pxx(float(row.reserve_mwh)), pyy(float(getattr(row, column))))
            if last is not None:
                c.line(last[0], last[1], point[0], point[1])
            c.circle(point[0], point[1], 4.5, fill=1, stroke=0)
            last = point
    # direct labels at the left edge; no legend box over the plotted lines
    text(pxx(0) + 10, pyy(12730) + 9, "+12.7k stress", 15, GREEN, True)
    text(pxx(0) + 10, pyy(2316) + 9, "+2.3k mean", 15, BLUE, True)
    text(pxx(0) + 10, pyy(-1153) - 21, "-1.15k calm", 15, GOLD, True)
    text(pxx(8) - 58, pyy(2006) - 24, "+2.0k", 15, GREEN, True)
    text(pxx(8) - 58, pyy(453) - 24, "+0.45k", 15, BLUE, True)

    # 3. guarantee panel
    gx = right_x + 24
    text(gx, chart_top - 35, "What the reserve guarantees", 31, INK, True)
    text(gx, chart_top - 66, "A conditional inventory floor, not a spike promise", 20, MUTED)
    c.setFillColor(HexColor("#eef1eb"))
    c.rect(gx, chart_top - 135, right_w - 48, 50, fill=1, stroke=0)
    text(gx + 14, chart_top - 120, "(dt / eta_d) * sum_ordinary q_d,b  <=  max(0, E_t - R)", 18, INK, True)
    para(
        gx,
        chart_top - 165,
        right_w - 48,
        "If <b>E_t &gt;= R</b>, every clearing ordinary band is covered, no spike band clears, "
        "and charging is nonnegative, then <b>E_{t+1} &gt;= R</b>.",
        20,
    )
    para(
        gx,
        chart_top - 245,
        right_w - 48,
        "The floor protects inventory. It does not require any high-price quantity and does not "
        "create energy.",
        19,
        MUTED,
    )
    # mini table at R=6
    table_top = chart_top - 320
    text(gx, table_top, "At R=6", 22, INK, True)
    text(gx + 235, table_top, "Stress", 18, MUTED)
    text(gx + 355, table_top, "Calm", 18, MUTED)
    text(gx + 465, table_top, "Worst", 18, MUTED)
    rule(table_top - 10, gx, gx + right_w - 48, LINE, 0.8)
    for index, (controller, label) in enumerate(
        (("fixed_threshold_R6", "Fixed threshold"), ("learned_critic_R6", "Learned critic"))
    ):
        row = summary.loc[controller]
        y = table_top - 48 - index * 38
        text(gx, y, label, 18)
        text_right(gx + 300, y, fmt(row.stress_gain_oct_jun), 18)
        text_right(gx + 410, y, fmt(row.calm_total_dec_jul_nov), 18)
        text_right(gx + 520, y, fmt(row.worst_window), 18)

    # ------------------------------------------------------------ bottom text
    rule(655)
    lower_top = 610
    colw = (W - 230) / 3
    x1, x2, x3 = 85, 85 + colw + 30, 85 + 2 * (colw + 30)
    text(x1, lower_top, "01 / Model and experiment", 29, INK, True)
    bottom1 = para(
        x1,
        lower_top - 38,
        colw - 30,
        "<b>Plant:</b> 20 MW solar + 10 MW / 20 MWh battery; 15 MW connection; 95% efficiency each way.<br/>"
        "<b>Bid:</b> six-band scenario LP grounded by a hand-designed or learned concave inventory value. "
        "A deterministic row carves every ordinary-price band out of the reserve.<br/>"
        "<b>Dynamics:</b> E(t+1) = E(t) + eta_c c(t) dt - d(t) dt/eta_d; "
        "<b>Bellman:</b> V(t,E) = max_u { r(t) + gamma E[V(t+1,E')] }.<br/>"
        "<b>Evidence:</b> five windows, five learned seeds, 70 attribution + 105 sweep runs; zero infeasible intervals.",
        20,
    )
    text(x2, lower_top, "02 / What the attribution says", 29, INK, True)
    bottom2 = para(
        x2,
        lower_top - 38,
        colw - 30,
        "<b>The reserve dominates.</b> At the learned critic, R=6 raises stress from 38,458 to 151,325 AUD; "
        "at the fixed threshold it raises stress from 115,005 to 171,537 AUD.<br/>"
        "<b>Learning is valuable but substitutable.</b> The learned-critic stress premium over hand value falls "
        "from +12,730 AUD at R=0 to +2,006 AUD at R=8; the calm premium turns from -1,153 to +257 AUD "
        "(5/5 seeds).<br/>"
        "<b>Adaptive failure is credit assignment.</b> The one-step selector reaches 96.9% validation accuracy, "
        "but 1,747 of 1,800 labels are R=0. It lands between R=0 and R=2, far below fixed R=4/6/8.",
        21,
    )
    text(x3, lower_top, "03 / Limits and takeaway", 29, INK, True)
    bottom3 = para(
        x3,
        lower_top - 38,
        colw - 30,
        "<b>Limits:</b> five selected stress/calm windows, not an annual sample; exogenous prices; no NEMDE, "
        "FCAS or hardware compliance; no estimate of a long-run optimal reserve.<br/>"
        "<b>No universal winner:</b> the fixed threshold wins the stress-heavy mean but has ~27k calm and "
        "646 worst; the learned critic is balanced (37.9k calm, 1.7k worst at R=6).<br/>"
        "<b>V25.3 severe-validation retest:</b> with Feb 2025 in shield validation, the hand ladder earns "
        "+1,567 AUD/event over the tuned scalar (p=0.008; 18-controller Holm 0.133). Ten critics still choose "
        "the mild 2/2/1/0 ladder and lose 1,637 AUD/event; dual feedback is inert (26 of 2,304 updates) and "
        "−49 vs static. The gain is the hand shield, not learning or duals; the guarantee is band-conditional, "
        "not a total physical floor.<br/>"
        "<b>Takeaway:</b> learning improves ordinary inventory valuation; explicit protection is what makes "
        "the policy robust in rare high-consequence events, but the protection level is a frontier choice.",
        21,
    )

    # ------------------------------------------------------- October SOC strip
    soc_top = min(bottom1, bottom2, bottom3) - 14
    soc_h = 165
    panel(85, soc_top, W - 170, soc_h)
    text(109, soc_top - 24, "October 2026: stored energy before dispatch", 24, INK, True)
    text(109, soc_top - 44, "R=0 vs R=6 · shaded: price >= 5,000 AUD/MWh · five-minute NEM intervals (UTC+10)", 13, MUTED)
    soc_left, soc_right = 180, W - 110
    soc_plot_top = soc_top - 62
    soc_bottom = soc_top - 138
    n = len(reserve_trajectories[0.0])

    def soc_x(index):
        return soc_left + index / (n - 1) * (soc_right - soc_left)

    def soc_y(value):
        return soc_bottom + value / 20.0 * (soc_plot_top - soc_bottom)

    spike_start = None
    spike_groups = []
    for index, row in enumerate(reserve_trajectories[0.0]):
        is_spike = float(row["p"]) >= 5000.0
        if is_spike and spike_start is None:
            spike_start = index
        if not is_spike and spike_start is not None:
            spike_groups.append((spike_start, index))
            spike_start = None
    if spike_start is not None:
        spike_groups.append((spike_start, n))
    for start, end in spike_groups:
        c.setFillColor(RED)
        c.setFillAlpha(0.08)
        c.rect(soc_x(start), soc_bottom, max(2.0, soc_x(end) - soc_x(start)), soc_plot_top - soc_bottom, fill=1, stroke=0)
        c.setFillAlpha(1)
    for value in (0, 10, 20):
        yy = soc_y(value)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.7)
        c.line(soc_left, yy, soc_right, yy)
        text(soc_left - 9, yy - 4, str(value), 12, MUTED)
    c.setStrokeColor(GREEN)
    c.setLineWidth(1.0)
    c.setDash(5, 4)
    c.line(soc_left, soc_y(6.0), soc_right, soc_y(6.0))
    c.setDash()
    text_right(soc_right - 6, soc_y(6.0) - 13, "R = 6 MWh floor", 11, GREEN)
    for level, color, width in ((0.0, GRAY, 1.1), (6.0, GREEN, 1.6)):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        previous = None
        for index, row in enumerate(reserve_trajectories[level]):
            point = (soc_x(index), soc_y(float(row["e"])))
            if previous is not None:
                c.line(previous[0], previous[1], point[0], point[1])
            previous = point
    c.setFillColor(GRAY)
    c.circle(W - 350, soc_top - 30, 4.5, fill=1, stroke=0)
    text(W - 340, soc_top - 35, "R=0", 13, MUTED)
    c.setFillColor(GREEN)
    c.circle(W - 285, soc_top - 30, 4.5, fill=1, stroke=0)
    text(W - 275, soc_top - 35, "R=6", 13, MUTED)
    for index in range(0, n, 288):
        xx = soc_x(index)
        c.setStrokeColor(MUTED)
        c.setLineWidth(0.6)
        c.line(xx, soc_bottom, xx, soc_bottom - 3)
        text(xx, soc_bottom - 16, reserve_trajectories[0.0][index]["t"][5:10], 11, MUTED)

    # ------------------------------------------------------------------ footer
    rule(130)
    para(
        85,
        110,
        W - 170,
        "Operating value = energy cash + reserve capacity cash − modeled wear + terminal inventory mark. "
        "Foundations: Li et al. (2024), arXiv:2402.19110 &amp; 2401.15853; Elmachtoub &amp; Grigas, arXiv:1710.08005. "
        "Data: AEMO. Full reports: github.com/mohamedsamirx/RL_Final_Project.",
        16,
        MUTED,
    )
    text(
        85,
        28,
        "Interactive reserve selector and audited results: solar-battery-research-samir.starrymacaw7.chatgpt.site (owner access)",
        18,
        INK,
    )
    c.linkURL(
        "https://solar-battery-research-samir.starrymacaw7.chatgpt.site",
        (85, 22, W - 85, 48),
    )
    c.showPage()
    c.save()
    print(OUT)


if __name__ == "__main__":
    main()
