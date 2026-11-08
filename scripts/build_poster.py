"""Create a vector A1 landscape research poster from audited CSVs.

Edit this source to revise the poster; no controller results are recomputed.
"""
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A1, landscape
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf/solar-storage-poster.pdf"
W, H = landscape(A1)
INK, MUTED, GOLD, LINE = map(HexColor, ["#162c36", "#53666c", "#b96a19", "#cbd1cb"])
COLORS = ["#687b80", "#226b91", "#b96a19", "#267a62"]
NAMES = ["Rule", "A · Point MPC", "B · Scenario MPC", "D · Value-selected ridge"]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUT), pagesize=(W, H), pageCompression=1)
    c.setTitle("Solar and battery decisions under uncertainty — IFT6162")
    c.setAuthor("Mohamed Samir")
    c.setFillColor(HexColor("#f7f5ee"))
    c.rect(0, 0, W, H, fill=1, stroke=0)

    def text(x, y, value, size=25, color=INK, bold=False):
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, y, value)

    def para(x, top, width, value, size=25, color=INK):
        style = ParagraphStyle("body", fontName="Helvetica", fontSize=size,
                               leading=size * 1.38, textColor=color, alignment=TA_LEFT)
        p = Paragraph(value, style)
        _, height = p.wrap(width, H)
        p.drawOn(c, x, top - height)
        return top - height

    def line(y):
        c.setStrokeColor(LINE)
        c.setLineWidth(1)
        c.line(85, y, W - 85, y)

    text(85, H - 85, "SOLAR × STORAGE   /   IFT6162 RESEARCH PROJECT", 22, MUTED, True)
    text(85, H - 185, "Forecast accuracy is not enough", 79, INK, True)
    text(85, H - 278, "for solar–battery decisions", 79, GOLD, True)
    para(85, H - 320, W - 170,
         "In two locked market periods, controller rankings reverse. Enabling reserve reduces realized value "
         "for every tested pipeline, even without activation. These are bounded model results, not a universal market claim.", 29)
    text(85, H - 440, "Mohamed Samir  ·  October 2026  ·  Historical Australian NEM data", 24, MUTED)
    line(H - 475)

    rows = list(csv.DictReader((ROOT / "reports/confirmatory/comparison.csv").open()))
    top = H - 530
    chart_w = 700
    for ix, (window, title, subtitle) in enumerate([
        ("december_confirmatory", "Point MPC wins December", "25–31 December 2025 · 7 days"),
        ("march_confirmatory", "Scenario MPC wins March", "15–28 March 2026 · 14 days"),
    ]):
        x = 85 + ix * 750
        text(x, top, title, 32, INK, True)
        text(x, top - 40, subtitle, 22, MUTED)
        data = [r for r in rows if r["window"] == window]
        maxval = max(float(r["on_stress_value_aud"]) for r in data) * 1.08
        left = x + 20
        bw = chart_w - 200
        for i, r in enumerate(data):
            y = top - 112 - i * 100
            text(left, y + 25, NAMES[i], 23)
            c.setFillColor(HexColor("#e8e7df"))
            c.rect(left, y - 19, bw, 27, stroke=0, fill=1)
            c.setFillColor(HexColor(COLORS[i]))
            c.rect(left, y - 19, bw * float(r["on_stress_value_aud"]) / maxval, 27, stroke=0, fill=1)
            text(left + bw + 14, y - 14, f"{float(r['on_stress_value_aud']):,.2f}", 22)
        text(left, top - 465, "0", 19, MUTED)
        text(left + bw - 95, top - 465, f"{maxval:,.0f}", 19, MUTED)
        para(x, top - 500, chart_w - 20, "AUD inventory-adjusted operating value. Reserve enabled, synthetic stress. Bars start at zero; scales differ by period.", 21, MUTED)

    x = 1590
    text(x, top, "Reserve: payments ≠ value", 31, INK, True)
    para(x, top - 45, W - x - 85, "Matched enabled minus disabled value, AUD. Same frozen pipeline; synthetic stress.", 23, MUTED)
    text(x, top - 170, "Controller", 21, MUTED, True)
    text(x + 280, top - 170, "December", 21, MUTED, True)
    text(x + 475, top - 170, "March", 21, MUTED, True)
    for i, method in enumerate(["rule", "A_point", "B_scenario", "D_value_ridge"]):
        y = top - 220 - i * 65
        text(x, y, ["Rule", "A · Point", "B · Scenario", "D · Value ridge"][i], 23)
        for j, window in enumerate(["december_confirmatory", "march_confirmatory"]):
            r = next(r for r in rows if r["window"] == window and r["method"] == method)
            text(x + 280 + j * 195, y, f"{float(r['reserve_effect_stress_aud']):,.2f}", 23, HexColor("#ae4937"))
    para(x, top - 470, W - x - 85, "Capacity cash is positive, but scheduling, wear and terminal inventory also change. Negative realized effects do not imply negative optimal value of reserve access.", 23)

    lower_top = 515
    line(lower_top + 42)
    colw = (W - 230) / 3
    x1, x2, x3 = 85, 85 + colw + 30, 85 + 2 * (colw + 30)
    text(x1, lower_top, "01 / Controlled experiment", 29, INK, True)
    para(x1, lower_top - 35, colw - 30,
         "<b>Plant:</b> 20 MW solar + 10 MW / 20 MWh battery; 15 MW connection; 95% efficiency each way.<br/>"
         "<b>Planning:</b> six-hour MILP horizon, five-minute replanning. A uses point ridge forecasts; B uses 8 joint scenarios + CVaR; D selects ridge strength by prior decision value.<br/>"
         "<b>Chronology:</b> local dates and selectors fixed before controller evaluation. 14 training days + 7 calibration days per block. No retuning on these outcomes.", 23)
    text(x2, lower_top, "02 / Accuracy and learning", 29, INK, True)
    para(x2, lower_top - 35, colw - 30,
         "In December, D improves energy-price MSE from <b>1,194.45 to 900.02</b> versus A, yet loses <b>AUD 1,034.90</b> in enabled/stress value. Same point planner and solar forecaster.<br/>"
         "This is a finite metric–value disagreement, not evidence that better forecasts generally cause losses. In March, B improves both.<br/>"
         "<b>SPO+:</b> the three-seed selector chooses initialization, equal to A. Zero new gradient updates; no trained-SPO+ advantage demonstrated.", 23)
    text(x3, lower_top, "03 / Evidence and limits", 29, INK, True)
    para(x3, lower_top - 35, colw - 30,
         "<b>24 executed runs · 72,576 intervals</b><br/>54,432 original solver records; physical and financial audits passed. Aliases are not extra runs.<br/>"
         "Assumed enabled reserve ≤4 MW; ideal delivery; constructed activation stress, not historical events. Observed solar may already be curtailed.<br/>"
         "No new intervals ≥AUD 1,000/MWh. Short blocks do not establish significance, commercial profit, emissions savings or a general winner. Market clearing and hardware compliance remain open.", 23)
    line(130)
    para(85, 110, W - 170,
         "Operating value = energy cash + reserve capacity cash − modeled wear + training-median terminal inventory change. "
         "Foundations: Li et al. (2024), arXiv:2402.19110 &amp; 2401.15853; Elmachtoub &amp; Grigas, arXiv:1710.08005. Data: AEMO.", 17, MUTED)
    text(85, 68, "V21 attribution: deterministic reserve guarantee + six controllers · the reserve dominates stress revenue; learning improves calm/worst-window balance.", 18, INK)
    text(85, 28, "Interactive results, dispatch replay, reserve selector and audit downloads: solar-battery-research-samir.starrymacaw7.chatgpt.site", 19, INK)
    c.linkURL("https://solar-battery-research-samir.starrymacaw7.chatgpt.site", (85, 22, W - 85, 51))
    c.showPage()
    c.save()
    print(OUT)


if __name__ == "__main__":
    main()
