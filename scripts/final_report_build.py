"""Build the final report HTML and PDF from Markdown."""

from __future__ import annotations

import base64
import html
import re
import shutil
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "reports/final"
MD = FINAL / "final_report.md"
HTML = FINAL / "final_report.html"
PDF = FINAL / "final_report.pdf"

CSS = """
@page { size: A4; margin: 19mm 18mm 20mm 18mm; background: #fbfaf7; }
body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
       font-size: 10pt; line-height: 1.55; color: #1c1c1a;
       background: #fbfaf7; max-width: none; }
table.cover { width: 100%; border-collapse: collapse; background: #f7f6f3;
              page-break-after: always; }
table.cover > tbody > tr > td { border: 1px solid #e6e2d9;
              padding: 18mm 16mm 14mm 16mm; vertical-align: top; }
.cover-kicker { font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt;
                letter-spacing: .12em; text-transform: uppercase;
                color: #1f6f63; margin: 0 0 16mm 0; }
.cover h1 { font-family: "DejaVu Serif", Georgia, serif; font-size: 39pt;
            line-height: .98; letter-spacing: -.045em; color: #1c1c1a;
            margin: 0 0 9mm 0; font-weight: 500; }
.cover h1 em { color: #1f6f63; font-style: italic; }
.cover-sub { font-size: 13.5pt; line-height: 1.45; color: #2f3437;
             max-width: 152mm; margin: 0 0 12mm 0; }
.cover-metrics { width: 100%; border-collapse: collapse;
                 border-top: 1.2px solid #1c1c1a;
                 border-bottom: 1.2px solid #1c1c1a;
                 margin: 0 0 10mm 0; }
.cover-metrics td { width: 33.33%; padding: 6mm 4mm 6mm 0;
                    border-right: 1px solid #e6e2d9; vertical-align: top; }
.cover-metrics td + td { padding-left: 5mm; }
.cover-metrics td:last-child { border-right: none; }
.cover-metrics strong { display: block; font-family: "DejaVu Serif", Georgia, serif;
                        font-size: 24pt; line-height: 1; letter-spacing: -.035em;
                        color: #1c1c1a; font-weight: 500; }
.cover-metrics span { display: block; margin-top: 3mm; font-size: 8.2pt;
                      line-height: 1.4; color: #6e6c65; }
.cover-note { font-family: "DejaVu Sans Mono", monospace; font-size: 7.4pt;
              letter-spacing: .06em; text-transform: uppercase;
              color: #6e6c65; margin: 0 0 5mm 0; }
.cover-authors { font-size: 9pt; color: #2f3437; margin: 0; }
h1 { font-family: "DejaVu Serif", Georgia, serif; font-size: 24pt;
     color: #1c1c1a; margin: 0 0 6pt 0; line-height: 1.08;
     letter-spacing: -.025em; }
h2 { font-family: "DejaVu Serif", Georgia, serif; font-size: 17.5pt;
     color: #1c1c1a; margin: 22pt 0 8pt 0; padding-top: 9pt;
     border-top: 1px solid #d8d3c8; line-height: 1.15;
     letter-spacing: -.02em; }
h3 { font-size: 9.2pt; color: #1f6f63; margin: 13pt 0 4pt 0;
     text-transform: uppercase; letter-spacing: .07em; }
p { margin: 3pt 0 6pt 0; text-align: left; }
ul, ol { margin: 3pt 0 7pt 0; padding-left: 16pt; }
li { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 7pt 0 10pt 0;
        font-size: 8.2pt; page-break-inside: avoid; table-layout: fixed; }
th { background: transparent; color: #1c1c1a; text-align: left;
     padding: 4pt 4pt 3pt 4pt; border-top: 1.2px solid #1c1c1a;
     border-bottom: 1px solid #1c1c1a; text-transform: uppercase;
     letter-spacing: .05em; font-size: 7.4pt; }
td { padding: 3pt 4pt; border-bottom: .5px solid #e6e2d9;
     vertical-align: top; }
tr:nth-child(even) td { background: #fbfaf7; }
img { width: 100%; max-width: 164mm; height: auto;
      display: block; margin: 7pt auto 3pt auto; page-break-inside: avoid;
      border: 1px solid #e6e2d9; padding: 2mm; background: #ffffff; }
em { color: #4d4b45; }
p > em:only-child { color: #6e6c65; font-size: 8.4pt; line-height: 1.45; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.4pt;
       background: #f1efe9; color: #1c1c1a; padding: 0 1.5pt; }
pre { background: #f1efe9; color: #1c1c1a; padding: 7pt;
      font-size: 8.0pt; overflow-wrap: break-word; white-space: pre-wrap;
      border-left: 2px solid #1f6f63; }
blockquote { border-left: 2px solid #b45f3c; margin: 7pt 0;
             padding: 3pt 9pt; color: #2f3437; background: #f7eae3; }
hr { border: none; border-top: .5px solid #d8d3c8; margin: 12pt 0; }
a { color: #1f6f63; text-decoration: none; }
.pagebreak { page-break-before: always; }
"""


def add_colgroups(html_text: str) -> str:
    """Give Markdown tables explicit column widths.

    LibreOffice's HTML import otherwise distributes columns equally and can
    split short numeric headers.  Widths are proportional to the longest
    observed cell text, with a minimum for numeric columns.
    """
    def repl(match: re.Match) -> str:
        table = match.group(0)
        rows = re.findall(r"<tr>(.*?)</tr>", table, re.S)
        if not rows:
            return table
        widths: list[int] = []
        for row in rows:
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)
            if not widths:
                widths = [0] * len(cells)
            for i, cell in enumerate(cells[: len(widths)]):
                text = html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
                widths[i] = max(widths[i], min(len(text), 48))
        weights = [max(8, width + 6) for width in widths]
        total = sum(weights)
        cols = "".join(
            f'<col style="width:{100 * weight / total:.1f}%">'
            for weight in weights
        )
        return f"<table><colgroup>{cols}</colgroup>" + table[len("<table>") :]

    return re.sub(r"<table>.*?</table>", repl, html_text, flags=re.S)


def main() -> None:
    text = MD.read_text()
    html_body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "toc", "sane_lists"]
    )

    def embed(match: re.Match) -> str:
        src = match.group(1)
        path = (FINAL / src).resolve()
        if not path.exists():
            return match.group(0)
        blob = base64.b64encode(path.read_bytes()).decode("ascii")
        suffix = path.suffix.lower().lstrip(".")
        mime = "png" if suffix == "png" else "jpeg"
        return f'src="data:image/{mime};base64,{blob}"'

    html_body = add_colgroups(html_body)
    html_body = re.sub(r'src="([^"]+)"', embed, html_body)
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Learning to Co-Optimize Solar, Storage & Reserves — Final report</title><style>{CSS}</style></head><body>"
        f"{html_body}</body></html>"
    )
    HTML.write_text(html)
    print("wrote", HTML, len(html), "bytes")
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if chrome:
        result = subprocess.run(
            [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={PDF}",
                "--virtual-time-budget=7000",
                HTML.as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=240,
        )
        print(result.stdout.strip())
        print(result.stderr.strip())
    else:
        result = subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(FINAL), str(HTML)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        print(result.stdout.strip())
        print(result.stderr.strip())
    if PDF.exists():
        print("wrote", PDF, PDF.stat().st_size, "bytes")
    else:
        raise SystemExit("PDF conversion failed")


if __name__ == "__main__":
    main()
