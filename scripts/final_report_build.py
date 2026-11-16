"""Build the final report HTML and PDF from Markdown."""

from __future__ import annotations

import base64
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "reports/final"
MD = FINAL / "final_report.md"
HTML = FINAL / "final_report.html"
PDF = FINAL / "final_report.pdf"

CSS = """
@page { size: A4; margin: 17mm 17mm 18mm 17mm; }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9.6pt;
       line-height: 1.42; color: #1f2937; max-width: none; }
h1 { font-family: "DejaVu Serif", Georgia, serif; font-size: 20pt;
     color: #1E2761; margin: 0 0 4pt 0; line-height: 1.15; }
h2 { font-family: "DejaVu Serif", Georgia, serif; font-size: 13pt;
     color: #1E2761; margin: 15pt 0 5pt 0; border-bottom: 1px solid #d1d5db;
     padding-bottom: 2pt; }
h3 { font-size: 10.8pt; color: #1C7293; margin: 11pt 0 3pt 0; }
p { margin: 3pt 0 6pt 0; text-align: justify; }
ul, ol { margin: 3pt 0 6pt 0; padding-left: 16pt; }
li { margin: 1.5pt 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt 0;
        font-size: 8.0pt; page-break-inside: avoid; table-layout: auto; }
th { background: #EAF2F7; color: #1E2761; text-align: left;
     padding: 3pt 4pt; border-bottom: 1px solid #9ca3af;
     white-space: nowrap; }
td { padding: 2.5pt 4pt; border-bottom: 0.5px solid #e5e7eb; vertical-align: top;
     white-space: nowrap; }
tr:nth-child(even) td { background: #fafafa; }
img { width: 100%; max-width: 168mm; height: auto;
      display: block; margin: 5pt auto 2pt auto; page-break-inside: avoid; }
em { color: #4b5563; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt;
       background: #f3f4f6; padding: 0 1.5pt; }
pre { background: #f3f4f6; padding: 6pt; font-size: 8.2pt; overflow-wrap: break-word;
      white-space: pre-wrap; }
blockquote { border-left: 3px solid #1C7293; margin: 6pt 0; padding: 2pt 8pt;
             color: #374151; background: #f8fafc; }
hr { border: none; border-top: 0.5px solid #d1d5db; margin: 10pt 0; }
a { color: #1C7293; text-decoration: none; }
.pagebreak { page-break-before: always; }
"""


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

    html_body = re.sub(r'src="([^"]+)"', embed, html_body)
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Final report</title><style>{CSS}</style></head><body>"
        f"{html_body}</body></html>"
    )
    HTML.write_text(html)
    print("wrote", HTML, len(html), "bytes")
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
