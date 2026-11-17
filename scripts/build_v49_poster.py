"""Build the V49 A1 landscape scientific poster.

Four scientific plots, one system diagram, conclusion captions and a QR code.
Rendered by Chrome so the CSS grid and vector figures are preserved.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "reports/final"
HTML = FINAL / "poster.html"
PDF = FINAL / "poster.pdf"
WEBSITE_PDF = ROOT / "website/downloads/solar-storage-poster.pdf"
SITE_URL = os.environ.get(
    "V49_SITE_URL", "https://mohamedsamirx.github.io/rl-final-project-site/"
).rstrip("/") + "/"

CSS = """
@page { size: 841mm 594mm; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  width: 841mm; height: 594mm; overflow: hidden;
  background: #f7f6f3; color: #1c1c1a;
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 4.9mm; line-height: 1.32;
}
.poster {
  width: 841mm; height: 594mm; padding: 9mm 12mm 7mm;
  display: grid; grid-template-rows: 61mm 1fr 27mm; gap: 4mm;
}
.header { display: grid; grid-template-columns: 1.35fr .95fr; gap: 8mm; border-bottom: .5mm solid #1c1c1a; padding-bottom: 3mm; }
.kicker { margin: 0 0 2.5mm; font-family: "DejaVu Sans Mono", monospace; font-size: 3.2mm; letter-spacing: .12em; text-transform: uppercase; color: #1f6f63; }
h1 { margin: 0 0 2mm; font-family: "DejaVu Serif", Georgia, serif; font-size: 19.5mm; line-height: .96; letter-spacing: -.045em; font-weight: 500; }
h1 em { color: #1f6f63; font-style: italic; }
.sub { margin: 0; font-size: 4.8mm; line-height: 1.3; color: #4f4d47; max-width: 136mm; }
.claim { margin: 0 0 3mm; font-size: 4.2mm; line-height: 1.35; color: #1c1c1a; }
.claim strong { color: #b45f3c; }
.metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 3mm; }
.metric { border-top: .5mm solid #1c1c1a; padding-top: 2mm; }
.metric strong { display: block; font-family: "DejaVu Serif", Georgia, serif; font-size: 8.5mm; line-height: 1; letter-spacing: -.03em; font-weight: 500; }
.metric span { display: block; margin-top: 1.5mm; font-size: 3.2mm; line-height: 1.3; color: #6e6c65; }
.cols { display: grid; grid-template-columns: .92fr 1.24fr 1.04fr; gap: 5mm; min-height: 0; }
.col { display: flex; flex-direction: column; gap: 4mm; min-height: 0; height: 100%; }
.panel { border-top: .5mm solid #d8d3c8; padding-top: 2.5mm; min-height: 0; }
.panel:first-child { border-top: 0; padding-top: 0; }
.panel h2 { margin: 0 0 1.5mm; font-family: "DejaVu Serif", Georgia, serif; font-size: 6.2mm; line-height: 1.06; letter-spacing: -.02em; font-weight: 500; }
.panel h3 { margin: 0 0 1.2mm; font-family: "DejaVu Sans Mono", monospace; font-size: 3.1mm; line-height: 1.2; letter-spacing: .08em; text-transform: uppercase; color: #1f6f63; }
.panel p { margin: 0 0 1.5mm; }
.panel p:last-child { margin-bottom: 0; }
.figure { width: 100%; height: auto; display: block; background: #fff; border: .25mm solid #e6e2d9; }
.caption { margin-top: 1.5mm; color: #6e6c65; font-size: 3.5mm; line-height: 1.32; }
.system { flex: 0 0 136mm; display: flex; flex-direction: column; }
.system svg { width: 100%; flex: 1 1 auto; min-height: 0; }
.equation { margin-top: 1.5mm; padding: 2mm 2.5mm; background: #f1efe9; border-left: .7mm solid #1f6f63; font-family: "DejaVu Sans Mono", monospace; font-size: 3.35mm; line-height: 1.35; }
.questions { display: grid; gap: 1.5mm; }
.q { display: grid; grid-template-columns: 6mm 1fr; gap: 1.5mm; }
.q b { font-family: "DejaVu Serif", Georgia, serif; font-size: 5.2mm; color: #b45f3c; line-height: 1; }
.q span { font-size: 4.25mm; line-height: 1.26; }
.table { width: 100%; border-collapse: collapse; font-size: 3.6mm; line-height: 1.25; }
.table th { text-align: left; padding: 1.2mm 1mm; border-top: .45mm solid #1c1c1a; border-bottom: .35mm solid #1c1c1a; font-size: 2.9mm; text-transform: uppercase; letter-spacing: .06em; }
.table td { padding: 1.2mm 1mm; border-bottom: .22mm solid #e6e2d9; vertical-align: top; }
.table td:first-child { width: 30%; font-weight: 600; }
.takeaway { margin-top: 1mm; padding: 2.5mm; background: #f7eae3; border-left: .8mm solid #b45f3c; }
.takeaway strong { display: block; font-family: "DejaVu Serif", Georgia, serif; font-size: 5.4mm; line-height: 1.08; color: #1c1c1a; font-weight: 500; }
.takeaway span { display: block; margin-top: 1mm; font-size: 3.5mm; color: #6e6c65; }
.footer { border-top: .5mm solid #1c1c1a; padding-top: 2.5mm; display: grid; grid-template-columns: 1.55fr 1fr auto; gap: 7mm; align-items: start; }
.footer p { margin: 0; font-size: 3.15mm; line-height: 1.35; color: #6e6c65; }
.footer strong { color: #1c1c1a; }
.qr { display: grid; grid-template-columns: 29mm 1fr; gap: 2.5mm; align-items: center; }
.qr img { width: 29mm; height: 29mm; display: block; }
.qr span { font-size: 2.9mm; line-height: 1.3; color: #6e6c65; }
.qr b { display: block; color: #1c1c1a; font-size: 3.2mm; margin-bottom: 1mm; }
"""

HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>When Does a Constraint Improve a Policy? — A1 poster</title><style>__CSS__</style></head>
<body><main class="poster">
  <header class="header">
    <div>
      <p class="kicker">IFT6162 · Final project · Mila / Université de Montréal</p>
      <h1>When Does a Constraint<br><em>Improve a Policy?</em></h1>
      <p class="sub">Battery bidding through the lenses of optimal control, inverse optimization, and long-term advantage.</p>
    </div>
    <div>
      <p class="claim"><strong>A constraint can change feasible bids without changing dispatch, and a profitable-looking discharge can destroy future value.</strong> We characterize both effects mathematically and empirically.</p>
      <div class="metrics">
        <div class="metric"><strong>0.4392</strong><span>MWh exact effective SOC boundary</span></div>
        <div class="metric"><strong>90.1%</strong><span>of total gain captured by tuned R = 15.80</span></div>
        <div class="metric"><strong>−0.098</strong><span>Spearman: shadow vs realized advantage</span></div>
      </div>
    </div>
  </header>

  <div class="cols">
    <section class="col">
      <article class="panel system">
        <h3>System / decision mechanics</h3>
        <svg viewBox="0 0 480 190" role="img" aria-label="Control diagram: trailing prices and inventory enter a scenario mean-CVaR LP, producing 6 discharge and 4 charge offers; market clearing uses an unknown price; battery dynamics update inventory.">
          <defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#6e6c65"/></marker></defs>
          <rect x="4" y="30" width="130" height="52" rx="4" fill="#ffffff" stroke="#e6e2d9"/>
          <text x="12" y="49" font-size="11" fill="#6e6c65" font-family="Helvetica">KNOWN AT BID</text>
          <text x="12" y="68" font-size="13" fill="#1c1c1a" font-family="Helvetica">Trailing prices + Eₜ</text>
          <rect x="160" y="26" width="144" height="84" rx="4" fill="#e7f1ec" stroke="#1f6f63"/>
          <text x="168" y="45" font-size="11" fill="#1f6f63" font-family="Helvetica">DECISION</text>
          <text x="168" y="63" font-size="13" fill="#1c1c1a" font-family="Helvetica">Scenario LP</text>
          <text x="168" y="78" font-size="10.5" fill="#4f5f5b" font-family="Helvetica">6 discharge · 4 charge</text>
          <text x="168" y="94" font-size="10.5" fill="#4f5f5b" font-family="Helvetica">mean − β CVaR</text>
          <rect x="330" y="30" width="130" height="52" rx="4" fill="#ffffff" stroke="#e6e2d9"/>
          <text x="338" y="49" font-size="11" fill="#6e6c65" font-family="Helvetica">UNKNOWN</text>
          <text x="338" y="68" font-size="13" fill="#1c1c1a" font-family="Helvetica">Market price</text>
          <rect x="330" y="112" width="130" height="52" rx="4" fill="#ffffff" stroke="#e6e2d9"/>
          <text x="338" y="131" font-size="11" fill="#6e6c65" font-family="Helvetica">OUTCOME</text>
          <text x="338" y="150" font-size="13" fill="#1c1c1a" font-family="Helvetica">Cleared dispatch</text>
          <path d="M134 56 H154" stroke="#6e6c65" stroke-width="1.1" marker-end="url(#a)"/>
          <path d="M304 56 H324" stroke="#6e6c65" stroke-width="1.1" marker-end="url(#a)"/>
          <path d="M304 92 C316 92 316 138 324 138" stroke="#6e6c65" stroke-width="1.1" fill="none" marker-end="url(#a)"/>
          <path d="M330 138 H290 V176 H69 V86" stroke="#b45f3c" stroke-width="1.1" stroke-dasharray="5 4" fill="none" marker-end="url(#a)"/>
          <text x="151" y="186" font-size="11" fill="#b45f3c" font-family="Helvetica">next state Eₜ₊₁</text>
        </svg>
        <div class="equation">E<sub>t+1</sub> = E<sub>t</sub> + η<sub>c</sub>c<sub>t</sub>Δt − d<sub>t</sub>Δt/η<sub>d</sub><br>max<sub>q∈Q(R)</sub> 𝔼[Π(q)] − β CVaR<sub>α</sub>(−Π(q))<br>(Δt/η<sub>d</sub>) Σ<sub>p&lt;5000</sub> q<sup>d</sup><sub>b</sub> ≤ (E<sub>t</sub>−R(E<sub>t</sub>))<sub>+</sub></div>
      </article>

      <article class="panel">
        <h3>What actually changes</h3>
        <div class="questions">
          <div class="q"><b>01</b><span>Does R(E) change the <strong>feasible bid</strong>?</span></div>
          <div class="q"><b>02</b><span>Does it change the <strong>cleared action</strong>?</span></div>
          <div class="q"><b>03</b><span>Does that action create <strong>long-term value</strong>?</span></div>
        </div>
        <p style="margin-top:1.5mm">Only <strong>100 of 19,488</strong> matched states alter cleared actions. All bid differences lie inside the boundary layer.</p>
      </article>

      <article class="panel">
        <h3>What learning contributed</h3>
        <table class="table">
          <tr><th>Method</th><th>Outcome</th></tr>
          <tr><td>Learned critic</td><td>No robust gain over tuned R = 15.80</td></tr>
          <tr><td>SPO+ selector</td><td>Equals the point-MPC alias</td></tr>
          <tr><td>Cross-entropy</td><td>Repositioned by the constant challenge</td></tr>
        </table>
        <p style="margin-top:1.5mm">The failure is informative: local optimization and long-horizon value are different objects.</p>
      </article>

      <article class="panel">
        <h3>Evidence base</h3>
        <p><strong>14</strong> historical events · <strong>19,488</strong> matched states · <strong>100</strong> cleared-action changes · <strong>28</strong> audited counterfactuals.</p>
        <p>Interactive replay: 3 events × 3 policies × 2,016 intervals. Full test suite: 521 passed.</p>
      </article>

      <article class="panel">
        <h3>Provenance</h3>
        <p>Reports V46/V47/V49 · audit <code>v49_3_2_audit.md</code> · exported site data <code>v49_data.json</code> · frozen code tag V49.3.2.</p>
      </article>

      <article class="panel">
        <h3>Conclusion</h3>
        <div class="takeaway"><strong>Constraint relevance ≠ economic advantage.</strong><span>Next question: can a learner identify worthwhile departures from a strong constrained reference policy, with verifiable feasibility and controlled downside risk?</span></div>
      </article>
    </section>

    <section class="col">
      <article class="panel">
        <h3>Plot A / exact geometry + actual bids</h3>
        <h2>A 0.4392 MWh layer controls where the rule differs.</h2>
        <img class="figure" src="figures/poster_boundary_bids.png" alt="Effective reserve boundary and actual optimizer bids for three controllers.">
        <p class="caption">A 0.4392 MWh inventory region completely determines where the V46 rule differs from R = 16. The right panel uses actual LP solutions at E = 16.10 MWh; the offers, not just the nominal allowance, change.</p>
      </article>

      <article class="panel">
        <h3>Plot B / all 14 paired events</h3>
        <h2>The apparent gain is mostly reserve calibration.</h2>
        <img class="figure" src="figures/poster_economic14.png" alt="All fourteen paired event gains versus two scalar baselines.">
        <p class="caption">V46 earns +147.22 AUD/event over R = 16, but tuned R = 15.80 captures 90.1% of the total gain. Against the tuned constant the residual is +14.55 AUD/event, with only 5/14 wins and a day-level interval containing zero.</p>
      </article>
    </section>

    <section class="col">
      <article class="panel">
        <h3>Plot C / full-horizon counterfactuals</h3>
        <h2>Positive shadow, opposite full-event value.</h2>
        <img class="figure" src="figures/poster_counterfactual.png" alt="Full-event counterfactual SOC and terminal-adjusted cumulative advantage for two interventions.">
        <p class="caption">Both interventions have positive reserve shadow prices: +72.09 and +172.63 AUD/MWh. Realized full-event advantages are −584.50 and +833.91 AUD. The cumulative endpoint includes the terminal inventory mark and matches the headline.</p>
      </article>

      <article class="panel">
        <h3>Plot D / inverse optimization</h3>
        <h2>Single-state rationalizability is not joint representability.</h2>
        <img class="figure" src="figures/poster_inverse.png" alt="Reduced, single-state and joint inverse certificate status.">
        <p class="caption">Reduced three-state slacks are 17.577 / 10.223 / 6.558 AUD. Single-state full certificates forward-verify with regret below 3×10⁻⁸ AUD. The joint family has no tested representable case: 13/18 converged, 5 unresolved; 49/63 robust converged, 14 unresolved. No universal CVaR theorem.</p>
      </article>
    </section>
  </div>

  <footer class="footer">
    <div>
      <p><strong>Limitations.</strong> Reused 14-event panel; complement is not a pristine holdout; no FWER claim. Price-taking, idealized clearing, simplified degradation. December 2026 prospective test frozen and pending. V48 provenance only.</p>
      <p style="margin-top:1.2mm">Mohamed Samir · November 2026 · V49.3.2 · report and code in the repository.</p>
    </div>
    <div>
      <p><strong>What survives.</strong> Exact boundary layer; tuned-constant challenge; local shadow failure; and the separation between single-state and joint policy representability.</p>
    </div>
    <div class="qr">
      <img src="figures/poster_qr.svg" alt="QR code to the interactive V49 research site">
      <span><b>Scan for the interactive lab</b>__SITE_URL_HTML__</span>
    </div>
  </footer>
</main></body></html>
"""


def main() -> None:
    display = SITE_URL.replace("https://", "").replace("http://", "").rstrip("/")
    if "github.io/" in display:
        owner, repo = display.split("github.io/", 1)
        display_html = f"{owner}github.io/<br>{repo}"
    else:
        display_html = display
    HTML.write_text(
        HTML_TEMPLATE.replace("__CSS__", CSS).replace("__SITE_URL_HTML__", display_html)
    )
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        raise SystemExit("Chrome is required to render the A1 poster")
    subprocess.run(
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
        check=True,
        capture_output=True,
        text=True,
        timeout=240,
    )
    WEBSITE_PDF.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PDF, WEBSITE_PDF)
    print("wrote", PDF, PDF.stat().st_size, "bytes")
    print("copied", WEBSITE_PDF)


if __name__ == "__main__":
    main()
