"""Build the V49 A1 landscape scientific poster.

One system diagram, three evidence plots, conclusion-oriented captions and a
QR code to the interactive research site.  The PDF is rendered by Chrome so the
CSS grid, typography and SVG figures are preserved.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "reports/final"
HTML = FINAL / "poster.html"
PDF = FINAL / "poster.pdf"
WEBSITE_PDF = ROOT / "website/downloads/solar-storage-poster.pdf"

CSS = """
@page { size: 841mm 594mm; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  width: 841mm; height: 594mm; overflow: hidden;
  background: #f7f6f3; color: #1c1c1a;
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 5.4mm; line-height: 1.33;
}
.poster {
  width: 841mm; height: 594mm; padding: 11mm 13mm 9mm;
  display: grid; grid-template-rows: 65mm 1fr 32mm; gap: 5mm;
}
.header { display: grid; grid-template-columns: 1.35fr .95fr; gap: 10mm; }
.kicker {
  margin: 0 0 3.5mm; font-family: "DejaVu Sans Mono", monospace;
  font-size: 3.6mm; letter-spacing: .12em; text-transform: uppercase; color: #1f6f63;
}
h1 {
  margin: 0 0 3mm; font-family: "DejaVu Serif", Georgia, serif;
  font-size: 23mm; line-height: .96; letter-spacing: -.045em; font-weight: 500;
}
h1 em { color: #1f6f63; font-style: italic; }
.sub {
  margin: 0; font-size: 5.6mm; line-height: 1.35; color: #4f4d47;
  max-width: 138mm;
}
.metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4mm; align-self: end; }
.metric {
  border-top: .5mm solid #1c1c1a; padding-top: 3mm;
}
.metric strong {
  display: block; font-family: "DejaVu Serif", Georgia, serif;
  font-size: 9.5mm; line-height: 1; letter-spacing: -.035em; font-weight: 500;
}
.metric span { display: block; margin-top: 2mm; font-size: 3.6mm; line-height: 1.35; color: #6e6c65; }
.cols { display: grid; grid-template-columns: 1.02fr 1.12fr .96fr; gap: 5mm; min-height: 0; }
.col { display: flex; flex-direction: column; gap: 5mm; min-height: 0; height: 100%; }
.panel {
  background: #ffffff; border: .35mm solid #e6e2d9; border-radius: 2mm;
  padding: 5mm 5.5mm; overflow: hidden;
}
.panel.grow { flex: 1 1 auto; display: flex; flex-direction: column; min-height: 0; }
.panel.grow .figure { flex: 1 1 auto; min-height: 0; object-fit: contain; }
.panel.grow svg.figure { width: 100%; height: 100%; }
.col:first-child .panel:nth-child(1) { flex: 0 0 145mm; }
.col:first-child .panel:nth-child(2) { flex: 0 0 62mm; }
.col:first-child .panel:nth-child(3) { flex: 0 0 115mm; }
.col:first-child .panel:nth-child(4) { flex: 0 0 65mm; }
.col:first-child .panel:nth-child(5) { flex: 1 1 auto; }
.col:first-child .panel:nth-child(3),
.col:first-child .panel:nth-child(4),
.col:first-child .panel:nth-child(5) { display: flex; flex-direction: column; justify-content: center; }
.takeaway-text { font-family: "DejaVu Serif", Georgia, serif; font-size: 8.2mm; line-height: 1.03; letter-spacing: -.02em; margin: 0 0 2mm; }
.takeaway-sub { font-size: 4.4mm; color: #6e6c65; margin: 0; }
.panel.tight p { font-size: 5.0mm; }
.panel.tight { padding: 4.5mm 5mm; }
.panel h2 {
  margin: 0 0 2mm; font-family: "DejaVu Serif", Georgia, serif;
  font-size: 7mm; line-height: 1.08; letter-spacing: -.02em; font-weight: 500;
}
.panel h3 {
  margin: 0 0 1.5mm; font-family: "DejaVu Sans Mono", monospace;
  font-size: 3.4mm; line-height: 1.3; letter-spacing: .09em;
  text-transform: uppercase; color: #1f6f63;
}
.panel p { margin: 0 0 2mm; }
.panel p:last-child { margin-bottom: 0; }
.caption { color: #6e6c65; font-size: 3.7mm; line-height: 1.35; margin-top: 2mm; }
.figure { width: 100%; height: auto; display: block; }
.figure.border { border: .25mm solid #e6e2d9; background: #fff; }
.equation {
  margin: 2mm 0 0; padding: 2.5mm 3mm; background: #f1efe9;
  border-left: .8mm solid #1f6f63; font-family: "DejaVu Sans Mono", monospace;
  font-size: 3.9mm; line-height: 1.35;
}
.questions { display: grid; gap: 2.5mm; }
.q { display: grid; grid-template-columns: 8mm 1fr; gap: 2mm; }
.q b { font-family: "DejaVu Serif", Georgia, serif; font-size: 6.2mm; color: #b45f3c; line-height: 1; }
.q span { font-size: 4.7mm; line-height: 1.3; }
.callout {
  margin-top: 2mm; padding: 3mm; background: #f7eae3;
  border-left: .8mm solid #b45f3c; font-size: 4.4mm; line-height: 1.35;
}
.callout strong { color: #b45f3c; }
.table { width: 100%; border-collapse: collapse; font-size: 3.9mm; line-height: 1.3; }
.table th { text-align: left; padding: 1.8mm 1.6mm; border-top: .5mm solid #1c1c1a; border-bottom: .4mm solid #1c1c1a; font-size: 3.3mm; text-transform: uppercase; letter-spacing: .06em; }
.table td { padding: 1.8mm 1.6mm; border-bottom: .25mm solid #e6e2d9; vertical-align: top; }
.table td:first-child { width: 29%; font-weight: 600; }
.footer {
  border-top: .5mm solid #1c1c1a; padding-top: 3.5mm;
  display: grid; grid-template-columns: 1.6fr .9fr auto; gap: 8mm; align-items: start;
}
.footer p { margin: 0; font-size: 3.6mm; line-height: 1.4; color: #6e6c65; }
.footer strong { color: #1c1c1a; }
.qr { display: grid; grid-template-columns: 31mm 1fr; gap: 3mm; align-items: center; }
.qr img { width: 31mm; height: 31mm; display: block; }
.qr span { font-size: 3.2mm; line-height: 1.35; color: #6e6c65; }
.qr b { display: block; color: #1c1c1a; font-size: 3.6mm; margin-bottom: 1mm; }
"""

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>When More Freedom Costs Money — A1 poster</title>
<style>__CSS__</style></head>
<body>
<main class="poster">
  <header class="header">
    <div>
      <p class="kicker">IFT6162 · Final project · Mila / Université de Montréal</p>
      <h1>When More Freedom<br><em>Costs Money</em></h1>
      <p class="sub">Price-contingent battery reserve constraints, policy representability, and the gap between local shadow prices and long-term value.</p>
    </div>
    <div class="metrics">
      <div class="metric"><strong>+147.22</strong><span>AUD/event vs scalar R = 16<br>14 of 14 historical events</span></div>
      <div class="metric"><strong>90.1%</strong><span>of total gain captured by tuned constant R = 15.80</span></div>
      <div class="metric"><strong>−0.098</strong><span>Spearman: local shadow vs realized advantage, 28 states</span></div>
    </div>
  </header>

  <div class="cols">
    <section class="col">
      <article class="panel grow">
        <h3>01 / The control problem</h3>
        <h2>A bid is made before the price is known.</h2>
        <svg viewBox="0 0 520 205" class="figure" role="img" aria-label="Control diagram from trailing prices and inventory through a scenario LP to market clearing and the next state.">
          <defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#6e6c65"/></marker></defs>
          <rect x="4" y="18" width="150" height="58" rx="5" fill="#ffffff" stroke="#e6e2d9"/>
          <text x="14" y="40" font-size="12" fill="#6e6c65" font-family="Helvetica">KNOWN AT BID</text>
          <text x="14" y="60" font-size="15" fill="#1c1c1a" font-family="Helvetica">Trailing prices + Eₜ</text>
          <rect x="184" y="18" width="158" height="102" rx="5" fill="#e7f1ec" stroke="#1f6f63"/>
          <text x="195" y="40" font-size="12" fill="#1f6f63" font-family="Helvetica">DECISION</text>
          <text x="195" y="61" font-size="15" fill="#1c1c1a" font-family="Helvetica">Scenario</text>
          <text x="195" y="79" font-size="15" fill="#1c1c1a" font-family="Helvetica">mean-CVaR LP</text>
          <text x="195" y="97" font-size="12" fill="#4f5f5b" font-family="Helvetica">6 discharge + 4 charge</text>
          <text x="195" y="112" font-size="12" fill="#4f5f5b" font-family="Helvetica">bands</text>
          <rect x="372" y="18" width="144" height="58" rx="5" fill="#ffffff" stroke="#e6e2d9"/>
          <text x="382" y="40" font-size="12" fill="#6e6c65" font-family="Helvetica">UNKNOWN</text>
          <text x="382" y="60" font-size="15" fill="#1c1c1a" font-family="Helvetica">Market price</text>
          <rect x="372" y="112" width="144" height="58" rx="5" fill="#ffffff" stroke="#e6e2d9"/>
          <text x="382" y="134" font-size="12" fill="#6e6c65" font-family="Helvetica">OUTCOME</text>
          <text x="382" y="154" font-size="15" fill="#1c1c1a" font-family="Helvetica">Cleared dispatch</text>
          <path d="M154 47 H178" stroke="#6e6c65" stroke-width="1.2" marker-end="url(#a)"/>
          <path d="M342 55 H366" stroke="#6e6c65" stroke-width="1.2" marker-end="url(#a)"/>
          <path d="M342 82 C356 82 356 141 366 141" stroke="#6e6c65" stroke-width="1.2" fill="none" marker-end="url(#a)"/>
          <path d="M372 141 H330 V188 H79 V82" stroke="#b45f3c" stroke-width="1.2" stroke-dasharray="5 4" fill="none" marker-end="url(#a)"/>
          <text x="164" y="202" font-size="12" fill="#b45f3c" font-family="Helvetica">next state Eₜ₊₁</text>
        </svg>
        <p class="caption">The reserve row is the only place where R(E) enters the bid LP. The future price is outside the information set at submission time. Changing the constraint is not the same as changing the cleared action or earning money.</p>
      </article>

      <article class="panel tight">
        <h3>02 / Three questions</h3>
        <div class="questions">
          <div class="q"><b>01</b><span>Does R(E) change the <strong>feasible bid</strong>?</span></div>
          <div class="q"><b>02</b><span>Does the changed bid <strong>clear</strong> at the realized price?</span></div>
          <div class="q"><b>03</b><span>Does the cleared action improve <strong>long-term value</strong>?</span></div>
        </div>
        <div class="equation">E<sub>t+1</sub> = E<sub>t</sub> + η<sub>c</sub>c<sub>t</sub>Δt − d<sub>t</sub>Δt/η<sub>d</sub><br>(Δt/η<sub>d</sub>) Σ<sub>p&lt;5000</sub>q<sub>b</sub> ≤ max(0, E<sub>t</sub>−R(E<sub>t</sub>))</div>
      </article>

      <article class="panel tight">
        <h3>03 / What learning contributed</h3>
        <p>Learned critics, SPO+ selection and cross-entropy search were tested as controlled comparisons. None established a robust improvement over the tuned constant.</p>
        <table class="table">
          <tr><th>Method</th><th>Outcome</th></tr>
          <tr><td>Learned critic</td><td>No robust gain over tuned R = 15.80</td></tr>
          <tr><td>SPO+ selector</td><td>Equals the point-MPC alias</td></tr>
          <tr><td>Cross-entropy</td><td>Repositioned after the constant challenge</td></tr>
        </table>
        <p><strong>The useful result is diagnostic:</strong> a local optimization signal can be positive while the long-run intervention loses money. That motivates certificate-guided boundary interventions, not another reserve sweep.</p>
        <div class="callout"><strong>Open question:</strong> can a learner identify economically worthwhile departures from a strong constrained reference policy, with verifiable feasibility and controlled downside risk?</div>
      </article>

      <article class="panel tight">
        <h3>Evidence base</h3>
        <p><strong>14</strong> historical V27 events; <strong>19,488</strong> matched states; <strong>1,294</strong> bid differences; <strong>100</strong> cleared-action differences; <strong>28</strong> audited counterfactuals.</p>
        <p>Interactive replay: 3 events × 3 policies × 2,016 five-minute intervals from saved runs.</p>
      </article>

      <article class="panel tight">
        <p class="takeaway-text">Constraint relevance ≠ cleared action ≠ long-term value.</p>
        <p class="takeaway-sub">Representability is a fourth, separate question. A local signal is not a policy improvement.</p>
      </article>
    </section>

    <section class="col">
      <article class="panel grow">
        <h3>04 / Where the constraint can matter</h3>
        <h2>An exact 0.4392 MWh layer.</h2>
        <img src="figures/poster_atlas.svg" class="figure" alt="Exact reserve boundary and decision funnel from 19,488 matched states to 28 audited counterfactuals.">
        <p class="caption">Effective allowance a<sub>R</sub>(E) = min{δ, max(0, E−R(E))}, δ = P<sub>max</sub>Δt/η<sub>d</sub> = 0.4392067575 MWh. V46 differs from R = 16 only on 16 &lt; E &lt; 16.439207. The funnel is the empirical consequence: 19,488 matched states → 1,294 differing bids → 100 differing cleared actions → 28 audited counterfactuals.</p>
      </article>

      <article class="panel grow">
        <h3>05 / Economic result</h3>
        <h2>Most of the gain is a lower reserve.</h2>
        <img src="figures/fig1_economic.png" class="figure" alt="Mean event gain over scalar R=16 for V46 and the tuned constant.">
        <p class="caption">V46 earns +147.22 AUD/event over R = 16, winning 14/14. Tuned R = 15.80 captures 83.2% of the panel gain, 92.3% of the complement and 90.1% of the total gain. The residual feedback advantage is +14.55 AUD/event, only 5/14 wins; the day-level cluster interval includes zero. The correct conclusion is a mean–tail tradeoff, not adaptive superiority.</p>
      </article>
    </section>

    <section class="col">
      <article class="panel grow">
        <h3>06 / Local shadow ≠ long-term value</h3>
        <h2>Same positive shadow. Opposite outcome.</h2>
        <img src="figures/poster_counterfactual.png" class="figure" alt="Counterfactual energy and cumulative advantage for t=443 and t=516.">
        <p class="caption">At the same state, both interventions have positive reserve shadow prices: +72.09 and +172.63 AUD/MWh. Realized advantages are −584.50 and +833.91 AUD. The shadow measures a local LP relaxation; the sign of the intervention depends on the remaining price path and the option value of stored energy.</p>
      </article>

      <article class="panel">
        <h3>07 / Representability is a family property</h3>
        <table class="table">
          <tr><th>Test</th><th>Result</th></tr>
          <tr><td>Reduced 3-state</td><td>Nonrepresentable; slacks 17.58 / 10.22 / 6.56 AUD</td></tr>
          <tr><td>Single-state full</td><td>Forward-verified; objective regret &lt; 3×10⁻⁸ AUD</td></tr>
          <tr><td>Joint 3-state full</td><td>No tested representable case; 13/18 converged certificates, 5/18 unconverged. Robust: 49/63 converged, 14/63 unconverged.</td></tr>
        </table>
        <p class="caption">A bid can look rationalizable in isolation while the inventory-dependent family is not representable by one common concave V. The joint claim is a fixed-weight numerical certificate, not a universal CVaR-subgradient theorem.</p>
      </article>

      <article class="panel tight">
        <h3>08 / Boundaries of the claim</h3>
        <p><strong>Reused panel.</strong> Fourteen historical events; the nine-event complement was not used for selection but is not a fresh holdout. No FWER claim.</p>
        <p><strong>Not claimed:</strong> adaptive-controller superiority; a universal spike-safety theorem; a full-market continuous CVaR certificate; or a deployable decision-point controller.</p>
        <p><strong>Prospective test:</strong> December 2026 remains frozen and pending. V48 is provenance only.</p>
      </article>
    </section>
  </div>

  <footer class="footer">
    <div>
      <p><strong>V49.3.2 · final course project.</strong> Retrospective simulation and reduced-model certificates.</p>
      <p style="margin-top:1.5mm">Mohamed Samir · November 2026 · IFT6162 Reinforcement Learning &amp; Optimal Control</p>
    </div>
    <div>
      <p><strong>What survives:</strong> the exact boundary layer; the tuned-constant challenge; the shadow/advantage failure; and the family-level representability distinction.</p>
    </div>
    <div class="qr">
      <img src="figures/poster_qr.svg" alt="QR code to the interactive V49 research site">
      <span><b>Scan for the Boundary Lab</b>solar-battery-research-<br>samir.starrymacaw7.chatgpt.site</span>
    </div>
  </footer>
</main>
</body></html>
"""


def main() -> None:
    HTML.write_text(HTML_TEMPLATE.replace("__CSS__", CSS))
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
