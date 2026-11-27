"""Build the V49 A1 landscape scientific poster.

Six reading panels, three vector plots and an interactive-site QR code.
Rendered by Chrome so the CSS grid and vector figures are preserved.
"""

from __future__ import annotations

from poster_assets import qr_code
from poster_review_figures import main as build_figures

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

HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>When Does a Constraint Improve a Policy? — A1 poster</title>
<style>
@page { size: 841mm 594mm; margin: 0 }
* { box-sizing: border-box }
html,body { margin:0; padding:0; font-family: "DejaVu Sans",sans-serif; color:#18354a }
main { width:841mm; height:594mm; background:#eef3f5; padding:12mm; display:grid;
 grid-template-rows:90mm minmax(0,1fr) minmax(0,1fr) 47mm; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8mm }
.hero,footer { grid-column:1/-1; display:grid; align-items:center }
.hero { background:#112e43; color:#fff; grid-template-columns:1.45fr 1fr; padding:8mm 12mm; gap:14mm }
.hero h1 { font-size:21mm; line-height:1.01; letter-spacing:-.7mm; margin:2mm 0 3mm }
.hero .question { color:#bce7dc; font-size:6mm }
.hero .result { border-left:1mm solid #56cab0; padding-left:8mm; font-size:8mm; line-height:1.28 }
.hero .result strong { font-size:15mm; display:block; line-height:1.05; margin-bottom:3mm; color:#bce7dc }
small { font-size:4.8mm }
p { margin:0; font-size:6.15mm; line-height:1.33 }
article { background:#fff; border-top:1.4mm solid #087c72; padding:6.5mm 8mm;
 display:flex; flex-direction:column; gap:3.2mm; min-width:0 }
.label { color:#08736a; font-size:4.9mm; font-weight:700; letter-spacing:.43mm; text-transform:uppercase }
h2 { font-size:10.2mm; line-height:1.08; letter-spacing:-.32mm; margin:0 }
figure { margin:0; min-height:0; flex:1; position:relative }
figure img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain }
.note { font-size:5.45mm; color:#42596a }
.steps,.counts { display:grid; gap:3mm; flex:1; grid-auto-rows:1fr }
.step,.count { background:#edf5f6; padding:4mm 5mm; display:grid; grid-template-columns:1.1fr 2.4fr; gap:4mm; align-items:center }
.step b,.count b { color:#08736a; font-size:7mm }
.count b { font-size:13mm }
.step span,.count span { font-size:6.25mm; line-height:1.25 }
.callout { background:#e1f2ed; padding:3mm 4mm; font-size:5.5mm; line-height:1.3 }
.comparison { display:grid; grid-template-columns:1fr 1fr; gap:4mm }
.comparison div { padding:3mm 4mm; background:#edf5f6; font-size:5mm }
.comparison strong { font-size:9.7mm; display:block }
.decision .step { padding:2mm 4mm }
.decision .steps { gap:2mm }
.decision { gap:2.5mm }
.math { padding:2mm 3mm; background:#edf5f6; font-size:6.3mm; line-height:1.25 }
.math small { display:block; margin-top:1mm; font-size:5.1mm }
.model-note { font-size:5.35mm; line-height:1.25 }
.dynamics { font-size:7mm; font-weight:700; text-align:center; padding:2mm; background:#edf5f6 }
.bad { color:#a2412a } .good { color:#007b73 }
footer { background:#112e43; color:#fff; padding:4mm 8mm; grid-template-columns:1.18fr 1fr auto; gap:9mm }
footer p { font-size:5.4mm; line-height:1.27 }
footer strong { color:#bce7dc } footer a { color:#fff }
.qr { display:flex; align-items:center; gap:4mm }
.qr img { width:32mm; height:32mm; background:#fff; padding:1mm }
</style></head>
<body><main>
<header class="hero">
 <div><small>IFT6162 · Mila / Université de Montréal · Mohamed Samir</small>
 <h1>When does a constraint<br>improve a policy?</h1>
 <p class="question">Reserve limits, battery bids and the value of stored energy</p></div>
 <p class="result"><strong>90.1% of the gain</strong>A tuned fixed reserve captures most of the state-dependent rule’s gain over a 16 MWh reserve across 14 historical events.</p>
</header>

<article class="decision">
 <div class="label">1 · Decision</div>
 <h2>What does the battery decide?</h2>
 <p class="model-note"><b>Australian NEM · NSW1</b> · AEMO historical prices · 5 MW / 20 MWh battery · 5-minute dispatch · 48 trailing prices + 4 tail anchors.</p>
 <div class="steps" role="group" aria-label="Battery control loop from state to bid to cleared action">
  <div class="step"><b>State →</b><span>Stored energy E<sub>t</sub> and trailing prices inform each bid.</span></div>
  <div class="step"><b>Control →</b><span>The bid q sets quantities at six discharge and four charge prices.</span></div>
  <div class="step"><b>Disturbance →</b><span>Price clears c<sub>t</sub>, d<sub>t</sub>. ↺ Observe E<sub>t+1</sub> for the next bid.</span></div>
 </div>
 <p class="dynamics">E<sub>t+1</sub> = E<sub>t</sub> + η<sub>c</sub>c<sub>t</sub>Δt − d<sub>t</sub>Δt/η<sub>d</sub></p>
 <p class="math"><b>max<sub>q ∈ Q(R)</sub> E[G<sub>s</sub>] − β CVaR<sub>α</sub>(−G<sub>s</sub>)</b>
 <small>G<sub>s</sub> = C<sub>s</sub>(q) + V(E′<sub>s</sub>) is scenario cash plus continuation value. Q(R) imposes power, energy and reserve limits.</small></p>
 <p class="model-note">Scenario bid LP adapted from Yinjun-Wang &amp; Udell (2026), arXiv:2606.14050.</p>
 <p class="callout"><b>Earlier learned-critic experiment (<i>R</i> = 6 MWh)</b> A learned continuation value changed bids and dispatch. Against a hand-designed value with the same reserve, mean full-window gains were +619, +3,076 and −326 AUD across October, June and December (five training seeds per window).</p>
</article>

<article>
 <div class="label">2 · Geometry</div>
 <h2>Where can the rule change a bid?</h2>
 <p class="math"><b>R(E) = clip(16 − 4(E − 16)<sub>+</sub>, 0, 20)</b><br>
 a<sub>R</sub>(E) = min{δ, (E − R(E))<sub>+</sub>}, &nbsp; δ = P<sub>max</sub>Δt/η<sub>d</sub> ≈ 0.4392 MWh
 <small>a<sub>R</sub> is the effective allowance for discharge offered below AUD 5,000/MWh. (x)<sub>+</sub> = max(0, x).</small></p>
 <figure><img src="figures/poster_review_boundary.svg" alt="Effective allowance under the state-dependent and 16 MWh fixed reserve rules"></figure>
 <p class="note">The two limits differ only in the shaded layer. Above it, both allow the same maximum energy in those bands.</p>
</article>

<article>
 <div class="label">3 · Dispatch</div>
 <h2>How often does a bid change dispatch?</h2>
 <p>We compare the adaptive rule and the 16 MWh reserve at the same stored energy and market state.</p>
 <div class="counts">
  <div class="count"><b>19,488</b><span>Matched states evaluated</span></div>
  <div class="count"><b>1,294</b><span>States with different offers, all inside the boundary</span></div>
  <div class="count"><b>100</b><span>States with different cleared actions</span></div>
 </div>
 <p class="callout">A bid change reaches the battery only if the realized market price clears the affected offer.</p>
</article>

<article>
 <div class="label">4 · Economic comparison</div>
 <h2>A tuned constant closes most of the gap</h2>
 <div class="comparison"><div><strong>+147.22</strong>AUD/event vs fixed 16 MWh · 14/14 wins</div>
 <div><strong>+14.55</strong>AUD/event vs tuned 15.80 MWh · 5/14 wins</div></div>
 <figure><img src="figures/poster_review_events.svg" alt="Paired gains for the fourteen events under each baseline"></figure>
 <p class="note">One dot per event. Diamonds mark the means. 95% event-cluster bootstrap CI for mean daily residual gain: [−3.30, +8.04] AUD/day.</p>
</article>

<article>
 <div class="label">5 · Long-term value</div>
 <h2>Two positive shadow prices, opposite outcomes</h2>
 <p class="math"><b>J(π) = Σ<sub>t</sub> r<sub>t</sub><sup>π</sup> + p̄(E<sub>T</sub><sup>π</sup> − E<sub>0</sub>)</b><br>
 A = J(intervention) − J(reference)
 <small>r is interval cash after wear. p̄ marks terminal inventory.</small></p>
 <p class="note">Change one bid, then resume the reference policy. The shadow price measures a local relaxation. A includes the rest of the event.</p>
 <figure><img src="figures/poster_review_counterfactual.svg" alt="Inventory-adjusted value over the remainder of each counterfactual"></figure>
 <div class="comparison"><div><strong class="bad">−584.50 AUD</strong>Step 443 · local shadow +72.09 AUD/MWh</div>
 <div><strong class="good">+833.91 AUD</strong>Step 516 · local shadow +172.63 AUD/MWh</div></div>
</article>

<article>
 <div class="label">6 · Inverse optimization</div>
 <h2>Can one value function explain the rule?</h2>
 <p>Can one concave continuation value make all target bids optimal without the additional reserve row? Physical battery limits still apply.</p>
 <div class="steps">
  <div class="step"><b>One state</b><span>The tested bids can be recovered with state-specific values. Forward objective regret is below 3&nbsp;×&nbsp;10⁻⁸ AUD.</span></div>
  <div class="step"><b>Joint fit</b><span>49 of 63 runs yield fixed-weight certificates against a shared value function. Fourteen remain unresolved.</span></div>
 </div>
 <p class="callout">These results cover the tested weights in the downside-risk model. The full range of valid weights remains open.</p>
</article>

<footer>
 <p><strong>Who could use it?</strong><br>Utility-scale battery operators could use this to evaluate reserve settings. The adaptive rule gained AUD 14.55 per event over the tuned reserve in historical simulations. The uncertainty interval includes zero.</p>
 <p><strong>Scope</strong><br>14 reused historical events, price-taking simulation and idealized clearing. Prospective evaluation is excluded from these results. Scientific release V49.3.2.</p>
 <a class="qr" href="__SITE_URL__"><img src="figures/poster_qr.svg" alt="QR code to project website"><small>Scan for the interactive lab</small></a>
</footer>
</main></body></html>
"""


def main() -> None:
    build_figures()
    qr_code()
    HTML.write_text(HTML_TEMPLATE.replace("__SITE_URL__", SITE_URL))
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
    for target in (
        WEBSITE_PDF,
        ROOT / "deliverables/poster/poster.pdf",
        ROOT / "deliverables/website/downloads/solar-storage-poster.pdf",
        ROOT / "output/pdf/solar-storage-poster.pdf",
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PDF, target)
    print("wrote", PDF, PDF.stat().st_size, "bytes")
    print("copied", WEBSITE_PDF)


if __name__ == "__main__":
    main()
