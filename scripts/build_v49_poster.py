"""Build the V50 + V49 A1 landscape scientific poster.

Six reading panels combining:
- Joint Solar + Battery Energy & 4-FCAS Co-Optimization (x_{t+1} = f(x_t, u_t, w_t),
  published Rolling-MILP MPC & Stationary SDP baselines, Learned Neural-ADP &
  Learned-MPC + V_phi across 15 strictly unseen weeks with 0 violations), and
- V49.3.2 Mechanistic Diagnostics (0.4392 MWh boundary layer, shadow-price vs
  counterfactual failure, and 49/63 inverse-optimization certificates).
Rendered by Chrome headless at 841mm x 594mm A1 landscape.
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
<title>Learning to Co-Optimize Solar, Storage &amp; Reserves — A1 poster</title>
<style>
@page { size: 841mm 594mm; margin: 0 }
* { box-sizing: border-box }
html,body { margin:0; padding:0; font-family: "DejaVu Sans",sans-serif; color:#18354a }
main { width:841mm; height:594mm; background:#eef3f5; padding:11mm; display:grid;
 grid-template-rows:86mm minmax(0,1fr) minmax(0,1fr) 44mm; grid-template-columns:repeat(3,minmax(0,1fr)); gap:7.5mm }
.hero,footer { grid-column:1/-1; display:grid; align-items:center }
.hero { background:#112e43; color:#fff; grid-template-columns:1.52fr 1fr; padding:7mm 11mm; gap:12mm }
.hero h1 { font-size:19.5mm; line-height:1.02; letter-spacing:-.6mm; margin:2mm 0 2.5mm }
.hero .question { color:#bce7dc; font-size:5.7mm }
.hero .result { border-left:1mm solid #56cab0; padding-left:8mm; font-size:7.3mm; line-height:1.28 }
.hero .result strong { font-size:14.2mm; display:block; line-height:1.05; margin-bottom:2.5mm; color:#bce7dc }
small { font-size:4.6mm }
p { margin:0; font-size:5.65mm; line-height:1.3 }
article { background:#fff; border-top:1.4mm solid #087c72; padding:5.8mm 7.2mm;
 display:flex; flex-direction:column; gap:2.8mm; min-width:0 }
.label { color:#08736a; font-size:4.7mm; font-weight:700; letter-spacing:.4mm; text-transform:uppercase }
h2 { font-size:9.5mm; line-height:1.08; letter-spacing:-.28mm; margin:0 }
figure { margin:0; min-height:0; flex:1; position:relative }
figure img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain }
.note { font-size:5.15mm; color:#42596a }
.steps,.counts { display:grid; gap:2.6mm; flex:1; grid-auto-rows:1fr }
.step,.count { background:#edf5f6; padding:3.2mm 4.5mm; display:grid; grid-template-columns:1.05fr 2.55fr; gap:3.5mm; align-items:center }
.step b,.count b { color:#08736a; font-size:6.2mm }
.count b { font-size:10.5mm }
.step span,.count span { font-size:5.65mm; line-height:1.23 }
.callout { background:#e1f2ed; padding:2.8mm 3.8mm; font-size:5.2mm; line-height:1.28 }
.comparison { display:grid; grid-template-columns:1fr 1fr; gap:3.5mm }
.comparison div { padding:2.6mm 3.6mm; background:#edf5f6; font-size:4.8mm }
.comparison strong { font-size:8.6mm; display:block }
.comparison.three { grid-template-columns:repeat(3,1fr) }
.math { padding:2.2mm 3.2mm; background:#edf5f6; font-size:5.65mm; line-height:1.24 }
.math small { display:block; margin-top:.8mm; font-size:4.8mm }
.dynamics { font-size:6.1mm; font-weight:700; text-align:center; padding:2mm; background:#edf5f6 }
.bad { color:#a2412a } .good { color:#007b73 }
footer { background:#112e43; color:#fff; padding:3.5mm 8mm; grid-template-columns:1.15fr 1.05fr auto; gap:8mm }
footer p { font-size:5.05mm; line-height:1.25 }
footer strong { color:#bce7dc } footer a { color:#fff }
.qr { display:flex; align-items:center; gap:4mm }
.qr img { width:30mm; height:30mm; background:#fff; padding:1mm }
</style></head>
<body><main>
<header class="hero">
 <div><small>IFT6162 · Reinforcement Learning &amp; Optimal Control · Mila / UdeM · Mohamed Samir</small>
 <h1>Learning to Co-Optimize<br>Solar, Storage &amp; Reserves</h1>
 <p class="question">Value-function approximation &amp; learned receding-horizon control on real Australian NEM Energy + 4-FCAS markets</p></div>
 <p class="result"><strong>57.2% of Oracle · 7/7 Wins</strong><b>Learned-MPC + V<sub>φ</sub></b> earns +80,018 AUD/wk on 7 unseen NSW1 weeks (+16,149 over Rolling MPC, 7.4× Myopic) with <b>0 / 29,664 violations</b> across 15 unseen NSW1 + SA1 weeks.</p>
</header>

<article>
 <div class="label">1 · Control formulation</div>
 <h2>x<sub>t+1</sub> = f(x<sub>t</sub>, u<sub>t</sub>, w<sub>t</sub>) behind one connection</h2>
 <p><b>20 MW PV + 20 MWh / 10 MW BESS · 15 MW grid limit · AEMO 5-min dispatch.</b> Causal state x<sub>t</sub> = (E<sub>t</sub>, z<sub>t</sub><sup>&lt;t</sup>) observes past prices and solar before clearing Energy (10 bands, c<sub>t</sub>d<sub>t</sub>=0) + 4 FCAS markets (R6, L6, RReg, LReg, 4 MW each).</p>
 <div class="steps">
  <div class="step"><b>Dynamics</b><span>E<sub>t+1</sub> = E<sub>t</sub> + η<sub>c</sub>Δt(c<sub>t</sub> + c<sub>t</sub><sup>FCAS</sup>) − (Δt/η<sub>d</sub>)(d<sub>t</sub> + d<sub>t</sub><sup>FCAS</sup>), η=0.95</span></div>
  <div class="step"><b>Recourse</b><span>s<sub>used</sub> = 0 if π<sub>t</sub>≤0 else min(s<sub>t</sub>, P<sub>conn</sub>−d<sub>t</sub>+c<sub>t</sub>−r<sub>t</sub><sup>R</sup>)</span></div>
  <div class="step"><b>Why H=1 fails</b><span>Myopic (V=0) ignores intertemporal option value &amp; PV clipping → only 7.4% of hindsight oracle (vs 57.2% learned).</span></div>
 </div>
 <p class="callout"><b>Zero violations guaranteed:</b> Inverter trapezium d<sub>t</sub>+r<sup>R</sup> ≤ 10 MW and worst-case sustainment guarantee E<sub>t+1</sub> ∈ [0,20] &amp; |grid| ≤ 15 MW for every activation.</p>
</article>

<article>
 <div class="label">2 · Unseen 15-week benchmark (29,664 intervals)</div>
 <h2>Learned MPC + Concave V<sub>φ</sub> leads causal stack</h2>
 <p>Trained strictly pre-Feb 2025 (44,064 steps); evaluated zero-shot on 7 NSW1 (2025–2026) &amp; 8 SA1 (2026) unseen weeks under identical exogenous activations.</p>
 <figure><img src="figures/v50_controller_ladder.svg" alt="Controller ladder across NSW1, SA1, and all 15 unseen weeks"></figure>
 <div class="comparison three">
  <div><strong>+80,018</strong>NSW1 L-MPC+V<sub>φ</sub> (+25% vs MPC)</div>
  <div><strong>+8,337</strong>NSW1 N-ADP vs SDP (6/7 wins)</div>
  <div><strong>0 / 29,664</strong>Violations across all policies</div>
 </div>
 <p class="note"><b>SA1 adaptation (8 wks):</b> zero-shot L-MPC+V<sub>φ</sub> trails MPC (+22,606 vs +27,289), but pre-2026 SA1 adaptation jumps to <b>+39,740 AUD/wk</b> (<b>N-ADP 8/8 wins</b>, +18,678).</p>
</article>

<article>
 <div class="label">3 · Value stacking &amp; ablations</div>
 <h2>Solar curtailment, arbitrage &amp; FCAS synergy</h2>
 <p>Pairing PV and storage inside one joint optimization unlocks negative-price curtailment (+4,850), 4-FCAS co-optimization (+3,725 in L-MPC), and 35.0 MWh/wk clipped-PV charging.</p>
 <figure><img src="figures/v50_value_stacking.svg" alt="Value stacking decomposition across controllers"></figure>
 <div class="comparison">
  <div><strong class="good">+7,979 AUD/wk</strong>Co-located PV+BESS synergy over separate assets (+11.7%)</div>
  <div><strong class="good">54.3 MWh/wk</strong>Clipped PV absorbed on NSW1 by L-MPC+V<sub>φ</sub></div>
 </div>
</article>

<article>
 <div class="label">4 · Baselines &amp; learned architectures</div>
 <h2>Embedding concave value &amp; dynamics in optimization</h2>
 <p class="math"><b>V<sub>φ</sub>(x<sub>t</sub>,E) = V<sup>SDP</sup>(τ<sub>t</sub>,E) + Δ<sub>φ</sub>(x<sub>t</sub>) &nbsp;(PAVA-concave)</b>
 <small>Exact hypograph cuts v<sub>s</sub> ≤ V(E<sub>k</sub>)+λ<sub>k</sub>(E′<sub>s</sub>−E<sub>k</sub>) inside Mean-CVaR LP &amp; MILP.</small></p>
 <div class="steps">
  <div class="step"><b>Baselines</b><span>Rolling MILP MPC (H=36, Li et al. 2024) · Stationary Diurnal SDP (288×21 Bellman DP, Zheng et al. 2023) · Hindsight Oracle.</span></div>
  <div class="step"><b>Neural-ADP</b><span>3-seed GPU critic on exact backward-DP slopes (+2,987 AUD/wk, 12/15 wins over SDP; 3-seed std 26 AUD).</span></div>
  <div class="step"><b>L-MPC + V<sub>φ</sub></b><span>Causal 12-step HistGBDT forecasts + V<sub>φ</sub> terminal cuts (wins 7/7 NSW1 vs MPC/SDP/Myopic).</span></div>
 </div>
 <p class="callout"><b>V<sub>φ</sub> ablation:</b> Without V<sub>φ</sub>, 12-step L-MPC drops to +36,459 (−7,901 vs 36-step MPC); adding concave V<sub>φ</sub> adds <b>+12,939 AUD/wk</b> (<b>14/15 wins</b>; <b>+17,279 / 7/7</b> on NSW1).</p>
</article>

<article>
 <div class="label">5 · Mechanistic diagnostic (V49.3.2)</div>
 <h2>Why value functions beat local shadows &amp; static reserves</h2>
 <p class="math"><b>a<sub>R</sub>(E) = min{δ, (E − R(E))<sub>+</sub>}, &nbsp; δ = 0.4392 MWh (2.2% of E<sub>max</sub>)</b>
 <small>R<sub>V46</sub> differs from R=16 on 1,294 states → 100 actions; tuned R=15.80 captures 90.1%.</small></p>
 <figure><img src="figures/poster_review_counterfactual.svg" alt="Realized full-event counterfactual advantage for two positive shadow prices"></figure>
 <div class="comparison">
  <div><strong class="bad">−584.50 AUD</strong>Step 443 · shadow +72.09/MWh</div>
  <div><strong class="good">+833.91 AUD</strong>Step 516 · shadow +172.63/MWh</div>
 </div>
 <p class="note">Across 28 boundary counterfactuals, local LP dual vs long-horizon return has Spearman ρ = −0.098.</p>
</article>

<article>
 <div class="label">6 · Trust checks &amp; representability</div>
 <h2>Limiting cases, anti-leakage &amp; inverse certificates</h2>
 <div class="counts">
  <div class="count"><b>531 passed</b><span>Unit, physics, causality &amp; limiting-case tests (flat-price ≤ 10⁻⁶, zero-FCAS = 0, bit-identical future-mutation check).</span></div>
  <div class="count"><b>&lt; 3×10⁻⁸</b><span>Single-state 10-band inverse regret (AUD); 49/63 fixed-weight joint certificates (14 unresolved).</span></div>
  <div class="count"><b>24.7065</b><span>Certified reduced-model CVaR minimax value (3.05×10⁻⁸ bracket; old 315.09 witness withdrawn).</span></div>
 </div>
 <p class="callout"><b>Core takeaway:</b> Value-function learning (V<sub>φ</sub>) + causal multi-step GBDT MPC achieves strong in-region gains where heuristic reserve rules and local shadows fail — while zero-shot cross-region transfer still requires regional adaptation.</p>
</article>

<footer>
 <p><strong>Grid &amp; startup impact</strong><br>Behind-the-meter PV+BESS operators in renewable-heavy markets earn more by co-optimizing clipped PV absorption, negative-price curtailment &amp; FCAS with learned continuation values (+80k AUD/wk on unseen NSW1 weeks).</p>
 <p><strong>Scope &amp; public code</strong><br>Real AEMO 5-min data (NSW1 + SA1), price-taking dispatch, exogenous activations. Public repo: <b>github.com/mohamedsamirx/RL_Final_Project</b></p>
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