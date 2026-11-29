"""Build the A1 landscape scientific poster with KaTeX-typeset mathematics.

Six reading panels combining:
- Joint Solar + Battery Energy & 4-FCAS Co-Optimization, and
- Reserve-Boundary & Inverse-Optimization Mechanistic Diagnostics.
Rendered by headless Chrome at 841mm x 594mm A1 landscape.
"""

from __future__ import annotations

from poster_assets import qr_code
from poster_review_figures import main as build_figures
from build_v50_poster_figures import main as build_v50_figures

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

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Learning to Co-Optimize Solar, Storage &amp; Reserves — A1 poster</title>
<link rel="stylesheet" href="../../website/vendor/katex/katex.min.css">
<script src="../../website/vendor/katex/katex.min.js"></script>
<script src="../../website/vendor/katex/contrib/auto-render.min.js"></script>
<style>
@page { size: 841mm 594mm; margin: 0 }
* { box-sizing: border-box }
html,body { margin:0; padding:0; font-family: "DejaVu Sans",sans-serif; color:#18354a }
main { width:841mm; height:594mm; background:#eef3f5; padding:11mm; display:grid;
 grid-template-rows:86mm minmax(0,1fr) minmax(0,1fr) 44mm; grid-template-columns:repeat(3,minmax(0,1fr)); gap:7.5mm }
.hero,footer { grid-column:1/-1; display:grid; align-items:center }
.hero { background:#112e43; color:#fff; grid-template-columns:1.45fr 1.05fr; padding:7mm 11mm; gap:12mm }
.hero h1 { font-size:19.2mm; line-height:1.02; letter-spacing:-.6mm; margin:2mm 0 2.5mm }
.hero .question { color:#bce7dc; font-size:5.5mm }
.hero .result { border-left:1mm solid #56cab0; padding-left:8mm; font-size:6.8mm; line-height:1.26 }
.hero .result strong { font-size:13.2mm; display:block; line-height:1.05; margin-bottom:2.2mm; color:#bce7dc }
small { font-size:4.5mm }
p { margin:0; font-size:5.25mm; line-height:1.26 }
article { background:#fff; border-top:1.4mm solid #087c72; padding:5.0mm 6.6mm;
 display:flex; flex-direction:column; gap:2.2mm; min-width:0 }
.label { color:#08736a; font-size:4.55mm; font-weight:700; letter-spacing:.4mm; text-transform:uppercase }
h2 { font-size:8.7mm; line-height:1.08; letter-spacing:-.24mm; margin:0 }
figure { margin:0; min-height:0; flex:1; position:relative }
figure img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain }
.note { font-size:4.8mm; color:#42596a; line-height:1.22 }
.steps,.counts { display:grid; gap:1.9mm; flex:1; grid-auto-rows:auto }
.step,.count { background:#edf5f6; padding:2.0mm 3.5mm; display:grid; grid-template-columns:0.86fr 2.74fr; gap:2.6mm; align-items:center }
.count { grid-template-columns:0.84fr 2.76fr; padding:1.7mm 3.4mm }
.step b,.count b { color:#08736a; font-size:5.45mm }
.count b { font-size:7.6mm }
.step > span,.count > span { font-size:4.75mm; line-height:1.20 }
.step > span small { display:block; margin-top:.6mm; font-size:4.25mm; color:#31495c; line-height:1.16 }
.callout { background:#e1f2ed; padding:2.2mm 3.4mm; font-size:4.75mm; line-height:1.22 }
.comparison { display:grid; grid-template-columns:1fr 1fr; gap:3.0mm }
.comparison div { padding:2.0mm 3.0mm; background:#edf5f6; font-size:4.45mm; line-height:1.2 }
.comparison strong { font-size:7.5mm; display:block }
.comparison.three { grid-template-columns:repeat(3,1fr) }
.math { padding:2.0mm 3.2mm; background:#edf5f6; font-size:5.05mm; line-height:1.22 }
.math small { display:block; margin-top:.6mm; font-size:4.45mm; line-height:1.18 }
.katex { font-size: 1.0em; text-transform: none; letter-spacing: normal; }
.katex-display { margin: 0.7mm 0; overflow: visible; text-transform: none; letter-spacing: normal; }
.bad { color:#a2412a } .good { color:#007b73 }
footer { background:#112e43; color:#fff; padding:3.5mm 8mm; grid-template-columns:1.15fr 1.05fr auto; gap:8mm }
footer p { font-size:4.85mm; line-height:1.24 }
footer strong { color:#bce7dc } footer a { color:#fff }
.qr { display:flex; align-items:center; gap:4mm }
.qr img { width:30mm; height:30mm; background:#fff; padding:1mm }
</style></head>
<body><main>
<header class="hero">
 <div><small>IFT6162 · Reinforcement Learning &amp; Optimal Control · Mila / UdeM · Mohamed Samir</small>
 <h1>Learning to Co-Optimize<br>Solar, Storage &amp; Reserves</h1>
 <p class="question">Strictly causal value-function approximation &amp; receding-horizon MPC on AEMO Energy + 4-FCAS markets</p></div>
 <p class="result"><strong>57.0% Benchmark · 7/7 Wins</strong><b>Causal L-MPC + $V_\phi$</b> earns +79,792 AUD/win (+11,884/day) on 7 held-out NSW1 windows (+15,798 over Rolling MPC, 7.4× Myopic); <b>SA1-Adapted N-ADP</b> wins <b>8/8</b> (+18,678) with <b>0 / 29,664 violations</b>.</p>
</header>

<article>
 <div class="label">1 · Complete control formulation</div>
 <h2>$x_{t+1} = f(x_t, u_t, w_t)$ behind one 15 MW connection</h2>
 <p><b>20 MW PV + 20 MWh / 10 MW BESS · $\Delta t = \tfrac{5}{60}\,\mathrm{h}$.</b> Causal state $x_t=(E_t,\phi_t\in\mathcal{F}_{t-1})$; bids $u_t=(q_t^d, q_t^c, r_t^{\mathrm{R6}}, r_t^{\mathrm{L6}}, r_t^{\mathrm{RReg}}, r_t^{\mathrm{LReg}})$ ($c_t d_t=0$, $r_t^k \le 4\,\mathrm{MW}$); historical prices &amp; solar + simulated reserve activations $w_t$.</p>
 <div class="steps">
  <div class="step"><b>Dynamics</b><span>$$E_{t+1} = E_t + \eta_c\Delta t\bigl(c_t + c_t^{\mathrm{FCAS}}\bigr) - \frac{\Delta t}{\eta_d}\bigl(d_t + d_t^{\mathrm{FCAS}}\bigr)$$<small>$c_t^{\mathrm{FCAS}} = a_t^{\mathrm{L6}}r_t^{\mathrm{L6}} + a_t^{\mathrm{LReg}}r_t^{\mathrm{LReg}}$, $d_t^{\mathrm{FCAS}} = a_t^{\mathrm{R6}}r_t^{\mathrm{R6}} + a_t^{\mathrm{RReg}}r_t^{\mathrm{RReg}}$, $\eta_c=\eta_d=0.95$.</small></span></div>
  <div class="step"><b>PV &amp; Reward</b><span>$$s_t^{\mathrm{used}} = \mathbf{1}\{\pi_t^{\mathrm{E}} &gt; 0\}\min\!\bigl(s_t,\, P_{\mathrm{conn}} - d_t + c_t - r_t^{\mathrm{R}}\bigr)_+$$<small>$r_t = \Delta t\bigl[\pi_t^{\mathrm{E}}(s_t^{\mathrm{used}}+d_t-c_t+d_t^{\mathrm{FCAS}}-c_t^{\mathrm{FCAS}}) + \sum_k (\pi_t^k)_+ r_t^k - c_{\mathrm{wear}}(c_t+d_t+c_t^{\mathrm{FCAS}}+d_t^{\mathrm{FCAS}})\bigr]$.</small></span></div>
  <div class="step"><b>Feasible Set</b><span>$$d_t + r_t^{\mathrm{R}} \le \min\!\Bigl(P_{\max},\, \tfrac{\eta_d}{\Delta t}E_t\Bigr),\quad c_t + r_t^{\mathrm{L}} \le \min\!\Bigl(P_{\max},\, \tfrac{E_{\max}-E_t}{\eta_c\Delta t}\Bigr)$$<small>Worst-case sustainment ($\delta_{\mathrm{joint}}=0.8772\,\mathrm{MWh}$), $s_t^{\mathrm{used}}+d_t-c_t+r_t^{\mathrm{R}} \le P_{\mathrm{conn}}$, $c_t d_t=0 \Rightarrow$ <b>0 violations</b>.</small></span></div>
 </div>
 <p class="callout"><b>Objective &amp; coupling:</b> $\max_\pi J(\pi)=\sum_t r_t + \bar{\pi}(E_T-E_0)$. Joint capacity allocation + simulated FCAS activations; myopic ($H=1$) misses option value (7.7% vs 57.0% on NSW1).</p>
</article>

<article>
 <div class="label">2 · Held-out 15-window benchmark · 29,664 intervals</div>
 <h2>Causal $V_\phi$ control beats identical baselines</h2>
 <p>Trained strictly pre-Feb 2025 (44,064 steps); evaluated on 7 NSW1 (6 reused + 1 fresh 5-day) &amp; 8 2026 SA1 windows. All 15 MILP benchmarks solved to status 0 (max MIP gap $9.2\times 10^{-5}$).</p>
 <figure><img src="figures/v50_controller_ladder.svg" alt="Controller ladder across NSW1, SA1, and all 15 held-out windows"></figure>
 <div class="comparison three">
  <div><strong>+79,792</strong>NSW1 L-MPC+$V_\phi$ (+24.7% vs MPC)</div>
  <div><strong>+8,337</strong>NSW1 N-ADP vs SDP (LP · 6/7 wins)</div>
  <div><strong>0 / 29,664</strong>Violations across all policies</div>
 </div>
 <p class="note"><b>Same-architecture fairness:</b> Neural-ADP vs SDP share the 10-band bidding LP (+2,987 overall, 12/15 wins); Causal L-MPC+$V_\phi$ vs Rolling MPC share the direct MILP (+15,798 NSW1, 7/7 wins).</p>
</article>

<article>
 <div class="label">3 · Value stacking &amp; co-location gain</div>
 <h2>Solar curtailment, arbitrage &amp; FCAS stacking</h2>
 <p>Co-optimizing PV and BESS behind 15 MW unlocks negative-price curtailment (+4,850 AUD/win), 4-FCAS stacking (+3,750 in Causal L-MPC), and 33.7 MWh/win clipped-PV recovery (all 15 windows).</p>
 <figure><img src="figures/v50_value_stacking.svg" alt="Value stacking decomposition across controllers"></figure>
 <div class="comparison">
  <div><strong class="good">+7,979 AUD/win</strong>Gain over battery-only + passive-solar benchmark (+11.7%)</div>
  <div><strong class="good">52.0 MWh/win</strong>Clipped PV absorbed on NSW1 by Causal L-MPC+$V_\phi$</div>
 </div>
</article>

<article>
 <div class="label">4 · Learned concave critic $V_\phi$ &amp; MVS</div>
 <h2>PAVA-concave marginal value curves &amp; causal MPC</h2>
 <div class="math">$$\begin{gathered}
 \lambda_\phi(x_t, \tau_{t+H}) = \operatorname{PAVA}_{\downarrow}\!\bigl(\lambda^{\mathrm{SDP}}(\tau_{t+H}) + \Delta_\phi(\phi_t)\bigr),\quad \phi_t \in \mathcal{F}_{t-1} \\
 \max_{u_{0:H-1},\, v_H}\; \sum_{h=0}^{H-1}\hat{r}_h + v_H \quad\text{s.t.}\quad v_H \le V_\phi(E_k) + \lambda_{\phi,k}(x_t,\tau_{t+H})(E_{t+H}-E_k)
 \end{gathered}$$
 <small>Trained on approximate hindsight-DP slopes from a discretized model (strictly $\mathcal{F}_{t-1}$ features + deterministic future clock $\tau_{t+H}$, zero look-ahead).</small></div>
 <figure><img src="figures/v50_mvs_critic.svg" alt="Learned marginal value of storage surface and PAVA-concave context shift"></figure>
 <p class="note"><b>What $V_\phi$ learned:</b> Dynamic reservation slopes track recent prices (134 vs 86 AUD/MWh at 18:00 ramp) and embed cleanly inside Neural-ADP LP &amp; L-MPC MILP.</p>
</article>

<article>
 <div class="label">5 · Trajectory decisions, ablations &amp; SA1 adaptation</div>
 <h2>Closed-loop spike timing, $V_\phi$ gain &amp; SA1 shift</h2>
 <figure><img src="figures/v50_causal_learning_proof.svg" alt="24h closed-loop spike SOC trajectory and paired ablation slopegraphs"></figure>
 <div class="comparison three">
  <div><strong class="good">+17,055</strong>NSW1 $V_\phi$ ablation (7/7 · CI [+3.5k,+33.3k])</div>
  <div><strong class="good">+18,678</strong>SA1-Adapt N-ADP vs ZS (8/8 · CI [+4.5k,+39.4k])</div>
  <div><strong class="good">+37,072</strong>SA1-Adapt N-ADP (+9,801 vs SDP, 7/8)</div>
 </div>
 <p class="note"><b>Ablation &amp; adaptation:</b> Across all 15 windows, $V_\phi$ adds +11,385 AUD/win (13/15, CI [+4.1k,+20.6k]) over linear-terminal 12-step L-MPC. Pre-2026 SA1 adaptation lifts Neural-ADP to #1 (+37,072, 24.8%) and L-MPC+$V_\phi$ +12,619 to +32,508.</p>
</article>

<article>
 <div class="label">6 · Earlier 5 MW diagnostics &amp; verification</div>
 <h2>Standalone-battery reserve bounds &amp; causality checks</h2>
 <figure><img src="figures/poster_shadow_quadrant.svg" alt="28-point scatter of local LP shadow dual vs full-event advantage on 5 MW standalone battery"></figure>
 <div class="counts">
  <div class="count"><b>534 passed</b><span>Unit, physics, limiting-case &amp; end-to-end future-mutation causality check ($\le 10^{-10}$ numerically invariant).</span></div>
  <div class="count"><b>$&lt; 3\times 10^{-8}$</b><span>5 MW standalone battery ($\delta = 0.4392\,\mathrm{MWh}$): $R_{\mathrm{adapt}}$ +147.2 over $R=16$ ($R=15.80$ keeps 90.1%); 49/63 joint inverse cert.</span></div>
  <div class="count"><b>24.7065</b><span>Certified reduced-model CVaR minimax value ($3.05\times 10^{-8}$ bracket; old 315.09 witness withdrawn).</span></div>
 </div>
</article>

<footer>
 <p><strong>Grid &amp; startup impact</strong><br>Co-optimizing PV curtailment, battery arbitrage &amp; 4-FCAS capacity with strictly causal concave value critics delivers +79,792 AUD/win (+11,884/day) on held-out NSW1 windows; regional retraining improves SA1 performance.</p>
 <p><strong>Scope &amp; public code</strong><br>Real AEMO 5-min prices &amp; solar (NSW1 + SA1), price-taking dispatch, simulated FCAS activations. Public repo: <b>github.com/mohamedsamirx/RL_Final_Project</b></p>
 <a class="qr" href="__SITE_URL__"><img src="figures/poster_qr.svg" alt="QR code to project website"><small>Scan for the interactive lab</small></a>
</footer>
</main>
<script>
renderMathInElement(document.body, {
  delimiters: [
    {left: "$$", right: "$$", display: true},
    {left: "$", right: "$", display: false}
  ],
  throwOnError: false
});
</script>
</body></html>
"""


def main() -> None:
    build_figures()
    build_v50_figures()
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
