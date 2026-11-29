"""Build the A1 landscape scientific poster with KaTeX-typeset mathematics.

Six reading panels combining:
- Joint Solar + Battery Energy & 4-FCAS Co-Optimization, and
- Reserve-Boundary & Inverse-Optimization Mechanistic Diagnostics.
Rendered by headless Chrome at 841mm x 594mm A1 landscape.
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
.hero { background:#112e43; color:#fff; grid-template-columns:1.52fr 1fr; padding:7mm 11mm; gap:12mm }
.hero h1 { font-size:19.5mm; line-height:1.02; letter-spacing:-.6mm; margin:2mm 0 2.5mm }
.hero .question { color:#bce7dc; font-size:5.7mm }
.hero .result { border-left:1mm solid #56cab0; padding-left:8mm; font-size:7.3mm; line-height:1.28 }
.hero .result strong { font-size:14.2mm; display:block; line-height:1.05; margin-bottom:2.5mm; color:#bce7dc }
small { font-size:4.6mm }
p { margin:0; font-size:5.55mm; line-height:1.28 }
article { background:#fff; border-top:1.4mm solid #087c72; padding:5.6mm 7mm;
 display:flex; flex-direction:column; gap:2.6mm; min-width:0 }
.label { color:#08736a; font-size:4.7mm; font-weight:700; letter-spacing:.4mm; text-transform:uppercase }
h2 { font-size:9.3mm; line-height:1.08; letter-spacing:-.26mm; margin:0 }
figure { margin:0; min-height:0; flex:1; position:relative }
figure img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain }
.note { font-size:5.1mm; color:#42596a }
.steps,.counts { display:grid; gap:2.1mm; flex:1; grid-auto-rows:auto }
.step,.count { background:#edf5f6; padding:2.3mm 3.8mm; display:grid; grid-template-columns:0.88fr 2.72fr; gap:2.8mm; align-items:center }
.step b,.count b { color:#08736a; font-size:5.7mm }
.count b { font-size:9.6mm }
.step > span,.count > span { font-size:5.0mm; line-height:1.22 }
.step > span small { display:block; margin-top:.7mm; font-size:4.45mm; color:#31495c; line-height:1.18 }
.callout { background:#e1f2ed; padding:2.4mm 3.6mm; font-size:4.95mm; line-height:1.24 }
.comparison { display:grid; grid-template-columns:1fr 1fr; gap:3.5mm }
.comparison div { padding:2.5mm 3.5mm; background:#edf5f6; font-size:4.75mm }
.comparison strong { font-size:8.4mm; display:block }
.comparison.three { grid-template-columns:repeat(3,1fr) }
.math { padding:2.3mm 3.4mm; background:#edf5f6; font-size:5.45mm; line-height:1.24 }
.math small { display:block; margin-top:.8mm; font-size:4.75mm }
.katex { font-size: 1.03em; text-transform: none; letter-spacing: normal; }
.katex-display { margin: 1mm 0; overflow: visible; text-transform: none; letter-spacing: normal; }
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
 <p class="result"><strong>57.2% of Oracle · 7/7 Wins</strong><b>Learned-MPC + $V_\phi$</b> earns +80,018 AUD/wk on 7 unseen NSW1 weeks (+16,149 over Rolling MPC, $7.4\times$ Myopic) with <b>0 / 29,664 violations</b> across 15 unseen NSW1 + SA1 weeks.</p>
</header>

<article>
 <div class="label">1 · Complete control formulation</div>
 <h2>$x_{t+1} = f(x_t, u_t, w_t)$ behind one 15 MW connection</h2>
 <p><b>20 MW PV + 20 MWh / 10 MW BESS · $\Delta t = \tfrac{5}{60}\,\mathrm{h}$.</b> Causal state $x_t=(E_t,\phi_t\in\mathcal{F}_{t-1})$; action $u_t=(q_t^d, q_t^c, r_t^{\mathrm{R6}}, r_t^{\mathrm{L6}}, r_t^{\mathrm{RReg}}, r_t^{\mathrm{LReg}})$ ($c_t d_t=0$, $r_t^k \le 4\,\mathrm{MW}$); exogenous $w_t=(\pi_t^{\mathrm{E}}, \pi_t^k, s_t, a_t)$.</p>
 <div class="steps">
  <div class="step"><b>Dynamics</b><span>$$E_{t+1} = E_t + \eta_c\Delta t\bigl(c_t + c_t^{\mathrm{FCAS}}\bigr) - \frac{\Delta t}{\eta_d}\bigl(d_t + d_t^{\mathrm{FCAS}}\bigr)$$<small>$c_t^{\mathrm{FCAS}} = a_t^{\mathrm{L6}}r_t^{\mathrm{L6}} + a_t^{\mathrm{LReg}}r_t^{\mathrm{LReg}}$, $d_t^{\mathrm{FCAS}} = a_t^{\mathrm{R6}}r_t^{\mathrm{R6}} + a_t^{\mathrm{RReg}}r_t^{\mathrm{RReg}}$, $\eta_c=\eta_d=0.95$.</small></span></div>
  <div class="step"><b>PV &amp; Reward</b><span>$$s_t^{\mathrm{used}} = \mathbf{1}\{\pi_t^{\mathrm{E}} &gt; 0\}\min\!\bigl(s_t,\, P_{\mathrm{conn}} - d_t + c_t - r_t^{\mathrm{R}}\bigr)_+$$<small>$r_t = \Delta t\bigl[\pi_t^{\mathrm{E}}(s_t^{\mathrm{used}}+d_t-c_t+d_t^{\mathrm{FCAS}}-c_t^{\mathrm{FCAS}}) + \sum_k (\pi_t^k)_+ r_t^k - c_{\mathrm{wear}}(c_t+d_t+c_t^{\mathrm{FCAS}}+d_t^{\mathrm{FCAS}})\bigr]$.</small></span></div>
  <div class="step"><b>Feasible Set</b><span>$$d_t + r_t^{\mathrm{R}} \le \min\!\Bigl(P_{\max},\, \tfrac{\eta_d}{\Delta t}E_t\Bigr),\quad c_t + r_t^{\mathrm{L}} \le \min\!\Bigl(P_{\max},\, \tfrac{E_{\max}-E_t}{\eta_c\Delta t}\Bigr)$$<small>$s_t^{\mathrm{used}}+d_t-c_t+r_t^{\mathrm{R}} \le P_{\mathrm{conn}}$ &amp; $c_t d_t=0 \Rightarrow E_{t+1}\in[0,20],\, |g_t^{\mathrm{net}}|\le 15$ (<b>0 violations</b>).</small></span></div>
 </div>
 <p class="callout"><b>Objective &amp; why $H=1$ fails:</b> $\max_\pi J(\pi)=\sum_t r_t + \bar{\pi}(E_T-E_0)$. Myopic ($V=0$) ignores option value &amp; PV clipping $\rightarrow$ <b>7.4%</b> Oracle vs <b>57.2%</b> learned.</p>
</article>

<article>
 <div class="label">2 · Unseen 15-week benchmark (29,664 intervals)</div>
 <h2>Learned MPC + Concave $V_\phi$ leads causal stack</h2>
 <p>Trained strictly pre-Feb 2025 (44,064 steps); evaluated on 7 NSW1 (2025–2026) &amp; 8 SA1 (2026) unseen weeks under identical exogenous activations.</p>
 <figure><img src="figures/v50_controller_ladder.svg" alt="Controller ladder across NSW1, SA1, and all 15 unseen weeks"></figure>
 <div class="comparison three">
  <div><strong>+80,018</strong>NSW1 L-MPC+$V_\phi$ (+25% vs MPC)</div>
  <div><strong>+8,337</strong>NSW1 N-ADP vs SDP (6/7 wins)</div>
  <div><strong>0 / 29,664</strong>Violations across all policies</div>
 </div>
 <p class="note"><b>SA1 adaptation (8 wks):</b> zero-shot L-MPC+$V_\phi$ trails MPC (+22,606 vs +27,289), but pre-2026 SA1 adaptation jumps to <b>+39,740 AUD/wk</b> (<b>N-ADP 8/8 wins</b>, +18,678).</p>
</article>

<article>
 <div class="label">3 · Value stacking &amp; ablations</div>
 <h2>Solar curtailment, arbitrage &amp; FCAS synergy</h2>
 <p>Pairing PV and storage inside one joint optimization unlocks negative-price curtailment (+4,850), 4-FCAS co-optimization (+3,725 in L-MPC), and 35.0 MWh/wk clipped-PV charging.</p>
 <figure><img src="figures/v50_value_stacking.svg" alt="Value stacking decomposition across controllers"></figure>
 <div class="comparison">
  <div><strong class="good">+7,979 AUD/wk</strong>Co-located PV+BESS synergy over separate assets (+11.7%)</div>
  <div><strong class="good">54.3 MWh/wk</strong>Clipped PV absorbed on NSW1 by L-MPC+$V_\phi$</div>
 </div>
</article>

<article>
 <div class="label">4 · Baselines &amp; learned architectures</div>
 <h2>Embedding concave value &amp; dynamics in optimization</h2>
 <div class="math">$$\begin{gathered}
 \lambda_\phi(x_t) = \operatorname{PAVA}_{\downarrow}\!\bigl(\lambda^{\mathrm{SDP}}(\tau_t) + \Delta_\phi(\phi_t)\bigr),\qquad V_\phi(x_t,E) = \int_0^E \lambda_\phi(x_t,e)\,de \\
 \max_{u_{0:H-1},\, v_H}\; \sum_{h=0}^{H-1}\hat{r}_h + v_H \quad\text{s.t.}\quad v_H \le V_\phi(E_k) + \lambda_{\phi,k}(E_{t+H} - E_k)\;\forall k
 \end{gathered}$$
 <small>Exact hypograph cuts embed residual concave $V_\phi$ into Neural-ADP Mean-CVaR LP ($\beta=0.10, S=23$) and $H=12$ Learned-MPC MILP.</small></div>
 <div class="steps">
  <div class="step"><b>Baselines</b><span>Rolling MILP MPC ($H=36$, Li et al. 2024) · Stationary Diurnal SDP ($288\times 21$ Bellman DP, Zheng et al. 2023) · Hindsight Oracle.</span></div>
  <div class="step"><b>Neural-ADP</b><span>3-seed GPU critic on exact backward-DP slopes (+2,987 AUD/wk, 12/15 wins over SDP; 3-seed std 26 AUD).</span></div>
  <div class="step"><b>L-MPC + $V_\phi$</b><span>Causal 12-step HistGBDT forecasts + $V_\phi$ terminal cuts (wins 7/7 NSW1 vs MPC/SDP/Myopic).</span></div>
 </div>
 <p class="callout"><b>$V_\phi$ ablation:</b> Without $V_\phi$, 12-step L-MPC drops to +36,459 (−7,901 vs 36-step MPC); adding concave $V_\phi$ adds <b>+12,939 AUD/wk</b> (<b>14/15 wins</b>; <b>+17,279 / 7/7</b> on NSW1).</p>
</article>

<article>
 <div class="label">5 · Mechanistic reserve &amp; shadow diagnostics</div>
 <h2>Why value functions beat local shadows &amp; static reserves</h2>
 <div class="math">$$a_R(E) = \min\!\Bigl\{\delta,\; \bigl(E - R(E)\bigr)_+\Bigr\}, \quad \delta = \frac{P_{\max}\Delta t}{\eta_d} = 0.4392\,\mathrm{MWh}$$
 <small>$R_{\mathrm{adapt}}(E)$ differs from $R=16$ on 1,294 states $\rightarrow$ 100 actions; tuned $R=15.80$ captures 90.1%.</small></div>
 <figure><img src="figures/poster_review_counterfactual.svg" alt="Realized full-event counterfactual advantage for two positive shadow prices"></figure>
 <div class="comparison">
  <div><strong class="bad">−584.50 AUD</strong>Step 443 · shadow +72.09/MWh</div>
  <div><strong class="good">+833.91 AUD</strong>Step 516 · shadow +172.63/MWh</div>
 </div>
 <p class="note">Across 28 boundary counterfactuals, local LP dual vs long-horizon return has Spearman $\rho = -0.098$.</p>
</article>

<article>
 <div class="label">6 · Trust checks &amp; representability</div>
 <h2>Limiting cases, anti-leakage &amp; inverse certificates</h2>
 <div class="counts">
  <div class="count"><b>532 passed</b><span>Unit, physics, causality &amp; limiting-case tests (flat-price $\le 10^{-6}$, zero-FCAS $= 0$, bit-identical future-mutation check).</span></div>
  <div class="count"><b>$&lt; 3\times 10^{-8}$</b><span>Single-state 10-band inverse regret (AUD); 49/63 fixed-weight joint certificates (14 unresolved).</span></div>
  <div class="count"><b>24.7065</b><span>Certified reduced-model CVaR minimax value ($3.05\times 10^{-8}$ bracket; old 315.09 witness withdrawn).</span></div>
 </div>
 <p class="callout"><b>Core takeaway:</b> Value-function learning ($V_\phi$) + causal multi-step GBDT MPC achieves strong in-region gains where heuristic reserve rules and local shadows fail — and regional adaptation unlocks South Australia too.</p>
</article>

<footer>
 <p><strong>Grid &amp; startup impact</strong><br>Behind-the-meter PV+BESS operators in renewable-heavy markets earn more by co-optimizing clipped PV absorption, negative-price curtailment &amp; FCAS with learned continuation values (+80k AUD/wk on unseen NSW1 weeks).</p>
 <p><strong>Scope &amp; public code</strong><br>Real AEMO 5-min data (NSW1 + SA1), price-taking dispatch, exogenous activations. Public repo: <b>github.com/mohamedsamirx/RL_Final_Project</b></p>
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
