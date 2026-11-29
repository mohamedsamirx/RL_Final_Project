# Learning to Co-Optimize Solar, Storage & Reserves

**Value-function approximation, receding-horizon MPC, and mechanistic reserve-boundary diagnostics for joint energy and 4-FCAS bidding on the Australian National Electricity Market (NEM).**

IFT6162 · Reinforcement Learning & Optimal Control · Mila / Université de Montréal · Mohamed Samir

- **Public interactive site & formulation:** https://mohamedsamirx.github.io/rl-final-project-site/
- **Public site source:** https://github.com/mohamedsamirx/rl-final-project-site
- **Final A1 landscape poster:** [`reports/final/poster.pdf`](reports/final/poster.pdf)
- **Code & evidence overview:** [`deliverables/evidence/CODE_ACCESS.md`](deliverables/evidence/CODE_ACCESS.md)

> A co-located **20 MW PV + 20 MWh / 10 MW BESS** plant behind a shared **15 MW** grid connection must commit energy bids and 4-market FCAS reserves **before** spot prices, solar irradiance, and exogenous activations are revealed. Solving each interval myopically captures just **7.4%** of hindsight oracle value; embedding a PAVA-concave residual critic $V_\phi(x_t, E)$ inside causal receding-horizon control captures **57.2%** on unseen NSW1 weeks with **0 / 29,664** physical or reserve violations.

---

## 1. Control Formulation ($x_{t+1} = f(x_t, u_t, w_t)$)

- **Plant & Market:** 20 MW solar PV + 20 MWh / 10 MW BESS behind a 15 MW connection limit, bidding every 5 minutes ($\Delta t = \tfrac{5}{60}\,\mathrm{h}$, $\eta_c = \eta_d = 0.95$, wear $c_{\mathrm{wear}} = 10\,\mathrm{AUD/MWh}$, FCAS cap $r_{\max} = 4\,\mathrm{MW}$ per market) across AEMO Energy and 4 FCAS markets (`R6`, `L6`, `RReg`, `LReg`).
- **Causal Information Set ($\mathcal{F}_{t-1}$):** State $x_t = (E_t, \phi_t) \in [0, 20] \times \mathbb{R}^{33}$ uses strictly lagged market/solar values ($< t$), rolling extrema/volatility, regime fractions, and diurnal time-of-day $\tau_t \in \{0,\dots,287\}$.
- **Market Clearing & Dynamics:**
  $$E_{t+1} = E_t + \eta_c\Delta t\bigl(c_t + c_t^{\mathrm{FCAS}}\bigr) - \frac{\Delta t}{\eta_d}\bigl(d_t + d_t^{\mathrm{FCAS}}\bigr)$$
  with $d_t^{\mathrm{FCAS}} = a_t^{\mathrm{R6}} r_t^{\mathrm{R6}} + a_t^{\mathrm{RReg}} r_t^{\mathrm{RReg}}$, $c_t^{\mathrm{FCAS}} = a_t^{\mathrm{L6}} r_t^{\mathrm{L6}} + a_t^{\mathrm{LReg}} r_t^{\mathrm{LReg}}$, online PV curtailment recourse $s_t^{\mathrm{used}} = \mathbf{1}\{\pi_t^{\mathrm{E}} > 0\}\min(s_t,\; (P_{\mathrm{conn}} - d_t + c_t - r_t^{\mathrm{R}})_+)$, and net grid export $g_t^{\mathrm{net}} = s_t^{\mathrm{used}} + d_t - c_t + d_t^{\mathrm{FCAS}} - c_t^{\mathrm{FCAS}}$.
- **Hard Safety Set $\mathcal{U}(E_t)$:** Inverter limits ($d_t + r_t^{\mathrm{R}} \le P_{\max}$, $c_t + r_t^{\mathrm{L}} \le P_{\max}$), 100%-activation worst-case sustainment ($E_t - \tfrac{\Delta t}{\eta_d}(d_t + r_t^{\mathrm{R}}) \ge E_{\min}$, $E_t + \eta_c\Delta t(c_t + r_t^{\mathrm{L}}) \le E_{\max}$), connection headroom ($s_t^{\mathrm{used}} + d_t - c_t + r_t^{\mathrm{R}} \le P_{\mathrm{conn}}$), and mutual exclusivity ($c_t d_t = 0$) guarantee `0` violations across all trajectories.

Full 6-part mathematical derivations are rendered live on the [interactive website](https://mohamedsamirx.github.io/rl-final-project-site/#formulation) and in [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md).

---

## 2. Headline Results (15 Strictly Unseen Weeks · 29,664 Intervals)

Trained strictly pre-Feb 2025 (`44,064` intervals) and evaluated on **7 chronological unseen NSW1 weeks** (`13,536` steps) + **8 unseen cross-region SA1 weeks** (`16,128` steps) with identical causal inputs and exogenous activation seeds:

| Controller | NSW1 (7 wks) Mean Inc. | NSW1 % Oracle | All 15 Wks Mean Inc. | All 15 % Oracle | Violations |
|---|---:|---:|---:|---:|---:|
| Negative-Price PV Curtailment Only | +2,687 AUD/wk | 1.9% | +4,850 AUD/wk | 3.3% | 0 |
| Myopic LP ($H=1$, $V=0$) | +10,748 AUD/wk | 7.7% | +10,777 AUD/wk | 7.4% | 0 |
| Stationary Diurnal SDP ($288\times 21$) | +54,696 AUD/wk | 39.1% | +36,239 AUD/wk | 25.0% | 0 |
| Rolling MILP MPC ($H=36$, diurnal) | +63,869 AUD/wk | 45.7% | +44,359 AUD/wk | 30.6% | 0 |
| Neural-ADP (3-seed concave $V_\phi$ LP) | +63,034 AUD/wk | 45.1% | +39,226 AUD/wk | 27.0% | 0 |
| **Learned-MPC + $V_\phi$ ($H=12$ + concave $V_\phi$)** | **+80,018 AUD/wk** | **57.2%** | **+49,398 AUD/wk** | **34.0%** | **0** |
| Perfect-Foresight MILP Oracle (hindsight bound) | +139,900 AUD/wk | 100.0% | +145,156 AUD/wk | 100.0% | 0 |

### Controlled Mechanism & Transfer Findings

- **NSW1 Dominance & $V_\phi$ Ablation:** Learned-MPC + $V_\phi$ wins **7/7** NSW1 weeks over Rolling MILP MPC (**+16,149 AUD/wk**, `+25.3%`, 95% CI `[+2,548, +33,350]`, $7.4\times$ Myopic) and recovers **54.3 MWh/wk** of clipped solar. Removing $V_\phi$ drops 12-step L-MPC to `+62,738` on NSW1 (`-1,131` vs. MPC) and `+36,459` overall (`-7,901` vs. MPC), proving **+12,939 AUD/wk (14/15 wins; +17,279 / 7/7 in NSW1)** comes directly from concave $V_\phi$.
- **Co-Location & 4-FCAS Synergy:** Joint PV+BESS+FCAS control earns **+7,979 AUD/wk (+11.7%)** above separate assets, driven by `+4,850` negative-price curtailment, `+3,725` 4-FCAS revenue (L-MPC), and `35.0 MWh/wk` clipped-PV absorption. Neural-ADP beats Stationary SDP by **+8,337 AUD/wk (6/7 wins)** on NSW1 and **+2,987 AUD/wk (12/15 wins, 3-seed std 26.3 AUD)** overall.
- **Cross-Region Transfer vs. SA1 Adaptation (8 wks):** Zero-shot NSW1 models trail SA1 Rolling MPC (`+22,606` vs. `+27,289`). Training causally on 9 pre-2026 SA1 datasets (`16,416` intervals) lifts Neural-ADP **+18,678 AUD/wk (8/8 wins)** to `+37,072` (`+9,801` over SA1-adapted SDP, 7/8 wins) and Learned-MPC + $V_\phi$ to **+39,740 AUD/wk** (`26.5%` Oracle vs. `+30,628` for SA1-adapted MPC).
- **Mechanistic Reserve-Boundary & Inverse Diagnostics:** In the single-battery reserve-curve sensitivity audit, adaptive release outperforms coarse `R=16` by `+147.22 AUD/event` (14/14), yet tuned constant `R=15.80` captures `90.1%` (residual `+14.55`, 5/14). Across `19,488` matched states, only `1,294` lie inside the $\delta = 0.4392\,\mathrm{MWh}$ boundary layer and `100` change cleared actions; local LP duals correlate negatively with realized full-horizon counterfactual advantage ($\text{Spearman }\rho = -0.098$, e.g., `−584.50` vs. `+833.91 AUD` at two positive shadows), while robust joint inverse audits converge on `49/63` checks (`14` unresolved, `0` single-critic universal representability).

---

## 3. Repository Structure

| Path | Purpose |
|---|---|
| `src/solar_bidding/` | Core joint co-optimization simulator/solvers (`joint_coopt.py`, `sdp_adp.py`), single-battery LP/CVaR/inverse modules |
| `scripts/` | Full 15-week benchmark, causal ablations, figure generators, and website/poster builders |
| `tests/` | `532` unit, physics, causality/anti-leakage, limiting-case, inverse, and website integrity tests |
| `website/` | Self-contained interactive research site (with bundled offline KaTeX) |
| `deliverables/` | Final A1 landscape poster PDF, synced public website copy, and verification evidence |
| `docs/` | Mathematical specification, code map, reproducibility guide, and defense notes |

---

## 4. Quick Start & Verification

Python 3.11+ is required:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
PYTHONPATH=src:scripts:. pytest -q
```

Re-run the full 15-week joint co-optimization study, ablations, poster build, website build, and provenance check:

```bash
export PYTHONPATH=src:scripts:.
python3 scripts/run_joint_coopt_study.py --run-full
python3 scripts/run_v50_ablations.py
python3 scripts/build_v49_poster.py
python3 scripts/export_v49_downloads.py
python3 scripts/build_presentation.py
python3 scripts/verify_manifest.py
```

Data layout and acquisition notes are documented in [`data/README.md`](data/README.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
