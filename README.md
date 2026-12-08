# Learning to Co-Optimize Solar, Storage & Reserves

**Strictly causal value-function approximation, receding-horizon MPC, and mechanistic reserve-boundary diagnostics for joint energy dispatch and 4-FCAS capacity allocation on the Australian National Electricity Market (NEM).**

IFT6162 · Reinforcement Learning & Optimal Control · Mila / Université de Montréal · Mohamed Samir

- **Public interactive site & formulation:** https://mohamedsamirx.github.io/rl-final-project-site/
- **Frozen A1 landscape poster (`d9955d938b51fd46e628d81d393416d748c3ec8a`):** [`reports/final/poster.pdf`](reports/final/poster.pdf)
- **Code & verification overview:** [`deliverables/evidence/CODE_ACCESS.md`](deliverables/evidence/CODE_ACCESS.md)

> A co-located **20 MW PV + 20 MWh / 10 MW BESS** plant behind a shared **15 MW** grid connection must commit decisions **before** spot prices, solar irradiance, and reserve activations are revealed under a price-taking dispatch proxy. Solving each interval myopically captures just **7.7%** on held-out NSW1 windows (**7.4%** overall); embedding a strictly causal $\operatorname{PAVA}_\downarrow$-concave residual critic $V_\phi(x_t, \tau, E)$ inside receding-horizon MILP MPC (`H = 12`, deterministic trajectory) captures **57.0%** of incremental benchmark value on held-out NSW1 windows (**+79,792 AUD/window**, **+11,884 AUD/day**, **7/7 wins** over Rolling MILP MPC; **66.7%** of total net value), while **SA1-Adapted Neural-ADP** (10-band Mean-CVaR LP) wins **8/8** (**+18,678 AUD/window**) under cross-region distribution shift — all with **0 / 29,664** modeled physical or reserve violations per policy.

---

## 1. Control Formulation ($x_{t+1} = f(x_t, u_t, w_t)$)

- **Plant & Market Assumptions:** 20 MW solar PV + 20 MWh / 10 MW BESS behind a 15 MW connection limit ($\Delta t = \tfrac{5}{60}\,\mathrm{h}$, $\eta_c = \eta_d = 0.95$, wear $c_{\mathrm{wear}} = 10\,\mathrm{AUD/MWh}$, FCAS cap $r_{\max} = 4\,\mathrm{MW}$ per market). Evaluated under historical AEMO prices and simulated reserve activations ($a_t^{\mathrm{Reg}} \sim \mathrm{Beta}(1.2, 8.8)$, $a_t^{6\mathrm{s}} \sim \mathrm{Bern}(0.005)\cdot\mathrm{Unif}(0.10, 0.40)$).
- **Two Action Encodings & Where CVaR Is Used:** LP policies (**Myopic LP**, **Stationary SDP**, **Neural-ADP**) submit 10 fixed price-band energy offers plus 4 FCAS capacities $u_t^{\mathrm{LP}} = (q_t^d, q_t^c, \mathbf{r}_t)$, with Mean-CVaR tail risk ($\beta = 0.10, \alpha = 0.10$) active **only** in Stationary SDP and Neural-ADP (not Myopic LP). MILP policies (**Rolling MPC `H=36`**, **Causal Learned-MPC `H=12`**, **Perfect-Foresight MILP**) choose direct power commitments $u_t^{\mathrm{MPC}} = (d_t, c_t, \mathbf{r}_t)$ over deterministic trajectories with **no CVaR** in the horizon objective.
- **Online MILP Fallback & Limitations:** Online `solve_horizon_joint_milp()` uses `time_limit_s = 0.4` with a guaranteed-feasible safe idle fallback ($c_t = d_t = 0, \mathbf{r}_t = 0$) if unsolved; online fallback frequency and step latencies were not logged in the frozen ledger (all 15 full-window benchmark instances converged to `status = 0`, max MIP gap $9.2\times 10^{-5}$).
- **Strict Causality ($\mathcal{F}_{t-1}$):** State $x_t = (E_t, \phi_t) \in [0, 20] \times \mathbb{R}^{33}$ uses strictly lagged market/solar values ($< t$), rolling extrema/volatility, regime fractions, and deterministic calendar time-of-day $\tau_t \in \{0,\dots,287\}$. Both **Neural-ADP** ($V_\phi(x_t, \tau_t, E)$) and **Causal Learned-MPC** ($V_\phi(x_t, \tau_{t+H}, E)$) depend solely on causal features $\phi_t \in \mathcal{F}_{t-1}$ — verified numerically invariant within `rtol = 0, atol = 1e-10` when all market observations $\ge t$ are adversarially mutated.
- **Market Clearing, Dynamics & Hard Safety:**
  $$E_{t+1} = E_t + \eta_c\Delta t\bigl(c_t + c_t^{\mathrm{FCAS}}\bigr) - \frac{\Delta t}{\eta_d}\bigl(d_t + d_t^{\mathrm{FCAS}}\bigr),\qquad s_t^{\mathrm{used}} = \mathbf{1}\{\pi_t^{\mathrm{E}} > 0\}\min\!\Bigl(s_t,\; \bigl(P_{\mathrm{conn}} - d_t + c_t - r_t^{\mathrm{R}}\bigr)_+\Bigr)$$
  Worst-case sustainment ($\delta_{\mathrm{joint}} = 0.8772\,\mathrm{MWh}$), inverter caps, $15\,\mathrm{MW}$ connection headroom, and exclusivity ($c_t d_t = 0$) guarantee `0` violations across all trajectories.

Full 6-part mathematical derivations are rendered live on the [interactive website](https://mohamedsamirx.github.io/rl-final-project-site/#formulation) and in [`docs/MATHEMATICS.md`](docs/MATHEMATICS.md).

---

## 2. Held-Out Benchmark Results (15 Windows · 29,664 Intervals)

Trained strictly pre-Feb 2025 (`44,064` intervals; backward-DP training targets were computed across the full pre-Feb 2025 series before the `85/15` chronological critic split, so internal validation is in-series whereas all **15 external evaluation windows** are strictly disjoint) and evaluated across **7 held-out NSW1 windows** (`13,536` steps: 6 reused earlier-study events + 1 fresh 5-day Nov 2026 window) + **8 held-out cross-region 2026 SA1 windows** (`16,128` steps). All 15 Perfect-Foresight MILP benchmark instances solved to optimality (`status = 0`, max MIP gap $9.2\times 10^{-5}$):

| Controller (Action Type) | NSW1 Mean / Win | NSW1 / Day | NSW1 % Bm | All-15 Mean / Win | All-15 / Day | All-15 % Bm | Viol. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neg-Price PV Curtailment Only | +2,687 AUD | +400 | 1.9% | +4,850 AUD | +706 | 3.3% | 0 |
| Myopic LP ($H=1$, $V=0$, 10-band) | +10,748 AUD | +1,601 | 7.7% | +10,777 AUD | +1,569 | 7.4% | 0 |
| Stationary Diurnal SDP (10-band LP) | +54,696 AUD | +8,146 | 39.1% | +36,239 AUD | +5,277 | 25.0% | 0 |
| Neural-ADP ($V_\phi$, 3-seed, 10-band LP) | +63,034 AUD | +9,388 | 45.1% | +39,226 AUD | +5,713 | 27.0% | 0 |
| Rolling MILP MPC ($H=36$, direct MILP) | +63,995 AUD | +9,531 | 45.7% | +44,418 AUD | +6,469 | 30.6% | 0 |
| **Causal Learned-MPC + $V_\phi$ (direct MILP)** | **+79,792 AUD** | **+11,884** | **57.0%** | **+47,844 AUD** | **+6,968** | **33.0%** | **0** |
| Perfect-Foresight MILP Benchmark ($H=T$) | +139,900 AUD | +20,836 | 100.0% | +145,156 AUD | +21,139 | 100.0% | 0 |

### Controlled Mechanism & Transfer Findings

- **Same-Architecture Comparisons & Scope Qualifier:** Inside the identical 10-band Mean-CVaR LP, **Neural-ADP** improves over Stationary SDP by **+8,337 AUD/win (6/7 wins, CI `[+1,032, +17,621]`)** on NSW1 and **+2,987 AUD/win (12/15 wins, 3-seed std 26.3 AUD)** overall. On NSW1, **Causal Learned-MPC + $V_\phi$ (`H=12`)** wins **7/7** windows over Rolling MILP MPC (`H=36`) by **+15,798 AUD/win** (`+24.7%`, CI `[+2,437, +32,526]`, $7.4\times$ Myopic) and recovers **52.0 MWh/win** of clipped PV (vs. `44.1 MWh/win` for Rolling MPC); across all 15 windows, however, the overall difference vs. Rolling MPC (`+3,426 AUD/win`, `10/15`, CI `[−6,532, +14,769]`) includes zero due to SA1 distribution shift. Even during the volatile 7-day June 2025 NSW1 event, Causal Learned-MPC earns `72,931 AUD` (`~2.35×` Rolling MPC at `31,054 AUD`), yet captures only `18.3%` of the hindsight oracle (`397,614 AUD`) due to premature inventory depletion during sustained spikes.
- **$V_\phi$ Ablation (Approximate Discretized Hindsight-DP Concave Critic):** Replacing $V_\phi$ with a linear terminal mark ($\bar{\pi}=76.72\,\mathrm{AUD/MWh}$) drops 12-step Learned-MPC to `+62,738` on NSW1 (`-1,257` vs. MPC) and `+36,459` overall (`-7,959` vs. MPC); this controlled ablation attributes **+11,385 AUD/win (13/15 wins, CI `[+4,107, +20,590]`)** overall and **+17,055 AUD/win (7/7 wins, CI `[+3,514, +33,299]`)** on NSW1 to replacing the linear terminal value with learned concave $V_\phi$.
- **SA1 Transfer vs. Pre-2026 Adaptation (8 windows):** Zero-shot NSW1 models lose in SA1 to Rolling MPC (`+19,889` Causal L-MPC+$V_\phi$ / `+18,394` N-ADP vs. `+27,289`). Causal pre-2026 SA1 training (`9` historical windows, `CLARESF1`) improves performance on the evaluated SA1 windows: **SA1-Adapted Neural-ADP** rises to **#1 at +37,072 AUD/win (`24.8%` benchmark; `8/8` wins +18,678 over zero-shot; `7/8` wins +9,801 over SA1-adapted SDP)** and Causal L-MPC+$V_\phi$ rises **+12,619 AUD/win (CI `[+375, +27,159]`)** to `+32,508`.
- **Co-Location Incremental Gain:** Joint PV+BESS+FCAS **Neural-ADP** earns **+7,979 AUD/win (+11.7%)** incremental gain over the battery-only Neural-ADP plus passive-solar benchmark (`+4,850` neg-price curtailment, `+3,750` 4-FCAS in L-MPC, `33.7 MWh/win` clipped PV).
- **Earlier 5 MW Standalone-Battery Reserve & Inverse Audit ($\delta = 0.4392\,\mathrm{MWh}$):** Separately on the earlier 5 MW / 20 MWh standalone-battery model, adaptive reserve release gains `+147.22 AUD/event` over coarse `R=16` (`14/14`), yet tuned constant `R=15.80` captures `90.1%` (residual `+14.55`, `5/14`). Only `1,294` of `19,488` matched states differ (`100` cleared actions; `28` counterfactuals with `Spearman ρ = −0.098`, `−584.50` vs. `+833.91 AUD`), and `49/63` fixed-weight joint inverse audits converge (`14` unresolved, `0` representable; `24.7065 AUD` reduced CVaR minimax value).

---

## 3. Repository Structure & Verification

| Path | Purpose |
|---|---|
| `src/solar_bidding/` | Co-opt simulator & solvers (`joint_coopt.py`, `sdp_adp.py`), standalone 5 MW LP/CVaR/inverse modules |
| `scripts/` | 15-window study, causal ablations, AEMO data builders, SVG figures & website bundle builders |
| `tests/` | `535` local tests (`tests/test_joint_coopt.py` + data-free artifact & manifest checks run on GitHub Actions CI) |
| `website/` | Interactive site with bundled offline KaTeX math (`vendor/katex/`) |
| `deliverables/` | Frozen A1 poster PDF (`d9955d938b51fd46e628d81d393416d748c3ec8a`), website bundle & verification data |

**Data-free verification (runs on a fresh clone & matches GitHub CI):**

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev,research,deliverables]'
PYTHONPATH=src:scripts:. python3 scripts/reconstruct_coopt_data.py --check
PYTHONPATH=src:scripts:. pytest -q \
  tests/test_joint_coopt.py tests/test_v49_website.py tests/test_final.py \
  tests/test_v49.py tests/test_scenario_lp.py tests/test_model.py tests/test_bdu_bidding.py
PYTHONPATH=src:scripts:. python3 scripts/verify_manifest.py
```

**Full data reconstruction & end-to-end study reproduction:**

Because bulk AEMO archives (`data/expanded/*/market.csv`) are gitignored, reconstruct the 25 training/evaluation windows first using [`scripts/reconstruct_coopt_data.py`](scripts/reconstruct_coopt_data.py) and [`data/README.md`](data/README.md), then run the full study, ablations, website export, and complete `535`-test suite:

```bash
export PYTHONPATH=src:scripts:.
# 1. Reconstruct all 25 market.csv windows from committed manifests (NYNGAN1 NSW1 & CLARESF1 SA1):
python3 scripts/reconstruct_coopt_data.py --run
python3 scripts/reconstruct_coopt_data.py --check
# 2. Re-run study, ablations, website export, and full local 535-test suite:
python3 scripts/run_joint_coopt_study.py --run-full
python3 scripts/run_v50_ablations.py
python3 scripts/export_v49_downloads.py
python3 scripts/build_presentation.py
pytest -q
```

**Primary References:** Li et al. (2024a, `arXiv:2402.19110`); Li et al. (2024b, `arXiv:2401.15853`); Zheng et al. (2023, *IEEE TPWRS*); Yinjun-Wang & Udell (2026, `arXiv:2606.14050`); Rockafellar & Uryasev (2000). See also [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
