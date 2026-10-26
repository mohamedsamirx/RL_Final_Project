"""Report all frozen inventory-value results and publishable numeric figures."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter,MaxNLocator
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/inventory_value"
NAMES={"energy_only":"Energy-only MPC","joint_nominal":"Joint nominal MPC","capacity_only":"Capacity-only filter",
       "delivery_cash":"Delivery cash only","fixed_mark":"Fixed inventory mark","mean_linear":"Mean linear value",
       "mean_curve":"Mean value curve","context_linear":"Contextual linear value","context_curve":"Contextual value curve"}
COLORS=["#0072B2","#009E73","#E69F00"]


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
        *["| "+" | ".join(str(v) for v in row)+" |" for row in rows]])


def save(fig,name):
    fig.savefig(OUT/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(OUT/f"{name}.png",dpi=300,bbox_inches="tight")
    plt.close(fig)


def main():
    verification=json.loads((OUT/"verification.json").read_text())
    assert verification["status"]=="passed"
    c=json.loads((OUT/"run_spec.json").read_text())["config"]
    cells=pd.read_csv(OUT/"all_cells.csv")
    contrasts=pd.read_csv(OUT/"contrasts.csv")
    iid=cells[cells.case!="none"]
    means=iid.groupby(["window","method"]).net_value_aud.mean()
    primary=contrasts[contrasts.case!="none"]
    labels=["Context: curve − mean curve","Shape: curve − contextual scalar","Contextual curve − fixed mark"]
    keys=["context_given_curve_aud","shape_given_context_aud","context_curve_minus_fixed_aud"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"axes.grid":True,"grid.alpha":.15,"axes.axisbelow":True,"pdf.fonttype":42,"ps.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    for ax,w,title in zip(axes,c["windows"],["February 2025","June 2025"]):
        block=primary[primary.window==w["name"]]
        for y,(key,color) in enumerate(zip(keys,COLORS)):
            values=block[key].to_numpy()
            ax.hlines(y,values.min(),values.max(),color=color,linewidth=2)
            ax.scatter(values,np.array([y-.08,y,y+.08]),color=color,s=30)
            ax.scatter(values.mean(),y,color="#222222",marker="|",s=180)
        ax.axvline(0,color="#444444",linewidth=1)
        ax.set_yticks(range(3),labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Paired operating-value difference · AUD")
    fig.suptitle("Primary learning contrasts · three synthetic paths per fixed price week; ranges are not CIs",fontsize=11)
    save(fig,"primary_learning_contrasts")

    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout="constrained")
    order=list(NAMES)
    for ax,w,title in zip(axes,c["windows"],["February 2025","June 2025"]):
        block=means.loc[w["name"]]
        effects=[block[m]-block.energy_only for m in order]
        ax.barh(range(len(order)),effects,color=["#999999","#E69F00"]+["#56B4E9"]*5+["#009E73","#0072B2"])
        ax.axvline(0,color="#333333",linewidth=.8)
        ax.set_yticks(range(len(order)),[NAMES[m] for m in order])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Value minus energy-only MPC · AUD")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.suptitle("Policy class matters · IID-path means, same exogenous prices and solar",fontsize=11)
    save(fig,"policy_baselines")

    error_rows,signal_rows=[],[]
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout="constrained")
    for ax,w,title in zip(axes,c["windows"],["February 2025","June 2025"]):
        errors=pd.read_csv(OUT/w["name"]/"heldout_value_errors.csv")
        ctx=float(errors.context_curve_mse.mean())
        mean=float(errors.mean_curve_mse.mean())
        ax.bar([0,1],np.sqrt([mean,ctx]),color=["#999999","#0072B2"])
        ax.set_xticks([0,1],["Mean curve","Contextual curve"])
        ax.set_ylabel("Centered value-curve RMSE · AUD")
        ax.set_title(title)
        error_rows.append([title,f"{np.sqrt(mean):,.2f}",f"{np.sqrt(ctx):,.2f}",f"{100*(1-ctx/mean):.2f}%"])
        market=pd.read_csv(ROOT/"data/expanded"/w["name"]/"market.csv").iloc[6048:]
        signal_rows.append([title,f"{market.RRP.min():,.2f}",f"{market.RRP.max():,.2f}",int((market.RRP>=1000).sum()),int((market.RRP<0).sum())])
    fig.suptitle("Better value prediction does not by itself establish better control",fontsize=11)
    save(fig,"value_prediction_error")

    fig,axes=plt.subplots(3,2,figsize=(12,6.5),layout="constrained")
    for j,(w,title) in enumerate(zip(c["windows"],["February 2025","June 2025"])):
        market=pd.read_csv(ROOT/"data/expanded"/w["name"]/"market.csv").iloc[6048:]
        x=np.arange(len(market))/288
        for i,(col,label,color) in enumerate(zip(["RRP","RAISE6SECRRP","solar_mw"],
            ["Energy price · AUD/MWh","R6 price · AUD/MW/h","Solar · MW"],COLORS)):
            axes[i,j].plot(x,market[col],color=color,linewidth=.9)
            axes[i,j].set_ylabel(label)
            if i==0:
                axes[i,j].set_title(title)
            if i==2:
                axes[i,j].set_xlabel("Days from first test interval · fixed NEM UTC+10")
    save(fig,"input_signals")

    primary_rows=[]
    for w,title in zip(c["windows"],["February","June"]):
        group=primary[primary.window==w["name"]]
        primary_rows.append([title,*[f"{group[k].mean():+,.2f} [{group[k].min():+,.2f}, {group[k].max():+,.2f}]" for k in keys]])
    text="""# Inventory-dependent reserve continuation value: held-out experiment

## Material Passport

Prepared 26 October 2026. This is a **retrospective held-out study with local
chronological fitting**, not a prospective market trial. Its historical dates
were unprocessed and fixed before acquisition; global method design was informed
by later-calendar prior work. No outcome-driven model/parameter selection occurred.
Course/poster/customer tasks are outside this milestone, and prior results stay
unchanged.

**Answer:** this ridge value-curve implementation does not show a consistent
learning advantage. Context conditioning improves global value-target error in
both weeks, but its economic advantage over the unconditioned curve is negligible
in February and negative in June. Extra inventory shape beyond the contextual
scalar adds little. The complete controls prevent attributing an energy-planner
change to learned reserve valuation.

## Primary contrasts

Operating-value differences in AUD. Each entry is mean [min,max] over three
predeclared IID engineering activation paths on the same market week. Ranges
are not confidence intervals or three independent market weeks.

"""
    text+=table(["Week","Contextual curve − mean curve","Contextual curve − contextual scalar","Contextual curve − fixed mark"],primary_rows)
    text+="\n\n![Primary contrasts](primary_learning_contrasts.png)\n\n"
    text+="""The primary effects are computed within identical forecast, conditional energy
planner and realized activation path. Different delivered reserve changes future
SOC, so later energy actions can differ through feedback. The none condition
retains the same assumed activation probability; it is a placebo/misspecification
condition rather than a controller given advance knowledge of no calls.

## Full policy comparison

Inventory-adjusted gross operating value uses realized cash less modeled wear
plus the **same training-median inventory mark** for every method. Predicted
learned values are never added to reported revenue. IID means average three
synthetic paths; this is not an estimate of actual NEM reserve activation profit.

"""
    for w,title in zip(c["windows"],["February 17–23, 2025","June 23–29, 2025"]):
        block=cells[cells.window==w["name"]]
        rows=[]
        for method in order:
            none=block[(block.method==method)&(block.case=="none")].net_value_aud.iloc[0]
            paths=block[(block.method==method)&(block.case!="none")].net_value_aud
            rows.append([NAMES[method],f"{none:,.2f}",f"{paths.mean():,.2f}",f"[{paths.min():,.2f}, {paths.max():,.2f}]",
                         f"{paths.mean()-means.loc[w['name'],'energy_only']:+,.2f}"])
        text+=f"### {title}\n\n"+table(["Method","No calls","IID mean","IID range","IID mean − energy-only"],rows)+"\n\n"
    text+="![Policy baselines](policy_baselines.png)\n\n"
    text+="""### Why a large headline gain would be misleading

For the contextual curve versus joint nominal MPC, the identity below separates
switching to energy-first planning from the fixed delivery-value control and the
additional learned curve. The terms are differences of means on the same paths.

"""
    rows=[]
    for w,title in zip(c["windows"],["February","June"]):
        v=means.loc[w["name"]]
        terms=[v.energy_only-v.joint_nominal,v.fixed_mark-v.energy_only,v.context_curve-v.fixed_mark]
        np.testing.assert_allclose(sum(terms),v.context_curve-v.joint_nominal,atol=1e-8)
        rows.append([title,*[f"{x:+,.2f}" for x in terms],f"{v.context_curve-v.joint_nominal:+,.2f}"])
    text+=table(["Week","Energy-first change","Fixed-value reserve filter","Learned curve beyond fixed","Total vs joint"],rows)
    text+="""

In June, most of the apparent contextual-curve gain over joint MPC already
exists for energy-only MPC. It is not a learned inventory-value gain. In February,
joint nominal MPC remains stronger than the energy-first filters. The known
delivery-cash and average-linear controls also remain visible; the contextual
curve is not the best method in either week. These are policy-class and
conditional realized differences, not a claim that joint optimization is
intrinsically inferior or reserve access has negative optimal value.

### The June scheduling loss also exists without activation

"""
    ledger=pd.read_csv(OUT/"no_activation_joint_ledger.csv")
    rows=[]
    for row in ledger.itertuples():
        rows.append(["February" if "february" in row.window else "June",f"{row.battery_schedule_cash_change_aud:+,.2f}",
            f"{row.curtailment_cash_change_aud:+,.2f}",f"{row.reserve_capacity_cash_change_aud:+,.2f}",
            f"{row.negative_wear_change_aud+row.terminal_inventory_change_aud:+,.2f}",f"{row.total_value_change_aud:+,.2f}"])
    text+=table(["Joint − energy-only, no calls","Battery schedule cash","Curtailment cash","Reserve capacity cash","Wear + inventory","Total"],rows)
    text+="""

The June zero-call loss is AUD 6,502.56: battery scheduling cash loses AUD 7,208.85
while capacity payments add AUD 836.00. The combined energy-export difference on
the 62 price intervals at or above AUD 1,000/MWh is −AUD 7,387.00; other intervals
partly offset it. The component ledger reconciles exactly. Activation consumption
cannot explain a loss in a zero-activation comparison. This identifies a joint
energy-scheduling/forecast issue worth investigating; it does not identify its
unique cause or establish that a particular new planner will fix it.

## Value-prediction evidence and limits

At 24 fixed complete-horizon origins per block, hindsight energy-only continuation
curves are computed after controller outcomes, without refitting. They measure
prediction of that six-hour target, not true infinite-horizon joint value.

"""
    text+=table(["Week","Mean-curve RMSE","Contextual-curve RMSE","Contextual MSE reduction"],error_rows)
    text+="\n\n![Value error](value_prediction_error.png)\n\n"
    text+="""A post-outcome diagnostic in `value_margin_diagnostics.csv` also checks bounded
one-call depletion differences and a one-step reserve-margin proxy at the
energy-only reference state. It uses hindsight continuation with issued current
forecasts held fixed. Its regret is not realized episode regret or a deployable
oracle policy. Only 19/24 February and 9/24 June probe states permit reserve.
Those diagnostics can improve even when closed-loop financial value does not;
they cannot identify a single failure cause.

The learner has only 51 coarse, nonoverlapping six-hour teaching origins per block,
21 SOC knots and fixed ridge alpha=100. Labels describe energy/solar continuation
and exclude future reserve income/activation. Sparse data, that proxy mismatch,
the ridge class, low reserve exposure and the energy-first restriction remain
plausible limitations, not individually proven causes. Fitting adjacent value
differences with the same linear ridge operator is algebraically equivalent to
differencing fitted curves; simply relabeling the target would not fix it.

## Data and activation

"""
    text+=table(["Week","Minimum energy price","Maximum energy price","Intervals ≥ AUD 1,000/MWh","Negative intervals"],signal_rows)
    text+="\n\n![Every input signal](input_signals.png)\n\n"
    text+="""AEMO NSW1 prices and NYNGAN1 observed SCADA are joined without interpolation,
with solar scaled 20/102. Each test has 2,016 five-minute interval ends in fixed
NEM UTC+10, 00:05 through next-day 00:00. Each local fit uses 14 earlier days,
followed by seven days of causal context. Neither test overlaps any prior
processed window in the saved exposure inventory. Six raw archive hashes are
checked; these are consolidated observations, not reconstructed publication vintages.

The Bernoulli full-interval activation model has declared pi=1/96 and seeds
1701/1702/1703 per block. It is independent of prices/time by construction. The
three paths are shared across methods and are never supplied as future policy
information. Actual FCAS event rates, request ramps, acceptance and compliance
are not inferred. The five-minute full-call guard is a model envelope, not a
statement of the mandatory R6 service duration.

## Method and verification

The common energy-only MPC uses a fixed six-hour forecast horizon even at the
scoring boundary. A reserve filter evaluates current capacity/activation cash,
wear, extra curtailment and expected continuation depletion. Mean/context x
linear/curve controls separate conditioning from inventory shape. Capacity-only,
delivery-cash, fixed-mark and joint nominal controls give simpler alternatives.
All hyperparameters and paths were fixed before outcomes. There is no test-winner
selection, source replacement or course-site update.

"""
    text+=f"""The separate audit passes **66 actual trajectories / 133,056 intervals** and
**112,896 exact reserve-filter checks**. There are 72 logical cells, including six
zero-reserve physical/cash aliases; their exogenous request columns are not
asserted identical. Exact-state caching uses **{verification['unique_planning_solves']:,} unique
planning solves** and **{verification['cache_hits']:,} cache hits**. It never rounds SOC.
All **{verification['original_solver_records']:,} original solver certificates** pass,
including 2,142 training teachers and 1,008 held-out teacher probes. High-relative-
gap records needing absolute certificates: {verification['high_relative_gap_records_with_absolute_certificates']}.

"""
    text+="""Audit checks include raw/source hashes, previous input preservation, local
chronology, restored initial inventory marks, reproduced ridge coefficients,
shared forecasts, every cache identity, every scalar reserve optimum, physical
delivery, cash/activation/wear, daily aggregation and terminal marking. Here
“separate” means another accounting/optimization-check implementation in this
repository, not external replication. The initial parser-audit failure is kept:
saved SOC/query files need round-trip float parsing, while model inputs must use
the same default parser as the frozen runner. Exact model equality was preserved
rather than relaxed, and no controller result was changed.

```bash
PYTHONPATH=src python scripts/download_inventory_value.py
PYTHONPATH=src python scripts/run_inventory_value.py
PYTHONPATH=src python scripts/verify_inventory_value.py
PYTHONPATH=src python scripts/diagnose_inventory_value.py
PYTHONPATH=src python scripts/report_inventory_value.py
PYTHONPATH=src pytest -q
```

The runner intentionally refuses to overwrite an existing run specification or
silently rebuild a partial optimization cache. Reproduce in an isolated checkout
with a fresh output directory, retaining the committed design/config/protocol.
Raw data/market CSVs remain ignored; manifests, fitted arrays, curves, actual
trajectories, query mappings and original solver records are retained.
For the full old-input-preservation audit, the previous processed data caches
listed in `design_lock.json` must also be restored; they are not contained in
the Git repository. The new-window downloader alone does not recreate that
entire prior research history. Numerical generation of this study uses only its
own two windows and unchanged source modules. No new isolated end-to-end
environment reproduction is claimed here.

See the [frozen protocol](../../docs/inventory_value_protocol.md) and
[primary-source review](../../docs/research/inventory_value_review.md). SOC-dependent
opportunity values and value-function prediction are established ideas. This
implementation adapts them to a controlled first-action reserve filter; it is
not a reproduction of the cited neural/DP/market-clearing methods or a new
theoretical breakthrough. Stronger joint activation-aware planning and learning
decision-relevant depletion values are possible next hypotheses, not validated
methods. Two price weeks and three paths cannot establish broad reliability,
significance, commercial profit, emissions savings or a universal method ranking.
"""
    (OUT/"README.md").write_text(text)
    print(OUT/"README.md")


if __name__=="__main__":
    main()
