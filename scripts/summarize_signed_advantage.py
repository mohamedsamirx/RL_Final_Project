"""Rebuild descriptive tables and publication figures from the saved diagnostic."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/signed_advantage'


def main():
    x=pd.read_csv(OUT/'summary.csv')
    families=['fqi','adv_fqi','q24_gap']; names=['FQI','Advantage FQI','Q24 ranker']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.1),layout='constrained')
    aggregate=[]
    colors=['#28658c','#ba6733','#48816b']
    for i,(family,name,color) in enumerate(zip(families,names,colors)):
        g=x[x.family==family]
        means=[g[f'h{h}_sum_aud'].mean() for h in (1,12,24)]+[g.delta_aud.mean()]
        axes[0].plot(range(4),means,'o-',label=name,color=color)
        pos,neg=g.positive_aud.mean(),g.negative_aud.mean()
        axes[1].bar(i,pos,color=color,alpha=.8)
        axes[1].bar(i,neg,color=color,alpha=.35)
        axes[1].plot(i,g.delta_aud.mean(),'ko',markersize=5)
        row=dict(family=family,trajectories=len(g),mean_weekly_delta_aud=float(g.delta_aud.mean()),
                 median_seed_mean_delta_aud=float(g.groupby('seed').delta_aud.mean().median()),
                 mean_positive_aud=float(pos),mean_negative_aud=float(neg),
                 signed_cancellation_fraction=float(1-abs(g.delta_aud.mean())/(pos-neg)))
        for h in (1,12,24):
            n=int(g[f'h{h}_material_comparable'].sum()); d=int(g[f'h{h}_material_sign_disagreements'].sum())
            row.update({f'h{h}_mean_aud':float(g[f'h{h}_sum_aud'].mean()),f'h{h}_mean_correction_aud':float(g[f'h{h}_correction_aud'].mean()),
                        f'h{h}_sign_disagreements':d,f'h{h}_material_comparable':n,f'h{h}_sign_disagreement_fraction':d/n if n else None,
                        f'h{h}_positive_proxy_negative_week_count':int(((g[f'h{h}_sum_aud']>0)&(g.delta_aud<0)).sum())})
        aggregate.append(row)
    axes[0].set_xticks(range(4),['H=1','H=12','H=24','Full week'])
    axes[0].set_ylabel('Mean signed sum / weekly difference (AUD)')
    axes[0].set_title('Short continuation can change the conclusion')
    axes[0].legend(frameon=False)
    axes[1].set_xticks(range(3),names); axes[1].set_ylabel('Mean signed contribution (AUD)')
    axes[1].set_title('Large contributions cancel in the weekly total')
    for ax in axes:
        ax.axhline(0,color='#555555',linewidth=.8); ax.grid(axis='y',alpha=.2)
    fig.supxlabel('Reused July development: all 3 seeds × 3 activation paths per family; no confidence interval',fontsize=9)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'horizon_reconciliation.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.9),layout='constrained')
    for family,name,color,ax in zip(families,names,colors,axes):
        parts=[pd.read_csv(p) for p in OUT.glob(f'{family}_*.csv')]
        z=pd.concat(parts,ignore_index=True)
        z=z[(z.t<=1992)&(z.full_aud.abs()>1)&(z.h24_aud.abs()>1e-6)]
        ax.scatter(z.h24_aud,z.full_aud,s=13,color=color,alpha=.45,rasterized=True)
        ax.axhline(0,color='gray',linewidth=.7);ax.axvline(0,color='gray',linewidth=.7)
        ax.set_title(f'{name}: {int((z.h24_aud*z.full_aud<0).sum())}/{len(z)} opposite signs')
        ax.set_xlabel('H=24 signed advantage (AUD)');ax.set_ylabel('Full-week signed advantage (AUD)')
    fig.supxlabel('Only |full advantage| > 1 AUD, non-tied H24, ≥24 remaining steps; repeated states are not independent samples',fontsize=9)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'advantage_signs.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    (OUT/'aggregate.json').write_text(json.dumps({'aggregation':'Equal average over all 9 seed/path replays within each family; descriptive only','families':aggregate},indent=2)+'\n')


if __name__=='__main__':
    main()
