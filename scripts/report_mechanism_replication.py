"""Descriptive interim tables; never turn one market block into a panel claim."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mechanism_replication'


def main():
    config=json.loads((ROOT/'configs/mechanism_replication.json').read_text())
    rows=[];completed=[]
    for w in config['blocks']:
        folder=OUT/w['name']
        if not (folder/'verification.json').exists():continue
        assert json.loads((folder/'verification.json').read_text())['passed']
        s=pd.read_csv(folder/'summary.csv')
        for family,g in s.groupby('family',sort=False):
            n=int(g.h24_material_n.sum());op=int(g.h24_opposite_n.sum())
            rows.append(dict(block=w['name'],family=family,mean_delta_aud=float(g.delta_aud.mean()),
                median_seed_mean_delta_aud=float(g.groupby('seed').delta_aud.mean().median()),
                seed_mean_min_aud=float(g.groupby('seed').delta_aud.mean().min()),seed_mean_max_aud=float(g.groupby('seed').delta_aud.mean().max()),
                h24_signed_sum_aud=float(g.h24_sum_aud.mean()),h24_minus_full_aud=float((g.h24_sum_aud-g.delta_aud).mean()),
                h24_material_n=n,h24_opposite_n=op,h24_opposite_fraction=op/n if n else None,
                positive_aud=float(g.positive_aud.mean()),negative_aud=float(g.negative_aud.mean())))
        completed.append(w['name'])
    report=dict(completed_blocks=completed,planned_blocks=8,panel_complete=len(completed)==8,
        interpretation='Descriptive per-block estimates; seeds/path intervals are not independent market blocks; no superiority or promotion claim',
        reporting_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
    (OUT/'interim_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not rows:return
    x=pd.DataFrame(rows);x.to_csv(OUT/'interim_summary.csv',index=False)
    names={'fqi':'FQI','adv_fqi':'Advantage FQI','q24_gap':'Q24 ranker'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10.3,4.1),layout='constrained')
    colors=['#28658c','#ba6733','#48816b']
    # The interim figure shows the first completed block only; complete per-block table stays available.
    d=x[x.block==completed[0]].set_index('family').loc[list(names)]
    positions=np.arange(3)
    axes[0].bar(positions-.17,d.h24_signed_sum_aud,width=.34,color=colors,alpha=.4,label='H24 signed proxy')
    axes[0].bar(positions+.17,d.mean_delta_aud,width=.34,color=colors,label='Actual weekly difference')
    axes[0].set_xticks(positions,list(names.values()));axes[0].set_ylabel('Mean AUD versus joint MPC');axes[0].legend(frameon=False)
    axes[0].set_title('Locked block 1: proxy versus weekly result')
    for i,family in enumerate(names):
        s=pd.read_csv(OUT/completed[0]/'summary.csv');g=s[s.family==family]
        axes[1].scatter(np.full(len(g),i),g.delta_aud,color=colors[i],alpha=.5,s=28)
        axes[1].plot(i,g.delta_aud.mean(),'k_',markersize=18)
    axes[1].set_xticks(positions,list(names.values()));axes[1].set_ylabel('Individual seed/path AUD difference');axes[1].set_title('All nine replays per family; black line = mean')
    for ax in axes:ax.axhline(0,color='gray',linewidth=.8);ax.grid(axis='y',alpha=.2)
    fig.supxlabel(f'Only {len(completed)}/8 calendar blocks completed; one fresh week is not multi-block confirmation',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(OUT/f'interim_block1.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
