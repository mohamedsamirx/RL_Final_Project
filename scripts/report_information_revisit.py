"""Report the corrected, common-interval information audit."""
from pathlib import Path
import json
from zoneinfo import ZoneInfo
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/review_2026_10_30/information_corrected'


def main():
    assert json.loads((OUT/'verification.json').read_text())['passed']
    panel=pd.read_csv(OUT/'panel.csv');p=panel[panel.lag_seconds==0].copy();p.timestamp=pd.to_datetime(p.timestamp)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10.5,4),layout='constrained')
    for name,label,color in [('actual','Realized','#333333'),('ridge','Correctly aligned ridge','#b25b9b'),('persistence','Persistence','#999999'),('aemo','P5 report generated before interval start','#26779b')]:
        ax.plot(p.timestamp,p[name],label=label,color=color,linewidth=1.3)
    ax.axhline(0,color='gray',linewidth=.7);ax.set_ylabel('NSW1 price (AUD/MWh)');ax.set_xlabel('Activity day October 26, 2026 — NEM time (UTC+10)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=ZoneInfo('Etc/GMT-10')));ax.legend(frameon=False,ncol=2,fontsize=9)
    ax.set_title('Correct timestamp join; report-generation time is an availability proxy')
    for ext in ['png','pdf']:fig.savefig(OUT/f'corrected_forecasts.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    metrics=pd.read_csv(OUT/'metrics.csv')
    table='\n'.join(f'| {r.lag_seconds} | {r.forecast} | {r.n} | {r.mae:.2f} | {r.rmse:.2f} | {r.negative_forecasts} |' for r in metrics.itertuples())
    ledger=json.loads((OUT/'accounting.json').read_text())
    text=f'''# Corrected V8 information comparison

Supersedes the original V8 panel/report, which used the wrong ridge origins and mixed accounting periods. Original artifacts are preserved. This is a post-outcome correction, not a policy experiment or new holdout. Calendar replication remains1/8.

## Forecast comparison

All models are evaluated on the same eligible timestamps within the activity day October26 00:05 through October27 00:00 (NEM time, UTC+10). Global market indices are mapped to the frozen weekly cube as `global_index−6048`; they are never replaced by reset day indices.

The P5MIN run identifier is an interval-ending label, not an external publication/receipt timestamp. We extract each report's generation timestamp from its filename and independently cross-check the CSV header. Choose the latest non-intervention NSW1 forecast for the target interval whose report generation time, plus the stated delay, is no later than the target interval start. This is a reproducible availability proxy; actual arrival time is unverified. Do not describe it as a verified deployable information set.

| Assumed generation-to-availability delay (seconds) | Forecast | Common intervals | MAE | RMSE | Negative forecasts |
|---|---|---:|---:|---:|---:|
{table}

At delay0, persistence has lower MAE/RMSE than P5MIN; both outperform ridge on these matched intervals. Correct ridge forecasts include39 negative values while realized prices remain positive. The old comparison's zero-negative-ridge count,39.54MAE and claim of a particularly strong official baseline relative to persistence do not survive correction.

The missing first interval at delays0/60 needs a prior-day report outside this archive. Delay300 loses one additional interval. No missing row is silently replaced by a later report and no other archive is acquired. All288 requested intervals and their missingness remain in `panel.csv`. Delays are sensitivity assumptions, not measured network latencies. Persistence also assumes the previous interval price is observable at the decision, as in the existing simulator; its actual release/receipt latency has not been verified. A single post-selected day cannot exclude control-design problems or explain the whole weekly loss.

![Correctly aligned forecasts](corrected_forecasts.png)

## Matched activity-day accounting

Every entry below covers the same288 intervals, independently matched by timestamp to the trajectory:

- Passive solar cash: **{ledger['passive_cash_aud']:,.2f} AUD**.
- Joint MPC cash: **{ledger['joint_cash_aud']:,.2f} AUD**.
- Inventory mark change: **{ledger['inventory_mark_aud']:,.2f} AUD**.
- Joint MPC marked value: **{ledger['joint_marked_aud']:,.2f} AUD**.
- Fixed-trace no-activation cash ledger: **{ledger['fixed_trace_no_activation_cash_aud']:,.2f} AUD**.

The last item removes activation energy cash and its wear on the fixed saved trace. It does not recompute the battery's subsequent SOC, action decisions or terminal inventory, and is not a re-simulated zero-activation policy. The original V8 “joint_marked” value was full-week cash without the inventory mark, compared to one calendar day's passive cash; it is invalid as a comparison.

## Verification and reproduction

The producer is frozen in `spec.json`/`execution_lock.json`. A separate implementation reparses the original archive, selects every report, checks global origin offsets, recomputes metrics and reconstructs matched cash/marks. `verification.json` passes. The initial verifier mistook a short CSV footer for its header; its original source and a narrow amendment are preserved. No producer output changed during that repair.

```bash
PYTHONPATH=src:scripts python scripts/verify_information_revisit.py
PYTHONPATH=src:scripts python scripts/report_information_revisit.py
```

The producer refuses to overwrite this corrected report. No previous numerical artifact, selector, reserve contract, August2025 data or remaining calendar block changed.
'''
    for a,b in [('remains1/8','remains 1/8'),('October26','October 26'),('October27','October 27'),('delay0','delay 0'),('delays0/60','delays 0/60'),('Delay300','Delay 300'),('include39','include 39'),('count,39.54MAE','count, 39.54 MAE'),('All288','All 288'),('same288','same 288'),('}AUD','} AUD'),('August2025','August 2025')]:text=text.replace(a,b)
    (OUT/'README.md').write_text(text)


if __name__=='__main__':main()
