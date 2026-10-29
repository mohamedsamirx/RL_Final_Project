"""Retry only an unavailable data acquisition, retaining the original failed attempt."""
import argparse
import json
import time
import requests
import pandas as pd
from run_mechanism_replication import OUT,CONFIG,verify_lock,run


def main(index,closed_through):
    verify_lock();c=json.loads(CONFIG.read_text());w=c['blocks'][index];folder=OUT/w['name']
    failure=folder/'data_failure.json'
    if not failure.exists() or (folder/'forecast.npz').exists() or (folder/'COMPLETE.json').exists():
        raise RuntimeError('Only a failed pre-fit acquisition may be retried here')
    record=json.loads(failure.read_text())
    # Probe only the known missing official archive. No alternate dates or sources.
    for day in pd.date_range(w['warmup_start'],periods=28):
        for prefix,directory in [('PUBLIC_DISPATCHIS','DispatchIS_Reports'),('PUBLIC_DISPATCHSCADA','Dispatch_SCADA')]:
            path=CONFIG.parents[1]/'data/raw'/f'{prefix}_{day:%Y%m%d}.zip'
            if not path.exists():
                url=f'https://www.nemweb.com.au/Reports/ARCHIVE/{directory}/{path.name}'
                response=requests.head(url,timeout=(15,30),allow_redirects=True)
                if response.status_code!=200:
                    raise RuntimeError(f'Archive still unavailable (HTTP {response.status_code}): {url}; failed attempt preserved')
    attempts=OUT/'attempts';attempts.mkdir(exist_ok=True)
    target=attempts/f'{w["name"]}_{time.time_ns()}_data_failure'
    folder.rename(target)
    (target/'retry_record.json').write_text(json.dumps(dict(original_failure=record,retry_dates=w,policy_results_existed=False),indent=2)+'\n')
    run(index,closed_through)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--block',type=int,required=True);p.add_argument('--closed-through',required=True);a=p.parse_args();main(a.block,a.closed_through)
