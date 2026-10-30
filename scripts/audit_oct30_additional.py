"""Additional source-level solar and daily-concentration checks; no reoptimization."""
from pathlib import Path
import zipfile,io,csv,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/review_2026_10_30'


def main():
    probe=pd.read_csv(ROOT/'reports/solar_availability/solar_availability_probe.csv',float_precision='round_trip')
    summary=json.loads((ROOT/'reports/solar_availability/solar_availability_probe.json').read_text())
    rows=[];duplicates=0
    for source,expected in summary['source_hashes'].items():
        path=ROOT/source;assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        with zipfile.ZipFile(path) as outer:
            for name in outer.namelist():
                with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                    header=None
                    for r in csv.reader(io.TextIOWrapper(inner.open(inner.namelist()[0]),encoding='utf-8-sig')):
                        if r[:3]==['I','DISPATCH','REGIONSUM']:header=r
                        if r[:3]!=['D','DISPATCH','REGIONSUM']:continue
                        assert header and len(header)==len(r)
                        d=dict(zip(header,r))
                        if d['REGIONID']!='NSW1' or d.get('INTERVENTION','0')!='0':continue
                        rows.append({k:d[k] for k in ['SETTLEMENTDATE','SS_SOLAR_UIGF','SS_SOLAR_AVAILABILITY','SS_SOLAR_CLEAREDMW']})
    data=pd.DataFrame(rows).sort_values('SETTLEMENTDATE').reset_index(drop=True)
    assert len(data)==2016 and not data.SETTLEMENTDATE.duplicated().any()
    assert np.array_equal(data.SETTLEMENTDATE,probe.SETTLEMENTDATE)
    for k in ['SS_SOLAR_UIGF','SS_SOLAR_AVAILABILITY','SS_SOLAR_CLEAREDMW']:np.testing.assert_allclose(data[k].astype(float),probe[k],atol=1e-10,rtol=0)
    market=pd.read_csv(ROOT/'reports/mechanism_replication/calendar_01/market.csv',float_precision='round_trip').iloc[6048:]
    np.testing.assert_allclose(probe.plant_mw,market.solar_mw,atol=1e-12,rtol=0)
    assert abs(probe.plant_mw.corr(probe.SS_SOLAR_UIGF)-summary['correlation_plant_uigf'])<1e-12
    f=ROOT/'reports/mechanism_replication/calendar_01'
    details=pd.read_csv(f/'posthoc_daily_details.csv') if (f/'posthoc_daily_details.csv').exists() else None
    # Independently reconstruct daily differences from the saved per-day ledgers.
    checks=0
    for family in ['fqi','adv_fqi','q24_gap']:
        for seed in [42,43,44]:
            for path in [1701,1702,1703]:
                base=pd.read_csv(f/f'joint_{path}_daily.csv',float_precision='round_trip');actual=pd.read_csv(f/f'{family}_{seed}_{path}_daily.csv',float_precision='round_trip')
                assert np.array_equal(actual.start,base.start)
                weekly=pd.read_csv(f/'summary.csv');row=weekly[(weekly.family==family)&(weekly.seed==seed)&(weekly.path==path)].iloc[0]
                assert abs(float((actual.incremental_value_aud-base.incremental_value_aud).sum())-row.delta_aud)<1e-6
                checks+=1
    (OUT/'additional_checks.json').write_text(json.dumps(dict(passed=True,solar_raw_nonintervention_rows=len(data),solar_signal_correlations_reconstructed=True,daily_to_weekly_reconciliations=checks,august_2025_unacquired=not bool(list((ROOT/'data/raw').glob('*202508*.zip')))),indent=2)+'\n')
    print('Additional raw solar and 27 daily/weekly reconciliations pass')


if __name__=='__main__':main()
