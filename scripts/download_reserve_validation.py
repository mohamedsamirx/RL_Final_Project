"""Acquire locked windows; retain source failures without changing dates."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
from download_fcas import monthly
from solar_bidding.data import clean_prices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/reserve_validation'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    assert not (OUT/'run_spec.json').exists(), 'Do not acquire/reclassify after execution starts'
    path = ROOT/'configs/reserve_validation.json'
    c = json.loads(path.read_text())
    lock = json.loads((OUT/'design_lock.json').read_text())
    assert digest(path) == lock['config_sha256']
    assert digest(ROOT/'docs/reserve_validation_protocol.md') == lock['protocol_sha256']
    windows = []
    for window_id, w in enumerate(c['windows']):
        target = ROOT/'data/expanded'/w['name']
        target.mkdir(exist_ok=True)
        expected = pd.date_range(pd.Timestamp(w['start'])+pd.Timedelta(minutes=5), periods=8064, freq='5min')
        months = (expected-pd.Timedelta(minutes=5)).to_period('M').unique()
        jobs = [(m, table, c['region'], c['duid']) for m in months
                for table in ['DISPATCHPRICE', 'DISPATCH_UNIT_SCADA']]
        records, manifest = {'DISPATCHPRICE':[], 'DISPATCH_UNIT_SCADA':[]}, []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for table, rows, entry in pool.map(monthly, jobs):
                records[table].extend(rows)
                manifest.append(entry)
                print(w['name'], entry['file'], len(rows), flush=True)
        prices = pd.DataFrame(records['DISPATCHPRICE'])
        prices = prices[pd.to_datetime(prices.SETTLEMENTDATE).isin(expected)]
        solar = pd.DataFrame(records['DISPATCH_UNIT_SCADA'])
        solar = solar[pd.to_datetime(solar.SETTLEMENTDATE).isin(expected)].copy()
        solar['timestamp'] = pd.to_datetime(solar.SETTLEMENTDATE).dt.tz_localize('Etc/GMT-10')
        frame = clean_prices(prices).drop(columns='solar_mw').merge(
            solar[['timestamp', 'SCADAVALUE']], on='timestamp', how='left', validate='one_to_one')
        assert len(frame) == len(expected) and np.array_equal(frame.timestamp.dt.tz_localize(None), expected)
        write_json(target/'manifest.json', sorted(manifest, key=lambda r:r['url']))
        missing = frame.loc[~np.isfinite(frame.SCADAVALUE), 'timestamp'].astype(str).tolist()
        quality = dict(rows=len(frame), first=str(frame.timestamp.iloc[0]), last=str(frame.timestamp.iloc[-1]),
            missing_intervals=len(missing), duplicate_intervals=0, interpolation=False,
            negative_scada_clipped=int((frame.SCADAVALUE<0).sum()), config_sha256=lock['config_sha256'],
            source='Consolidated monthly observations; no publication-vintage reconstruction')
        write_json(target/'quality.json', quality)
        if missing:
            failure_path = OUT/f'data_failure_{w["name"].removeprefix("reserve_validation_")}.json'
            previous = json.loads(failure_path.read_text()) if failure_path.exists() else {}
            failure = dict(previous, window=w['name'], status='data_unavailable', expected_rows=8064,
                missing_solar_timestamps=missing, sources=manifest,
                reason='Missing SCADA observations; no interpolation or replacement dates')
            write_json(failure_path, failure)
            assert not (target/'market.csv').exists()
            windows.append(dict(window=w['name'], window_id=window_id, status='data_unavailable',
                failure_path=str(failure_path.relative_to(ROOT))))
            print('UNAVAILABLE', w['name'], len(missing), flush=True)
            continue
        assert np.isfinite(frame[['RRP','RAISE6SECRRP','SCADAVALUE']]).all().all()
        frame['solar_mw'] = frame.SCADAVALUE.clip(lower=0)*c['solar_capacity_mw']/102
        frame.to_csv(target/'market.csv', index=False)
        windows.append(dict(window=w['name'], window_id=window_id, status='eligible'))
        print('ELIGIBLE', w['name'], len(frame), flush=True)
    write_json(OUT/'eligibility.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        config_sha256=digest(path), design_lock_sha256=digest(OUT/'design_lock.json'),
        addendum_sha256=digest(ROOT/'docs/reserve_validation_data_addendum.md'),
        classified_before_model_fits=True, windows=windows))


if __name__ == '__main__':
    main()
