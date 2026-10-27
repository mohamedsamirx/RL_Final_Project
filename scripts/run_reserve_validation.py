"""Execute the locked four-season historical reserve forecast comparison."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import scipy
from solar_bidding.fcas import execute_joint
from solar_bidding.fcas_learning import JointForecaster
from solar_bidding.model import Battery
from solar_bidding.scenario import empirical_cvar
from inventory_value_core import choose_reserve
from reserve_validation_core import Planner, activation_paths

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/reserve_validation'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def simulate(frame, c, planner, method, case, activation, terminal):
    b = planner.b
    energy = b.initial_mwh
    rows, queries, filters = [], [], []
    grid = np.arange(21, dtype=float)
    curve = terminal*(grid-10)
    limit = 4. if method in ['joint_nominal', 'q_persistence'] else 0.
    variant = 'persistence' if method == 'q_persistence' else 'original'
    for offset, t in enumerate(range(planner.start, len(frame))):
        before = energy
        action, identity, hit = planner.query(t, energy, limit, variant)
        if method == 'fixed_mark':
            p, q, z = planner.points[offset, 0]
            r, gain, candidates, _ = choose_reserve(b, energy, action, p, q, z,
                c['activation_probability'], grid, curve)
            action[5] = r
            filters.append(dict(decision_index=t, solve_id=identity, energy_mwh=before,
                chosen_reserve_mw=r, predicted_gain_aud=gain, candidate_count=len(candidates)))
        row = execute_joint(b, energy, action, float(frame.RRP.iloc[t]),
            float(frame.RAISE6SECRRP.iloc[t]), float(frame.solar_mw.iloc[t]), float(activation[offset]))
        energy = row['energy_mwh']
        row['timestamp'] = str(frame.timestamp.iloc[t])
        rows.append(row)
        queries.append(dict(decision_index=t, energy_mwh=before, energy_hex=float(before).hex(),
            solve_id=identity, cache_hit=hit, reserve_limit=limit, variant=variant))
    tr = pd.DataFrame(rows)
    daily = []
    for offset in range(0, len(tr), 288):
        part = tr.iloc[offset:offset+288]
        cash = float(part.reward_aud.sum())
        mark = terminal*(part.energy_mwh.iloc[-1]-part.energy_before_mwh.iloc[0])
        passive = float((part.price*np.minimum(part.solar_mw, b.connection_mw)/12).sum())
        daily.append(dict(start=part.timestamp.iloc[0], cash_aud=cash,
            inventory_mark_aud=mark, passive_solar_aud=passive, net_value_aud=cash+mark,
            incremental_value_aud=cash+mark-passive))
    daily = pd.DataFrame(daily)
    metrics = dict(method=method, case=case, controller_intervals=len(tr), days=len(daily),
        net_value_aud=float(daily.net_value_aud.sum()), cash_aud=float(tr.reward_aud.sum()),
        inventory_mark_aud=terminal*(energy-b.initial_mwh), final_energy_mwh=energy,
        capacity_cash_aud=float(tr.capacity_cash_aud.sum()),
        activation_cash_aud=float(tr.activation_energy_cash_aud.sum()),
        activation_mwh=float(tr.activation_energy_mwh.sum()), requested_full_intervals=int(activation.sum()),
        enabled_capacity_mw_h=float(tr.enabled_reserve_mw.sum()/12),
        degradation_aud=float(tr.degradation_aud.sum()),
        worst_daily_incremental_aud=float(daily.incremental_value_aud.min()),
        daily_cvar_loss_75_aud=empirical_cvar(-daily.incremental_value_aud, .75),
        terminal_aud_mwh=terminal, planning_queries=len(queries),
        unique_new_solves=sum(not q['cache_hit'] for q in queries),
        activation_historical=False, capacity_assumed_enabled=True)
    return tr, daily, pd.DataFrame(queries), pd.DataFrame(filters), metrics


def run_window(window_id, c):
    w = c['windows'][window_id]
    folder = OUT/w['name']
    folder.mkdir()
    frame = pd.read_csv(ROOT/'data/expanded'/w['name']/'market.csv')
    frame.timestamp = pd.to_datetime(frame.timestamp)
    start = (c['train_days']+c['context_days'])*288
    end = c['train_days']*288
    assert len(frame) == 8064 and len(frame)-start == 2016
    assert str(frame.timestamp.iloc[start]) == w['test_start']
    assert str(frame.timestamp.iloc[-1]) == w['test_end']
    model = JointForecaster(frame, c)
    points = model.point_cube(frame, start, len(frame))
    previous_q = frame.RAISE6SECRRP.iloc[start-1:len(frame)-1].to_numpy()
    terminal = float(frame.RRP.iloc[:end].median())
    np.savez_compressed(folder/'forecast_model.npz', points=points,
        price_initial_weights=model.initial_weights, previous_q=previous_q)
    write_json(folder/'fit_metadata.json', dict(train_end_exclusive=end,
        feature_last_training_origin=end-c['horizon'],
        last_training_target=end-1, test_start=start, terminal_aud_mwh=terminal,
        ridge_alpha=c['ridge_alpha'], refit_on_context_or_test=False))
    cases = activation_paths(len(frame)-start, c, window_id)
    pd.DataFrame(dict(timestamp=frame.timestamp.iloc[start:].astype(str).to_numpy(),
        **cases)).to_csv(folder/'activation_paths.csv', index=False)
    planner = Planner(Battery(**c['battery']), points, previous_q, start, terminal)
    metrics, aliases = [], []
    for method in c['methods']:
        for case, activation in cases.items():
            if method == 'energy_only' and case != 'none':
                aliases.append(dict(window=w['name'], method=method, case=case,
                    source_case='energy_only_none', source_queries='energy_only_none_queries.csv',
                    equivalence='Physical/cash/queries only; request fractions reconstructed from activation_paths'))
                continue
            tr, daily, queries, filters, result = simulate(frame, c, planner,
                method, case, activation, terminal)
            stem = f'{method}_{case}'
            tr.to_csv(folder/f'{stem}_trajectory.csv', index=False)
            daily.to_csv(folder/f'{stem}_daily.csv', index=False)
            queries.to_csv(folder/f'{stem}_queries.csv', index=False)
            if len(filters):
                filters.to_csv(folder/f'{stem}_filter.csv', index=False)
            result['window'] = w['name']
            metrics.append(result)
            write_json(folder/f'{stem}_metrics.json', result)
            pd.DataFrame(planner.rows).to_csv(folder/'planning_solver.csv', index=False)
            pd.DataFrame(metrics).to_csv(folder/'metrics.csv', index=False)
            write_json(folder/'progress.json', dict(actual_runs=len(metrics), total_actual_runs=13,
                latest=stem, unique_solves=len(planner.rows)))
            print(w['name'], 'RUN', len(metrics), 13, stem,
                  'SOLVES', len(planner.rows), flush=True)
    pd.DataFrame(aliases).to_csv(folder/'aliases.csv', index=False)
    write_json(folder/'COMPLETE.json', dict(actual_runs=len(metrics), aliases=len(aliases),
        intervals=sum(m['controller_intervals'] for m in metrics), unique_solves=len(planner.rows)))
    return metrics, aliases


def main():
    c = json.loads((ROOT/'configs/reserve_validation.json').read_text())
    lock = json.loads((OUT/'design_lock.json').read_text())
    eligibility = json.loads((OUT/'eligibility.json').read_text())
    assert eligibility['classified_before_model_fits']
    eligible_ids = [w['window_id'] for w in eligibility['windows'] if w['status'] == 'eligible']
    assert eligible_ids
    assert digest(ROOT/'configs/reserve_validation.json') == lock['config_sha256']
    assert digest(ROOT/'docs/reserve_validation_protocol.md') == lock['protocol_sha256']
    if (OUT/'run_spec.json').exists():
        raise RuntimeError('Existing run preserved; no overwrite or silent resume')
    sources = [Path(__file__), ROOT/'scripts/reserve_validation_core.py',
        ROOT/'scripts/download_reserve_validation.py', ROOT/'scripts/inventory_value_core.py',
        ROOT/'scripts/run_confirmatory.py', ROOT/'scripts/download_fcas.py', ROOT/'scripts/download_data.py',
        ROOT/'configs/reserve_validation.json', ROOT/'docs/reserve_validation_protocol.md',
        OUT/'design_lock.json', OUT/'eligibility.json', ROOT/'docs/reserve_validation_data_addendum.md', *sorted((ROOT/'src/solar_bidding').glob('*.py'))]
    for i in eligible_ids:
        w = c['windows'][i]
        sources += [ROOT/'data/expanded'/w['name']/name for name in ['market.csv', 'manifest.json', 'quality.json']]
    for entry in eligibility['windows']:
        if entry['status'] == 'data_unavailable':
            sources.append(ROOT/entry['failure_path'])
            sources += [ROOT/'data/expanded'/entry['window']/name for name in ['manifest.json', 'quality.json']]
    for old in lock['processed_exposure']:
        assert digest(ROOT/old['path']) == old['sha256']
    spec = dict(config=c, source_hashes={str(p.relative_to(ROOT)):digest(p) for p in sources},
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        parallel_workers=2, interpretation='Retrospective disjoint historical outcome holdouts; no tuning or winner selection')
    write_json(OUT/'run_spec.json', spec)
    write_json(OUT/'execution_lock.json', dict(frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        spec_sha256=digest(OUT/'run_spec.json')))
    metrics, aliases = [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_window, i, c) for i in eligible_ids]
        for future in as_completed(futures):
            results, mappings = future.result()
            metrics.extend(results)
            aliases.extend(mappings)
            pd.DataFrame(metrics).sort_values(['window', 'method', 'case']).to_csv(OUT/'metrics.csv', index=False)
            pd.DataFrame(aliases).sort_values(['window', 'case']).to_csv(OUT/'aliases.csv', index=False)
            write_json(OUT/'progress.json', dict(actual_runs=len(metrics), total=13*len(eligible_ids)))
    assert len(metrics) == 13*len(eligible_ids) and len(aliases) == 3*len(eligible_ids)
    write_json(OUT/'COMPLETE.json', dict(status='complete' if len(eligible_ids)==4 else 'complete_with_data_failure',
        planned_windows=4, completed_windows=len(eligible_ids), unavailable_windows=4-len(eligible_ids),
        planned_logical_cells=64, unavailable_logical_cells=16*(4-len(eligible_ids)),
        actual_runs=len(metrics), aliases=len(aliases),
        logical_cells=16*len(eligible_ids), actual_intervals=sum(m['controller_intervals'] for m in metrics)))


if __name__ == '__main__':
    main()
