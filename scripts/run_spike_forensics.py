"""Post-outcome June forecast-channel interventions; all truth inputs are oracles."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from solar_bidding.fcas import solve_joint, execute_joint
from solar_bidding.model import Battery
from run_confirmatory import solver_telemetry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/spike_forensics'
SOURCE = ROOT / 'reports/inventory_value/inventory_june_2025'
START = 6048
H = 72


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    c = json.loads((ROOT/'configs/inventory_value.json').read_text())
    market = pd.read_csv(ROOT/'data/expanded/inventory_june_2025/market.csv')
    with np.load(SOURCE/'value_model.npz') as f:
        points = f['points'].copy()
    reference = {m: pd.read_csv(SOURCE/f'{m}_none_trajectory.csv', float_precision='round_trip')
                 for m in ['energy_only', 'joint_nominal']}
    return Battery(**c['battery']), market, points, reference, float(market.RRP.iloc[:4032].median())


def intervention(point, truth, variant):
    """Keep solar/feasible set fixed except the separately labeled all-truth probe."""
    x = point.copy()
    if variant in ['p_truth', 'pq_truth', 'all_truth']:
        x[:, 0] = truth[:, 0]
    if variant in ['q_truth', 'pq_truth', 'all_truth']:
        x[:, 1] = truth[:, 1]
    if variant == 'q_current_truth':
        x[0, 1] = truth[0, 1]
    if variant == 'q_future_truth':
        x[1:, 1] = truth[1:, 1]
    if variant == 'all_truth':
        x[:, 2] = truth[:, 2]
    if variant not in ['forecast', 'p_truth', 'q_truth', 'pq_truth', 'all_truth',
                        'q_current_truth', 'q_future_truth']:
        raise ValueError(variant)
    return x


def execute_plan(b, energy, controls, prices, terminal):
    """Actual zero-call execution, including actual-solar safety curtailment."""
    rows = []
    for action, (p, q, z) in zip(controls, prices, strict=True):
        row = execute_joint(b, energy, action, p, q, z, 0.)
        rows.append(row)
        energy = row['energy_mwh']
    return sum(r['reward_aud'] for r in rows) + terminal*(energy-rows[0]['energy_before_mwh'])


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'spec.json').exists():
        raise RuntimeError('Existing forensic run preserved; use an isolated directory for a fresh run')
    b, market, points, refs, terminal = inputs()
    n = len(points)-H+1  # 1,945 origins: every oracle has all 72 actual observations.
    variants = ['forecast', 'p_truth', 'q_truth', 'pq_truth']
    delta = refs['joint_nominal'].reward_aud-refs['energy_only'].reward_aud
    # Explicit post-outcome sampling, not a fresh hypothesis test.
    offsets = sorted(set(np.linspace(0, n-1, 24, dtype=int).tolist()
                         + delta.iloc[:n].nsmallest(12).index.tolist()
                         + [1062, 1063, 1064, 1065, 1066, 1083, 1084, 1085, 1086, 1088]))
    source_paths = [Path(__file__), ROOT/'configs/inventory_value.json',
                    ROOT/'data/expanded/inventory_june_2025/market.csv', SOURCE/'value_model.npz',
                    *sorted((ROOT/'src/solar_bidding').glob('*.py')),
                    *[SOURCE/f'{m}_none_trajectory.csv' for m in refs]]
    spec = dict(scope='Exploratory post-outcome attribution; preliminary four-origin probes already inspected',
                run_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                source_hashes={str(p.relative_to(ROOT)): digest(p) for p in source_paths},
                start_index=START, horizon=H, replay_intervals=n, terminal=terminal,
                variants=variants, probe_offsets=offsets,
                probe_variants=variants+['q_current_truth', 'q_future_truth', 'all_truth'],
                replay='Common initial 10 MWh; replan each interval; zero activation; forecasts of solar fixed',
                endpoint='Common first 1945 intervals, final 71 omitted for every replay, fixed H=72',
                boundary='Oracle interventions are hindsight diagnostics, never deployable performance estimates',
                inference='One selected historical week; no significance or generalization claim')
    (OUT/'spec.json').write_text(json.dumps(spec, indent=2)+'\n')
    truth_all = market[['RRP', 'RAISE6SECRRP', 'solar_mw']].to_numpy()
    summaries, telemetry, probes, plan_rows = [], [], [], []

    def solve(e, x, limit, tag):
        with solver_telemetry() as records:
            plan = solve_joint(b, e, x[None], terminal, limit)
        telemetry.append(dict(solve_id=len(telemetry), **tag, **records[0]))
        return plan, len(telemetry)-1

    for variant in variants:
        for method, limit in [('energy_only', 0.), ('joint_nominal', 4.)]:
            e = b.initial_mwh
            rows = []
            for i in range(n):
                truth = truth_all[START+i:START+i+H]
                if variant == 'forecast':
                    row = refs[method].iloc[i].to_dict()
                    e = row['energy_mwh']
                else:
                    x = intervention(points[i], truth, variant)
                    plan, identity = solve(e, x, limit, dict(stage='replay', variant=variant, method=method, offset=i))
                    row = execute_joint(b, e, plan.controls[0], *truth[0], 0.)
                    row.update(timestamp=market.timestamp.iloc[START+i], solve_id=identity,
                               forecast_p=x[0, 0], forecast_q=x[0, 1], forecast_solar=x[0, 2])
                    e = row['energy_mwh']
                rows.append(row)
                if i and i % 400 == 0:
                    print('REPLAY', variant, method, i, n, flush=True)
            tr = pd.DataFrame(rows)
            tr.to_csv(OUT/f'{variant}_{method}_trajectory.csv', index=False)
            summaries.append(dict(variant=variant, method=method, intervals=n,
                                  cash_aud=float(tr.reward_aud.sum()),
                                  inventory_mark_aud=terminal*(e-b.initial_mwh),
                                  value_aud=float(tr.reward_aud.sum()+terminal*(e-b.initial_mwh)),
                                  capacity_cash_aud=float(tr.capacity_cash_aud.sum()), final_energy_mwh=e))
            pd.DataFrame(summaries).to_csv(OUT/'replay_summary.csv', index=False)
            pd.DataFrame(telemetry).to_csv(OUT/'solver.csv', index=False)
    for i in offsets:
        truth = truth_all[START+i:START+i+H]
        for state, ref in refs.items():
            e = float(ref.energy_before_mwh.iloc[i])
            for variant in spec['probe_variants']:
                x = intervention(points[i], truth, variant)
                for method, limit in [('energy_only', 0.), ('joint_nominal', 4.)]:
                    plan, identity = solve(e, x, limit, dict(stage='probe', variant=variant,
                                                           method=method, offset=i, reference_state=state))
                    actual = execute_joint(b, e, plan.controls[0], *truth[0], 0.)
                    probes.append(dict(offset=i, timestamp=ref.timestamp.iloc[i], reference_state=state,
                                       energy_mwh=e, variant=variant, method=method, solve_id=identity,
                                       predicted_return_aud=float(plan.returns[0]),
                                       realized_open_loop_return_aud=execute_plan(b, e, plan.controls, truth, terminal),
                                       realized_first_cash_aud=actual['reward_aud'],
                                       forecast_p=x[0, 0], forecast_q=x[0, 1], actual_p=truth[0, 0], actual_q=truth[0, 1],
                                       charge_mw=actual['charge_mw'], discharge_mw=actual['discharge_mw'],
                                       reserve_mw=actual['enabled_reserve_mw']))
                    for k, control in enumerate(plan.controls):
                        plan_rows.append(dict(solve_id=identity, step=k, **{f'control_{j}':v for j,v in enumerate(control)}))
        print('PROBE', i, flush=True)
    pd.DataFrame(probes).to_csv(OUT/'probes.csv', index=False)
    pd.DataFrame(plan_rows).to_csv(OUT/'probe_plans.csv', index=False)
    pd.DataFrame(telemetry).to_csv(OUT/'solver.csv', index=False)
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(status='complete', solves=len(telemetry),
        probe_rows=len(probes), replay_rows=8*n, new_replay_rows=6*n), indent=2)+'\n')


if __name__ == '__main__':
    main()
