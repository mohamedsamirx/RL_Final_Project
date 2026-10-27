"""Fixed forecast variants, exact planning reuse and matched activation paths."""
import numpy as np
from solar_bidding.fcas import solve_joint
from run_confirmatory import solver_telemetry


def activation_paths(n, config, window_id):
    cases = {'none': np.zeros(n)}
    for seed in config['activation_seeds']:
        rng = np.random.default_rng(np.random.SeedSequence([
            config['activation_seed_salt'], seed, window_id]))
        cases[f'iid_{seed}'] = (rng.uniform(size=n) < config['activation_probability']).astype(float)
    return cases


def issue_for(points, previous_q, offset, variant):
    issue = points[offset].copy()
    if variant == 'persistence':
        issue[:, 1] = previous_q[offset]
    elif variant != 'original':
        raise ValueError('Unknown forecast variant')
    return issue


class Planner:
    def __init__(self, battery, points, previous_q, start, terminal):
        self.b, self.points, self.previous_q = battery, points, previous_q
        self.start, self.terminal = start, terminal
        self.cache, self.rows = {}, []

    def query(self, t, energy, limit, variant):
        key = (int(t), float(energy).hex(), float(limit).hex(), variant)
        if key in self.cache:
            action, identity = self.cache[key]
            return action.copy(), identity, True
        issue = issue_for(self.points, self.previous_q, t-self.start, variant)
        with solver_telemetry() as records:
            plan = solve_joint(self.b, energy, issue[None], self.terminal, limit)
        identity = len(self.rows)
        action = plan.controls[0].copy()
        self.rows.append(dict(solve_id=identity, decision_index=int(t), energy_mwh=energy,
            energy_hex=key[1], reserve_limit=limit, variant=variant, horizon=len(issue),
            forecast_p=issue[0, 0], forecast_q=issue[0, 1], forecast_solar=issue[0, 2],
            predicted_return_aud=plan.returns[0], solve_seconds=plan.seconds,
            **records[0], **{f'control_{i}':float(v) for i,v in enumerate(action)}))
        self.cache[key] = (action, identity)
        return action.copy(), identity, False
