"""Causal expert observations and finite-horizon counterfactual fitted Q learning."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from inventory_value_core import choose_reserve

EXPERTS = ['energy_only', 'joint_nominal', 'q_persistence', 'fixed_mark']


def array_digest(array):
    a = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(a.tobytes()).hexdigest()


def causal_context(frame, points, start, terminal):
    """Only issued forecasts, known time and observations strictly before t."""
    points = np.asarray(points)
    n = len(points)
    origins = start+np.arange(n)
    raw = frame[['RRP', 'RAISE6SECRRP', 'solar_mw']].to_numpy()
    values, names = [], []
    values.append(np.full(n, np.arcsinh(terminal/100.)))
    names.append('training_median_asinh100')
    for channel, scale, label in [(0,100.,'energy'),(1,10.,'reserve')]:
        x = points[:,:,channel]
        for suffix, v in [('now',x[:,0]),('first_hour_mean',x[:,:12].mean(axis=1)),
                          ('second_hour_mean',x[:,12:24].mean(axis=1)),
                          ('hours3to6_mean',x[:,24:].mean(axis=1)),
                          ('minimum',x.min(axis=1)),('maximum',x.max(axis=1))]:
            values.append(np.arcsinh(v/scale))
            names.append(f'issued_{label}_{suffix}')
    for suffix,v in [('now',points[:,0,2]),('mean',points[:,:,2].mean(axis=1)),('maximum',points[:,:,2].max(axis=1))]:
        values.append(v/20.)
        names.append(f'issued_solar_{suffix}')
    for lag in [1,12,288]:
        history = raw[origins-lag]
        for j,scale,label in [(0,100.,'energy'),(1,10.,'reserve'),(2,20.,'solar')]:
            values.append(np.arcsinh(history[:,j]/scale) if j<2 else history[:,j]/scale)
            names.append(f'past_{label}_lag{lag}')
    recent = raw[origins[:,None]-np.arange(1,13)]
    for j,scale,label in [(0,100.,'energy'),(1,10.,'reserve')]:
        for suffix,v in [('mean',recent[:,:,j].mean(axis=1)),('std',recent[:,:,j].std(axis=1))]:
            values.append(np.arcsinh(v/scale))
            names.append(f'past_hour_{label}_{suffix}')
    stamps = pd.DatetimeIndex(frame.timestamp.iloc[origins])
    phase = 2*np.pi*(stamps.hour*60+stamps.minute)/1440
    values += [np.sin(phase),np.cos(phase),stamps.dayofweek.to_numpy()/6.]
    names += ['clock_sin','clock_cos','weekday']
    result = np.column_stack(values)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite policy observation')
    return result,names


def observations(context, energy, capacity=20.):
    e = np.atleast_1d(np.asarray(energy,dtype=float))
    x = np.broadcast_to(np.asarray(context,dtype=float), (len(e),np.asarray(context).shape[-1]))
    return np.column_stack([e/capacity,x])


def expert_action(planner, t, energy, expert, terminal, probability):
    if expert not in EXPERTS:
        raise ValueError('Unknown expert')
    limit = 0. if expert in ['energy_only','fixed_mark'] else 4.
    variant = 'persistence' if expert=='q_persistence' else 'original'
    action, identity, hit = planner.query(t,energy,limit,variant)
    info = {}
    if expert=='fixed_mark':
        p,q,z = planner.points[t-planner.start,0]
        grid = np.arange(21,dtype=float)
        reserve,gain,candidates,_ = choose_reserve(planner.b,energy,action,p,q,z,probability,
                                                   grid,terminal*(grid-10))
        action[5] = reserve
        info = dict(chosen_reserve_mw=reserve,predicted_gain_aud=gain,candidate_count=len(candidates))
    return action,identity,hit,info


def shaped_reward(cash, price, solar, before, after, terminal, connection=15., scale=100.):
    return (cash-price*min(solar,connection)/12+terminal*(after-before))/scale


def branch_targets(rewards, next_maximum, probability):
    rewards,next_maximum = map(np.asarray,(rewards,next_maximum))
    if rewards.shape != next_maximum.shape or rewards.shape[-1]!=2 or not 0<=probability<=1:
        raise ValueError('Invalid activation branch targets')
    return (1-probability)*(rewards[:,:,0]+next_maximum[:,:,0])+probability*(rewards[:,:,1]+next_maximum[:,:,1])


def greedy_choice(scores, tolerance=1e-9):
    scores = np.asarray(scores,dtype=float)
    if scores.shape!=(4,) or not np.isfinite(scores).all():
        raise ValueError('Invalid expert scores')
    return int(np.flatnonzero(scores>=scores.max()-tolerance)[0])


def fqi_fit(data, config, seed, no_soc=False):
    x = data['X'][:,1:] if no_soc else data['X']
    n = len(x)
    next_soc = data['next_soc']
    next_context = np.broadcast_to(data['next_context'][:,None,None,:],(n,4,2,data['next_context'].shape[1]))
    next_x = np.concatenate([next_soc[:,:,:,None]/config['battery']['capacity_mwh'],next_context],axis=-1).reshape(n*8,-1)
    if no_soc:
        next_x = next_x[:,1:]
    model,first,trace = None,None,[]
    for k in range(1,config['fqi_iterations']+1):
        maximum = np.zeros((n,4,2)) if model is None else model.predict(next_x).max(axis=1).reshape(n,4,2)
        targets = branch_targets(data['reward'],maximum,config['activation_probability'])
        model = ExtraTreesRegressor(**config['forest'],random_state=seed)
        model.fit(x,targets,sample_weight=data['weight'])
        prediction = model.predict(x)
        trace.append(dict(iteration=k,targets_sha256=array_digest(targets),
            next_max_sha256=array_digest(maximum),prediction_sha256=array_digest(prediction),
            target_min=float(targets.min()),target_max=float(targets.max()),
            prediction_min=float(prediction.min()),prediction_max=float(prediction.max()),
            weighted_fit_mse=float(np.average(np.square(prediction-targets).mean(axis=1),weights=data['weight']))))
        if k==1:
            first=model
    return model,first,trace
