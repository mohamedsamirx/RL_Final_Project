"""Tree-budget matched value/advantage and absolute-Q predictors."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from expert_selector_core import array_digest, branch_targets


class TwoStreamQ:
    def __init__(self, first, second, kind):
        self.first, self.second, self.kind = first, second, kind
        self.n_features_in_ = first.n_features_in_

    def predict(self, x):
        first, second = self.first.predict(x), self.second.predict(x)
        if self.kind == 'advantage':
            return first[:,None]+second-second.mean(axis=1,keepdims=True)
        if self.kind == 'absolute_split':
            return (first+second)/2
        raise ValueError('Unknown predictor')


def fit_targets(x, targets, weights, config, seed, kind):
    if kind not in ['advantage','absolute_split']:
        raise ValueError('Unknown predictor')
    params=dict(config['forest'],n_estimators=config['stream_trees'])
    first=ExtraTreesRegressor(**params,random_state=seed)
    second=ExtraTreesRegressor(**params,random_state=seed+config['stream_seed_offset'])
    if kind=='advantage':
        value=targets.mean(axis=1)
        advantage=targets-value[:,None]
        first.fit(x,value,sample_weight=weights)
        second.fit(x,advantage,sample_weight=weights)
    else:
        first.fit(x,targets,sample_weight=weights)
        second.fit(x,targets,sample_weight=weights)
    return TwoStreamQ(first,second,kind)


def error_decomposition(prediction, targets, weights):
    error=prediction-targets
    common=error.mean(axis=1)
    centered=error-common[:,None]
    total=float(np.average(np.mean(error**2,axis=1),weights=weights))
    value=float(np.average(common**2,weights=weights))
    advantage=float(np.average(np.mean(centered**2,axis=1),weights=weights))
    np.testing.assert_allclose(total,value+advantage,atol=1e-9,rtol=1e-12)
    return dict(weighted_fit_mse=total,common_fit_mse=value,advantage_fit_mse=advantage,
                pairwise_gap_fit_mse=2*advantage)


def fit_iterations(data,config,seed,kind,no_soc=False):
    x=data['X'][:,1:] if no_soc else data['X']
    n=len(x)
    context=np.broadcast_to(data['next_context'][:,None,None,:],(n,4,2,data['next_context'].shape[1]))
    next_x=np.concatenate([data['next_soc'][:,:,:,None]/config['battery']['capacity_mwh'],context],axis=-1).reshape(n*8,-1)
    if no_soc:
        next_x=next_x[:,1:]
    model,first,trace=None,None,[]
    for k in range(1,config['fqi_iterations']+1):
        maximum=np.zeros((n,4,2)) if model is None else model.predict(next_x).max(axis=1).reshape(n,4,2)
        target=branch_targets(data['reward'],maximum,config['activation_probability'])
        value=target.mean(axis=1)
        advantage=target-value[:,None]
        model=fit_targets(x,target,data['weight'],config,seed,kind)
        prediction=model.predict(x)
        trace.append(dict(iteration=k,targets_sha256=array_digest(target),
            value_target_sha256=array_digest(value),advantage_target_sha256=array_digest(advantage),
            next_max_sha256=array_digest(maximum),prediction_sha256=array_digest(prediction),
            target_min=float(target.min()),target_max=float(target.max()),
            **error_decomposition(prediction,target,data['weight'])))
        if k==1:
            first=model
    return model,first,trace
