"""Frozen inverse-size and baseline forecasts of simultaneous azimuthal flux.

Training moments are averaged by recording. The external test never estimates a
coefficient used for prediction. The separately fitted external (k40, w) is
used only to check compatibility with the registered training intervals.
"""
from pathlib import Path
import hashlib
import json

from .stage1 import HERE, save
from .tracks import block_weights
from .closures import FOLDS, NAMES
import numpy as np
import pandas as pd

V2 = HERE/'results/collective/stage2_v2'
REGISTERED = HERE/'results/collective/stage2_review'
PIN = 'ffac9603e53b0660c055237fbf84caf09fe594fb6f20ca3c3a645c4443544c4c'
SECONDARY = '12afa7cfb7911ca657b030277abdb52abc3a25d6c918e4d2a595a544dc5a2b55'
L0 = 17.565
SIZES = range(16, 31)
COEFFICIENTS = ('k23', 'b', 'w', 'k40')


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def read_protocol():
    file = REGISTERED/'protocol.json'
    if sha(file) != PIN or sha(REGISTERED/'secondary.json') != SECONDARY:
        raise ValueError('Changed review protocol')
    p = json.loads(file.read_text())
    if (sha(V2/'equations.json') != p['inputs']['equations_sha256']
            or sha(V2/'protocol.json') != p['inputs']['v2_sha256']):
        raise ValueError('Changed v2 reference')
    return p


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf8')


def columns(f, length):
    """Same feature meanings as v2, with each arena's own centre radius."""
    n, g, h, r = f['n_link'], f['dn'], f['ddn'], f['r']
    W = (length-r < .25*4.87).astype(float)
    return dict(n=n, dn=g, ddn=h, n_other=n[::-1], dn_other=g[::-1],
                ddn_other=h[::-1], R=r, wall=W)


def epde_prediction(fields, equation):
    if list(equation['terms']) != [NAMES[i] for i in equation['indices']]:
        raise ValueError('Inconsistent EPDE dictionary')
    pred = np.zeros_like(fields['n'])
    for term, beta in zip(equation['terms'], equation['coefficients'], strict=True):
        product = beta
        for key in term.split('*'):
            product = product * fields[key]
        pred += product
    return pred


def data_views(f, length=L0):
    x = columns(f, length)
    return x['dn'], x['n']*x['wall'], f['signs'][:, None, None]*f['jphi']


def moments(f, size, length, weights):
    g, z, t = data_views(f, length)
    d = np.stack((g, (23/size-1)*g, z, t), axis=-1).transpose(1,0,2,3)
    d = d.reshape(len(d), -1, 4)
    links = d.transpose(0,2,1) @ d / d.shape[1]
    return (weights @ links.reshape(len(d), -1)).reshape(-1,4,4)


def fit(gram, inverse=True):
    ids = [0,1,2] if inverse else [0,2]
    a = gram[...,ids,:][...,ids]
    beta = np.linalg.solve(a, gram[...,ids,3,None])[...,0]
    if not inverse:
        return beta
    return np.concatenate([beta, beta[...,:1]-.425*beta[...,1:2]], axis=-1)


def weights(t, seed):
    return np.vstack([np.ones(t), block_weights(t, seed)])/t


def intervals(x):
    return dict(zip(COEFFICIENTS, np.quantile(x,[.025,.975],axis=0).T.tolist()))


def train_fold(mats, means, held, radius):
    train = sorted((s,n) for s in (1,2,3) if s != held for n in SIZES)
    if set(mats) != set(train) or set(means) != set(train):
        raise ValueError('Training must contain exactly the two other series')
    # 0 = full sample, 1..1000 = paired temporal draws for each recording.
    pooled = np.stack([mats[key] for key in train])
    avg = pooled.mean(axis=0)
    beta = fit(avg)
    bootstrap = np.random.default_rng(63000+held).integers(15, size=(1000,2,15))
    samples = pooled[:,0].reshape(2,15,4,4)[np.arange(2)[None,:,None],bootstrap]
    beta_stages = fit(samples.mean(axis=(1,2)))
    profiles = {str(n):np.mean([means[k] for k in train if k[1]==n], axis=0).tolist()
                for n in SIZES}
    return dict(held_series=held, train=[f'S{s}_N{n}' for s,n in train],
                **dict(zip(COEFFICIENTS,beta[0].tolist())),
                constant=fit(avg[0],False).tolist(), limits=intervals(beta_stages),
                block_limits=intervals(beta[1:]), radius=radius.tolist(), profiles=profiles)


def all_series(mats, models):
    """Secondary fit only. The original three validation decisions remain intact."""
    pool = np.stack([mats[s,n] for s in (1,2,3) for n in SIZES])
    beta = fit(pool.mean(axis=0))
    rng = np.random.default_rng(66000)
    series = rng.integers(3, size=(1000,3))
    stages = rng.integers(15, size=(1000,3,15))
    sampled = pool[:,0].reshape(3,15,4,4)[series[...,None],stages]
    limits = intervals(fit(sampled.mean(axis=(1,2))))
    limit = np.sqrt(np.mean([m['rmse_limit']**2 for m in models.values()]))
    return dict(secondary_sha256=SECONDARY,**dict(zip(COEFFICIENTS,beta[0].tolist())),
                limits=limits,block_limits=intervals(beta[1:]),rmse_limit=float(limit))


def profile(model, n, length, radius):
    if n in SIZES:
        if not np.allclose(radius, model['radius']) or length != L0:
            raise ValueError('Incompatible internal grid')
        return np.array(model['profiles'][str(n)])
    if n != 40:
        raise ValueError('Unregistered transfer size')
    # Equal distance to wall. np.interp uses the nearest value outside the grid.
    return np.stack([np.interp(radius+L0-length, model['radius'], p)
                     for p in model['profiles']['30']])


def forecasts(f, n, length, model, eq):
    g,z,t = data_views(f,length)
    mu = profile(model,n,length,f['r'])[:,None,:]
    k,w = model['constant']
    predictions = dict(zero=np.zeros_like(t), mean=np.broadcast_to(mu,t.shape),
                       constant=k*g+w*z,
                       inverse=(model['k23']+model['b']*(23/n-1))*g+model['w']*z,
                       epde=epde_prediction(columns(f,length),eq['Jphi']))
    if n == 40:
        predictions['scaled'] = (40/30)*predictions['mean']
    return t, predictions


def error_draws(t,predictions,w):
    return {name:w @ ((t-p)**2).mean((0,2)) for name,p in predictions.items()}


def stat(metric,values):
    lo,hi = np.quantile(values[1:],[.025,.975])
    return {metric:float(values[0]),metric+'_lo':lo,metric+'_hi':hi}


def score_rows(fold,recording,err):
    for name,val in err.items():
        rms = np.sqrt(val)
        yield dict(fold=fold,recording=recording,model=name,
                   **stat('rmse',rms),
                   **stat('gain_zero',100*(1-rms/np.sqrt(err['zero']))),
                   **stat('gain_mean',100*(1-rms/np.sqrt(err['mean']))),
                   **stat('gain_constant',100*(1-rms/np.sqrt(err['constant']))))


def freeze(fields, out):
    read_protocol()
    out.mkdir(exist_ok=True,parents=True)
    eqs = json.loads((V2/'equations.json').read_text())['folds']
    mats,means,recordings = {},{},{}
    for s in (1,2,3):
        for n in SIZES:
            with np.load(fields/f'S{s}_N{n}.npz',allow_pickle=False) as a:
                f = {k:a[k] for k in ('n_link','dn','ddn','jphi','r','signs','k2')}
            if not (np.isfinite(f['k2']) & (f['k2']<=.10)).all():
                raise ValueError('Uncertified input')
            recordings[s,n] = f
            w = weights(f['dn'].shape[1],64000+100*s+n)
            mats[s,n] = moments(f,n,L0,w)
            means[s,n] = data_views(f)[2].mean(axis=1)
    models = {}
    for fold,held in FOLDS.items():
        def split(table):
            return {k:v for k,v in table.items() if k[0]!=held}
        train = split(mats)
        models[fold] = train_fold(train,split(means),held,recordings[min(train)]['r'])
    rows = []
    for fold,held in FOLDS.items():
        model = models[fold]
        errors = []
        for n in SIZES:
            t,pred = forecasts(recordings[held,n],n,L0,model,eqs[fold])
            err = error_draws(t,pred,weights(t.shape[1],64000+100*held+n))
            rows.extend(score_rows(fold,f'S{held}_N{n}',err))
            errors.append(err)
        pooled = {name:np.mean([e[name] for e in errors],axis=0) for name in errors[0]}
        model['rmse_limit'] = float(np.sqrt(pooled['inverse'][0]))
        rows.extend(score_rows(fold,'16-30',pooled))
    table = pd.DataFrame(rows)
    ref = pd.read_csv(V2/'scores.csv')
    for row in table[table.model=='epde'].itertuples():
        size = row.recording.split('_N')[-1]
        baseline = ref[(ref.N==size)&(ref.fold==row.fold)&(ref.flux=='Jphi')]
        if abs(baseline.rmse_epde.item()-row.rmse)>1e-8:
            raise ValueError('v2 EPDE prediction mismatch')
    save(table,out/'held.csv')
    dump(out/'frozen.json',dict(protocol_sha256=PIN,folds=models))
    dump(out/'pooled.json',all_series(mats,models))
    return models
