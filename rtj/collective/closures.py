"""Fixed-target EPDE fronts, training-only stage CV and frozen series tests."""
from __future__ import annotations

import hashlib
from itertools import combinations_with_replacement
import json

from .stage1 import save
import numpy as np
import pandas as pd
from .flux_epde import search
from .stage2_v2 import PIN, check_protocol, gate

FOLDS = {'A':3, 'B':2, 'C':1}
TARGETS = ('Phi','Jphi')
SEEDS = (42,43,44)
FACTORS = ('n','n_other','dn','dn_other','ddn','ddn_other','R','wall')
POWERS = (-1,-1,-2,-2,-3,-3,1,0)  # robots counted as dimensionless
PRODUCTS = [p for p in combinations_with_replacement(range(8),2) if p != (7,7)]
NAMES = list(FACTORS)+[FACTORS[i]+'*'+FACTORS[j] for i,j in PRODUCTS]
EXP = list(POWERS)+[POWERS[i]+POWERS[j] for i,j in PRODUCTS]


def unit(i):
    return 's^-1' if not EXP[i] else f'cm^{ -EXP[i] } s^-1'


def design(f):
    """Time, sign and R are retained until aggregation. Use the same tracked links."""
    n, g, h = f['n_link'], f['dn'], f['ddn']
    r = np.broadcast_to(f['r'], n.shape)
    features = [n,n[::-1],g,g[::-1],h,h[::-1],r,(17.565-r < .25*4.87).astype(float)]
    y = [f['phi'], f['jphi']*f['signs'][:,None,None]]
    cols = features+[features[i]*features[j] for i,j in PRODUCTS]+[n/r-g,-g]+y
    # Last four columns: area-diffusion, line-diffusion, Phi, signed Jphi.
    z = np.stack(cols, axis=-1).transpose(1,0,2,3).reshape(n.shape[1],-1,len(cols))
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite model input')
    return z


def gram(z):
    x = z.reshape(-1, z.shape[-1])
    return x.T @ x / len(x)


def subset(g, cols):
    idx = np.array(cols)
    return g[...,idx[:,None],idx]


def fit(g):
    """Solve scaled normal equations on a fixed support, unscale to physical units."""
    scale = np.sqrt(np.diagonal(g[...,:-1,:-1],axis1=-2,axis2=-1))
    b = g[...,:-1,-1]/scale
    a = g[...,:-1,:-1]/(scale[...,None,:]*scale[..., :,None])
    return np.linalg.solve(a,b[...,None])[...,0]/scale


def mse(g, beta):
    return g[..., -1,-1] - 2*(g[...,:-1,-1]*beta).sum(-1) + np.einsum(
        '...i,...ij,...j->...', beta,g[...,:-1,:-1],beta)


def select(training, fronts):
    """Compare only fixed supports from the training archives, one deleted stage per fold."""
    pool = {}
    for seed, front in fronts.items():
        for support in front:
            pool.setdefault(tuple(support), []).append(seed)
    candidates = []
    for support in sorted(pool):
        sub = subset(training, [*support,43])
        beta = fit((sub.sum(axis=0)-sub)/(len(sub)-1))
        cv = float(np.sqrt(np.maximum(mse(sub, beta), 0).mean()))
        beta = fit(sub.mean(axis=0))
        loss = float(np.maximum(mse(sub,beta),0).mean())
        candidates.append(dict(indices=list(support),terms=[NAMES[i] for i in support],
                               seeds=sorted(pool[support]),cv_rmse=cv,
                               train_mse=loss,coefficients=beta.tolist()))
    limit = 1.01 * min(x['cv_rmse'] for x in candidates)
    best = min((x for x in candidates if x['cv_rmse'] <= limit),
               key=lambda x:(len(x['indices']),x['cv_rmse'],x['indices']))
    return dict(best), dict(fronts={str(s):[x for x in candidates if s in x['seeds']]
                                   for s in fronts},cv_limit=limit)


def weights(t, rng):
    starts = rng.integers(t, size=(1000, (t+24)//25))
    points = (starts[:,:,None] + np.arange(25)).reshape(1000,-1)[:,:t] % t
    w = np.zeros((1000,t))
    np.add.at(w, (np.arange(1000)[:,None],points), 1./t)
    return w


def diffusion(g, k):
    return np.maximum(g[..., k,45]/g[..., k,k], 0.)


def discover(train, designs, held):
    """No held-out design or score is passed to the optimizer or resampled refits."""
    if len(train) != 30 or any(k[0]==held for k in train):
        raise ValueError('Bad train split')
    stage_grams = np.stack([gram(designs[k]) for k in train])
    eq, archive = {}, {}
    for j,key in enumerate(TARGETS):
        gs = subset(stage_grams, [*range(43),45+j])
        fronts = {seed:search(gs,seed) for seed in SEEDS}
        eq[key], archive[key] = select(gs,fronts)
        eq[key]['units'] = [unit(i) for i in eq[key]['indices']]
    # Restrict the bootstrap to the selected columns, the two baselines and targets.
    cols = sorted(set(eq['Phi']['indices'] + eq['Jphi']['indices'])) + [43,44,45,46]
    accum = np.zeros((1000,len(cols),len(cols)))
    rng = np.random.default_rng(27000+held)
    for k in train:
        z = designs[k][:,:,cols]
        link = z.transpose(0,2,1) @ z / z.shape[1]
        accum += (weights(len(z),rng) @ link.reshape(len(z),-1)).reshape(accum.shape)/len(train)
    for j,key in enumerate(TARGETS):
        idx = [cols.index(i) for i in eq[key]['indices']+[45+j]]
        sample = fit(subset(accum,idx))
        eq[key]['lo'],eq[key]['hi'] = np.quantile(sample,[.025,.975],axis=0).tolist()
    for j,key in enumerate(('D_area','D_line')):
        eq[key] = float(diffusion(stage_grams.mean(axis=0),43+j))
        samples = np.maximum(0., accum[:,cols.index(43+j),-2]/accum[:,cols.index(43+j),cols.index(43+j)])
        eq[key+'_ci'] = np.quantile(samples,[.025,.975]).tolist()
    eq['train_records'] = [f'S{s}_N{n}' for s,n in train]
    eq['held_series'] = held
    return eq, archive


def errors(z, eq):
    """Link-level squared error, averaged over signs and radius within each time."""
    target = z[:,:,-2:]
    pred = np.stack([z[:,:,eq[key]['indices']] @ np.array(eq[key]['coefficients'])
                     for key in TARGETS],axis=-1)
    baselines = [np.stack((eq[key]*z[:,:,43+j],np.zeros_like(z[:,:,0])),axis=-1)
                 for j,key in enumerate(('D_area','D_line'))]
    err = np.stack([((v-target)**2).mean(axis=1) for v in [pred]+baselines],axis=-1)
    return np.concatenate([err,err.mean(axis=1,keepdims=True)],axis=1)


def scores(fold, held, designs, eq):
    rng = np.random.default_rng(37000+held)
    data = {}
    for n in range(16,31):
        err = errors(designs[held,n],eq)
        draws = (weights(len(err),rng) @ err.reshape(len(err),-1)).reshape(1000,3,3)
        data[str(n)] = np.concatenate((err.mean(0,keepdims=True),draws))
    for start in (16,20):
        data[f'{start}-30'] = np.mean([data[str(n)] for n in range(start,31)],axis=0)
    for n,stage in data.items():
        for j,key in enumerate((*TARGETS,'joint')):
            x,a,b = np.sqrt(stage[:,j,:]).T
            gain = 100*(1-x/a)
            row = dict(fold=fold,held_series=held,N=n,flux=key,
                       rmse_epde=x[0],rmse_area=a[0],rmse_line=b[0],gain_pct=gain[0],
                       gain_line_pct=100*(1-x[0]/b[0]))
            for name, draws in [('epde',x),('area',a),('line',b),('gain',gain)]:
                row[name+'_lo'],row[name+'_hi'] = np.quantile(draws[1:],[.025,.975])
            yield row


def stability(equations, key):
    rows = [equations[f][key] for f in FOLDS]
    same = all(r['indices']==rows[0]['indices'] for r in rows)
    repeated = all(len(r['seeds'])>=2 for r in rows)
    overlap = bool(np.all(np.max([r['lo'] for r in rows],axis=0)
                          <= np.min([r['hi'] for r in rows],axis=0))) if same else None
    return dict(same_support=same,common_intervals=overlap,two_seeds_per_fold=repeated,
                passes=bool(same and overlap and repeated))


def run(out):
    check_protocol()
    if not gate(pd.read_csv(out/'continuity.csv')):
        raise RuntimeError('K2 failed')
    manifest = pd.read_csv(out/'fields_manifest.csv')
    designs = {}
    for s in (1,2,3):
        for n in range(16,31):
            file = out/'fields'/f'S{s}_N{n}.npz'
            sha = manifest.loc[(manifest.series==s)&(manifest.N==n),'sha256'].item()
            if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
                raise ValueError(f'Field checksum mismatch in {file}')
            with np.load(file, allow_pickle=False) as f:
                if not (np.isfinite(f['k2']) & (f['k2']<=.10)).all():
                    raise RuntimeError('K2 failed in fields')
                designs[s,n] = design(f)
    eqs, archives = {}, {}
    # Freeze all equations before scoring any held-out series.
    for fold,held in FOLDS.items():
        train = sorted(k for k in designs if k[0]!=held)
        print(f'EPDE {fold}: holding out S{held}', flush=True)
        eqs[fold], archives[fold] = discover(train,{k:designs[k] for k in train},held)
    common = dict(protocol_sha256=PIN,external_evaluated=False,
                  targets=['Phi','sign*Jphi'],features=NAMES)
    def write(name,obj):
        (out/name).write_text(json.dumps({**common,**obj},indent=2,allow_nan=False)+'\n')
    write('candidates.json',dict(folds=archives))
    write('equations.json',dict(folds=eqs,D_units='cm^2 s^-1',
                                K4={key:stability(eqs,key) for key in TARGETS}))
    df = pd.DataFrame([q for fold,held in FOLDS.items()
                       for q in scores(fold,held,designs,eqs[fold])])
    save(df, out/'scores.csv')
    print(df[(df.N=='16-30') & (df.flux=='joint')].to_string(index=False),flush=True)
