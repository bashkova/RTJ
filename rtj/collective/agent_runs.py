"""Generate paired parameter draws and trajectories using the frozen model."""
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.io.sweeps import ARCHIVES, download
from .agent_data import load_stages, observations, tracking_summary
from .agent_freeze import REGISTERED, PROTOCOL, REPS, FOLDS, seed, digest, describe
from .agent_mask import stress
from .agent_metrics import score
from .agent_motion import draw, prepare_pool, fit_pool
from .agent_physics import rollout, load_library


def locked_model():
    path = REGISTERED/'model.json'
    if (digest(path) != (REGISTERED/'model.sha256.txt').read_text().split()[0]
            or digest(REGISTERED/'protocol.json') != PROTOCOL):
        raise ValueError('Frozen files changed')
    model = json.loads(path.read_text())
    if model['protocol_sha256'] != PROTOCOL or model['replicates'] != REPS:
        raise ValueError('Wrong registered model')
    return model


def coefficients(model, fold):
    fit = model['folds'][fold]['law']
    arms = {'M0': (0.,0.,0.), 'M1': (fit['a'],0.,0.)}
    if model['M2']:
        arms['M2'] = fit['a'],fit['same']['b'],fit['diff']['b']
    return arms


def frozen_pool(model, fold, stages):
    frozen = model['folds'][fold]
    held = frozen['held']
    if held != FOLDS[fold]:
        raise ValueError('Wrong split')
    fresh = fit_pool({k:v for k,v in stages.items() if k[0] in {1,2,3}-{held} and k[1]<=5}, held)
    for check, old, src in zip(describe(fresh), frozen['profiles'], fresh, strict=True):
        for key in old:
            if key in ('params','sdw','sigma'):
                np.testing.assert_allclose(check[key],old[key],atol=1e-10,rtol=0)
            elif check[key] != old[key] and not (
                    key == 'innovation_sha256_1e8' and model['noise']=='gaussian'):
                raise ValueError(f'Profile mismatch {fold} {key}')
        src.update(old)
    return prepare_pool(fresh)


def _init(model, stages, pools):
    global _MODEL, _STAGES, _POOLS
    _MODEL, _STAGES, _POOLS = model, stages, pools


def _batch(job):
    fold, mode, key, start, stop = job
    st, pool = _STAGES[key], _POOLS[fold]
    diag = mode=='diagnostic'
    offset = _MODEL['seed_offsets']['diagnostic' if diag else 'main']
    arms = ({f'a{i}':(float(i),0.,0.) for i in range(5)} if diag else coefficients(_MODEL,fold))
    rows = []
    for j in range(start,stop):
        rnd = seed(offset,FOLDS[fold],st.series,st.n,j)
        params, phase, eps, sources = draw(pool,st,rnd,_MODEL['noise'],mode=='personal')
        matched = sum(pool[i]['id']==rid and pool[i]['n']<st.n for i,rid in zip(sources,st.ids))
        for arm, abc in arms.items():
            pos, iters = rollout(st.pos[0],st.spin,st.radius,params,phase,eps,*abc)
            values = {'observed': score(st,pos)}
            if st.n==40:
                values['complete'] = score(st,pos,'complete')
                values.update(stress(st,pos,rnd))
            for mask,metrics in values.items():
                rows.append(dict(fold=fold,calibration=mode,arm=arm,series=st.series,
                                 n=st.n,label=st.label,j=j,seed=rnd,mask=mask,
                                 max_iters=iters,id_matches=matched,**metrics))
    return rows


def jobs(stages,external):
    block = 5 if external else REPS
    for series,n in sorted(stages,key=lambda k:-k[1]):
        if (n==40) != external:
            continue
        for fold,held in FOLDS.items():
            modes = ['population','personal']
            if 3<=n<=10 and series!=held:
                modes.append('diagnostic')
            for mode in modes:
                for start in range(0,REPS,block):
                    yield fold,mode,(series,n),start,min(REPS,start+block)


def run(out, work, workers=6, external=False, data=ARCHIVES):
    model = locked_model()
    if external and not (out/'k6.csv').exists():
        raise ValueError('Run internal evaluation before the external check')
    download(data)
    stages = load_stages(data, external=external)
    pools = {fold:frozen_pool(model,fold,stages) for fold in FOLDS}
    obs = observations(stages,out)
    if external:
        tracking_summary(stages,out)
    for lib in ('agent_physics','agent_metrics'):
        load_library(lib)
    tasks = list(jobs(stages,external))
    rows = []
    print('Running',len(tasks),'paired batches',flush=True)
    with get_context('fork').Pool(workers,_init,(model,stages,pools)) as p:
        for i,batch in enumerate(p.imap_unordered(_batch,tasks),1):
            rows.extend(batch)
            if i%50==0 or i==len(tasks):
                print(i,'/',len(tasks),flush=True)
    keys = ['fold','calibration','series','n','arm','mask','j']
    table = pd.DataFrame(rows).sort_values(keys,ignore_index=True)
    if table.duplicated(keys).any() or not (table.groupby(keys[:-1]).size()==REPS).all():
        raise ValueError('Lost or duplicated realizations')
    name = 'external' if external else 'internal'
    work = Path(work)
    work.mkdir(parents=True,exist_ok=True)
    table.to_csv(work/(name+'.csv.gz'),index=False,
                 compression=dict(method='gzip',compresslevel=5,mtime=0))
    print(name,len(table),'rows, peak sweeps',table.max_iters.max(),flush=True)
    return table,obs
