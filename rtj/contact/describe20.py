"""Paired, descriptive holdouts PWM 20 only. No selection or PWM 10 target I/O."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from rtj.io import swarm
from rtj.collective.agent_data import Stage
from .calibrate import ARCHIVES, COUNT, DOC, SPLITS, SPEC, motion, rollout, save
from .check_axes import verified_axes
from .external_metrics import METRICS,measure_external
from .fit_pwm10 import group
from .steps import _sampling


def dense(f,axes):
    meta=swarm.swarm_meta(f)
    if meta['pwm']!=20:
        raise ValueError('Descriptive run only processes PWM 20')
    tag=meta['tag']
    p,a,ids,L,start=group(f)
    x=p[start:]*[1.,axes[tag]['y_sign']]
    a=a[start:]*axes[tag]['theta_sign']
    valid,links,spin,_=_sampling(x,a,5,meta['arena_cm']/2-2.)
    return Stage(meta['arena_cm']-36,len(ids),tag,ids,L,x[::5],valid,spin,links,a[::5])


def paired(st,split,selected,pool):
    rows=[]
    for k in range(COUNT):
        seed=[SPEC['seed'],SPLITS[split],st.series,st.n,k]
        par,phi,noise,_=motion.draw(pool,st,seed,SPEC['noise'])
        for name,value in {'M0':0.,**selected}.items():
            if name=='M0' or value:
                r=rollout(st.pos[0],st.spin,st.radius,par,phi,noise,name,value)
                values={**measure_external(st,r.pos),**r.summary()}
                if name=='M0':
                    base=values
            else:
                values=base
            rows.append(dict(label=st.label,n=st.n,split=split,k=k,model=name,param=value,**values))
    return rows


def run(folder,out):
    axes=verified_axes(DOC/'axes/pairs.csv')
    sel=json.loads((DOC/'tables/training_selection.json').read_text())
    profiles=json.loads((folder/'profiles.json').read_text())
    out.mkdir(exist_ok=True,parents=True)
    data=motion.load_growth(ARCHIVES,max_n=30)
    for f in sorted(swarm.swarm_files()):
        if swarm.swarm_meta(f)['pwm']==20:
            st=dense(f,axes)
            data[st.series,st.n]=st
    obs=[]
    results=[]
    for (s,n),st in data.items():
        if n<16:
            continue
        obs.append(dict(label=st.label,n=n,**measure_external(st,st.pos)))
        for split,h in SPLITS.items():
            if h!=s and n<40:
                continue
            print(st.label,split,flush=True)
            file=out/f'{st.label}_{split}.csv.gz'
            z=pd.DataFrame(paired(st,split,sel[split],motion.prepare_pool(profiles[split])))
            save(z,file)
            results.append(z)
    save(pd.DataFrame(obs),out/'observed20.csv')
    df=pd.concat(results,ignore_index=True)
    save(df,out/'realizations20.csv.gz')
    rows=[]
    for key,g in df.groupby(['label','split','model']):
        observed=next(o for o in obs if o['label']==key[0])
        for target in METRICS:
            y=observed[target]
            x=g[target].dropna()
            lo,med,hi=(np.quantile(x,[.05,.5,.95]) if len(x) else (np.nan,)*3)
            rows.append(dict(label=key[0],split=key[1],model=key[2],target=target,
                             observed=y,finite=len(x),lo=lo,median=med,hi=hi,
                             covered=(lo<=y<=hi if len(x)>=25 and np.isfinite(y) else None)))
    save(pd.DataFrame(rows),out/'bands20.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.folder,a.out)
