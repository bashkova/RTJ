"""Standardise point visits to the real contact mix, resampling whole recordings."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .points import SEED, MATCH

M = 10000
NAMES=['res_radial','ctrl','raw','ctrl_raw']


def summarize(a,scope,raw_rows,raw_events):
    # Both sides of a physical encounter share an ID and receive one total vote.
    ep=a.groupby(['series','n','encounter_id'])[NAMES].mean().reset_index()
    strata=sorted(a.series.unique())
    rng=np.random.default_rng(SEED)
    values=ep[NAMES].mean().to_numpy()
    r,c,raw,cr=values
    acc=np.zeros((M,5))
    for s in strata:
        q=ep.loc[ep.series==s]
        sums=q.groupby('n')[NAMES].sum().reindex([2,3,4,5],fill_value=0)
        sums['weight']=q.groupby('n').size().reindex([2,3,4,5],fill_value=0)
        weights=rng.multinomial(4,[.25]*4,M)
        acc+=weights @ sums.to_numpy()
    estimable=acc[:,4]>0
    draws=acc[estimable,:4]/acc[estimable,4,None]
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    upper=np.quantile(draws[:,1],.95)
    neg_upper=np.quantile(-draws[:,1],.95)
    contrast=np.quantile(draws[:,1]-.25*draws[:,0],.95)
    return dict(scope=scope,rows=len(a),observed_rows=raw_rows,events=len(ep),
                observed_events=raw_events,stages=ep.groupby(['series','n']).ngroups,
                draws=len(draws),real=r,real_lo=lo[0],real_hi=hi[0],
                control=c,control_lo=lo[1],control_hi=hi[1],
                upper95=upper,limit=.25*r,below_quarter=bool(r>0 and upper<.25*r),
                joint_upper95=contrast,joint_below=bool(r>0 and contrast<0),
                both_signs_below=bool(r>0 and max(upper,neg_upper)<.25*r),
                raw_real=raw,raw_control=cr,raw_control_lo=lo[3],raw_control_hi=hi[3])


def run(out):
    real=pd.read_csv(out/'actual.csv')
    ctrl=pd.read_csv(out/'controls.csv')
    results=[]; missing=[]
    for test,pool in ctrl.groupby('test',sort=False):
        keys=MATCH+(['approach'] if test=='by_approach' else [])
        pairs=real.merge(pool[keys+['ctrl','ctrl_raw']],on=keys,how='left',validate='many_to_one')
        missed=pairs[pairs.ctrl.isna()]
        if len(missed):
            missing.append(missed.groupby(keys).size().rename('rows').reset_index().assign(test=test))
        for sample in ['all','direct']:
            g=pairs if sample=='all' else pairs[pairs.direct==1]
            for chi in (1,-1):
                group=g[g.chi==chi]
                scopes={'pooled':group}
                for s in (1,2,3):
                    scopes[f'S{s}']=group[group.series==s]
                    scopes[f'omit{s}']=group[group.series!=s]
                for scope,b in scopes.items():
                    a=b.dropna(subset=['ctrl'])
                    if len(a):
                        result=summarize(a,scope,len(b),b.encounter_id.nunique())
                        results.append(dict(test=test,sample=sample,chi=chi,**result))
    d=pd.DataFrame(results)
    d.to_csv(out/'comparison.csv',index=False,float_format='%.10g')
    if missing:
        pd.concat(missing).to_csv(out/'unmatched.csv',index=False)
    print(d[(d.scope=='pooled')|((d.test=='base')&d.scope.str.startswith('S'))][
        ['test','scope','sample','chi','stages','events','rows','real','control','upper95','limit','below_quarter','joint_upper95','raw_real','raw_control']].round(3).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
