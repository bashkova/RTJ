"""Secondary checks: remove both calibration-fallback directions or match real clearance."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from rtj.rule import config
from .estimate import summarize, MATCH


def run(folder,out):
    x=pd.read_csv(out/'actual.csv')
    ctrl=pd.read_csv(out/'controls.csv')
    own=pd.read_csv(out/'own_params.csv')
    blocks=[]
    for (s,n),a in x.groupby(['series','n']):
        tr=config.load_track(folder,s,n)
        p=tr['positions']
        t=a.frame.to_numpy(int)[:,None]+np.arange(-10,11)
        ids=pd.Index(tr['robot_ids'])
        i=ids.get_indexer(a.robot); j=ids.get_indexer(a.neighbour)
        d=np.linalg.norm(p[t,i[:,None]]-p[t,j[:,None]],axis=-1)/config.D
        clear=np.ones(len(a),bool)
        for k in range(n):
            other=(i!=k)&(j!=k)
            for u in (i,j):
                dist=np.linalg.norm(p[t,u[:,None]]-p[t,k],axis=-1)
                clear &= ~other | (dist.min(axis=1)>=config.D*config.CUTOFF)
        clear &= tr['valid'][t].all(axis=(1,2))
        allowed=own[(own.series==s)&(own.n==n)&(own.source=='individual')].robot
        blocks.append(a.assign(keep_both=(a.direct==1)&a.neighbour.isin(allowed),
                               third_clear=clear,real_clear=d.min(axis=1)>=config.MATCH_MIN))
    observed=pd.concat(blocks)
    results=[]
    for test in ('base','no_overlap'):
        clean=ctrl[ctrl.test==test]
        b=observed.merge(clean[MATCH+['ctrl','ctrl_raw']],on=MATCH,how='left',validate='many_to_one')
        assert b.ctrl.notna().all()
        for name,part in [('all',b),('direct',b[b.direct==1]),('both_direct',b[b.keep_both]),
                          ('isolated_all',b[b.third_clear]),('isolated_direct',b[b.third_clear&(b.direct==1)])]:
            for chi in (1,-1):
                group=part[part.chi==chi]
                use=group[group.real_clear] if test=='no_overlap' else group
                stats=summarize(use,'pooled',len(group),group.encounter_id.nunique())
                results.append(dict(test=test,sample=name,chi=chi,**stats))
    pd.DataFrame(results).to_csv(out/'symmetric.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args()
    run(opt.run,opt.out)
