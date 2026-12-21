"""Re-estimate own motion and form pair rows with a disjoint 10-frame target."""
from pathlib import Path
import numpy as np
import pandas as pd
from rtj.rule import config as cfg, own, encounters, search

ROOT = Path('discovery')
OUT = Path('cutoff/out')
L = cfg.LAG
GAP = 1

def free(track, gap=GAP):
    """Eligible free samples. Only translational channels 3:5 change with gap.
    The spin fit is retained for compatibility, never used in the response."""
    assert gap in (0,1)
    p=track['positions']
    for i,(rid,sign,obs) in enumerate(own._free_samples(track)):
        k=obs[:,0].astype(int)
        ok=k+L+gap<len(p)
        ok[ok]=track['valid'][k[ok]+L+gap,i]
        z=obs[ok].copy()
        t=k[ok]+gap
        z[:,3:5]=(p[t+L,i]-p[t,i])/cfg.H
        yield rid,sign,z

def calibrate(gap=GAP):
    rows=[]
    for s in (1,2,3):
        last={}
        for n in (1,*cfg.TRAIN):
            tr=cfg.load_track(ROOT,s,n)
            for i,(rid,sgn,z) in enumerate(free(tr,gap)):
                if n>1:
                    src,obs=last.get(rid,(n,z))
                    fit=own._calibrate(obs)
                    valid=tr['valid'][:,i]
                    fit['omega_fit']=sgn*fit['omega']
                    fit['omega']=cfg.FPS*np.diff(tr['angles'][:,i])[valid[1:] & valid[:-1]].mean()
                    source='individual' if len(z)>=cfg.OWN_MIN else ('previous_individual' if src<n else 'short_individual')
                    rows.append(dict(series=s,n=n,robot=rid,sign=sgn,source=source,source_n=src,
                                     n_free=len(z),n_used=len(obs),**fit,calibration='previous' if src<n else 'current'))
                if len(z)>=cfg.OWN_MIN:
                    last[rid]=(n,z)
    return pd.DataFrame(rows)

def own_array(table,ids):
    z=table.set_index('robot').loc[ids]
    return {k:z[k].to_numpy(float) for k in own.PARAMETERS}

def pairs(tr,params,gap=GAP):
    """Use the unfiltered visit labels, original 1.50D geometry, and validity flags.
    Recompute measured residuals directly. Discard entire focal origins with a
    compromised neighbour so that partial sums cannot enter multi-neighbour tests."""
    assert gap in (0,1)
    df=encounters.table(tr,params)
    df=df.loc[(df.at_wall==0)&(df.r<cfg.CUTOFF)].copy()
    ids=pd.Index(tr['robot_ids'])
    p=tr['positions']
    k=df.frame.to_numpy(int)
    i,j=ids.get_indexer(df.robot),ids.get_indexer(df.neighbour)
    assert (i>=0).all() and (j>=0).all()
    target=k+L+gap
    ok=target<len(p)
    ok[ok]=tr['valid'][target[ok],i[ok]] & tr['valid'][target[ok],j[ok]]
    bad=np.zeros(tr['valid'].shape,dtype=bool)
    bad[k[~ok],i[~ok]]=True
    ok=~bad[k,i]
    df=df[ok].copy()
    k,i=k[ok],i[ok]
    past=(p[k,i]-p[k-L,i])/cfg.H
    fut=(p[k+gap+L,i]-p[k+gap,i])/cfg.H
    theta=tr['angles'][k,i]
    h=np.column_stack([np.cos(theta),np.sin(theta)])
    side=tr['sign'][i,None]*h[:,::-1]*[-1.,1.]
    pred=params['rho'][i,None]*past+params['heading'][i,None]*h+params['lateral'][i,None]*side
    dx=fut-pred
    ux=df[['ux','uy']].to_numpy()
    radial=(dx*ux).sum(axis=1)
    if not gap:
        assert np.allclose(radial,df.res_radial,equal_nan=True)
    df['dx'],df['dy']=dx.T
    df['res_radial']=radial
    df['raw']=((fut-past)*ux).sum(axis=1)
    df['cluster']=search.clusters(df)
    return df[['series','n','robot','neighbour','frame','encounter_id','visit','cluster','chi','r','closing','res_radial',
               'raw','isolated','ux','uy','dx','dy']].reset_index(drop=True)

def small(gap=GAP):
    cal=calibrate(gap)
    records=[]
    for n in cfg.TRAIN:
        for s in (1,2,3):
            tr=cfg.load_track(ROOT,s,n)
            sub=cal.loc[(cal.series==s)&(cal.n==n)]
            df=pairs(tr,own_array(sub,tr['robot_ids']),gap)
            df=df.loc[df.isolated==1].copy()
            df['direct']=df.robot.isin(sub.loc[sub.source=='individual','robot'])
            records.append(df)
    frame=pd.concat(records,ignore_index=True)
    dest=OUT if gap else OUT/'original'
    dest.mkdir(exist_ok=True,parents=True)
    cal.to_csv(dest/'own_params.csv',index=False)
    frame.to_csv(dest/'small.csv',index=False)
    print(gap,len(frame),frame.cluster.nunique(),cal.source.value_counts().to_dict(),cal.calibration.value_counts().to_dict())

if __name__=='__main__':
    small()
    small(0)
