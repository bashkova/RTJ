"""Static-placebo diagnostic. Run after phantom.calibration. No fitting here."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter1d
from scipy.spatial.distance import cdist
from rtj.rule import config as cfg, encounters
from . import calibration

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text(encoding='utf-8'))
SEED = PROTOCOL['seed']
K = 4096
LOW, SPLIT, HIGH = PROTOCOL['bounds_D']
L, D = cfg.LAG, cfg.D
assert HIGH == cfg.CONTACT and L == 10 and cfg.CUTOFF == PROTOCOL['clearance_D']
MATCH = ['series','n','robot','band']


def bank(tracks,s,n):
    pts=[]
    for q,tr in tracks.items():
        if q==s:
            continue
        p=tr['positions'][tr['valid']]
        pts.append(p[np.linalg.norm(p,axis=1)<=cfg.RADIUS-D/2])
    pool=np.unique(np.vstack(pts),axis=0)
    rng=np.random.default_rng([SEED,s,n])
    return pool[rng.choice(len(pool),size=K,replace=False)]


def rolling_min(x):
    return minimum_filter1d(x,2*L+1,axis=0,mode='nearest')


def observed(tr,estimate,eligible):
    df=encounters.table(tr,estimate)
    df=df.loc[(df.isolated==1)&(df.at_wall==0)&(df.r<HIGH)&(df.r>=LOW)].copy()
    i=pd.Index(tr['robot_ids']).get_indexer(df.robot)
    k=df.frame.to_numpy(int)
    p=tr['positions']
    prev=(p[k,i]-p[k-L,i])/cfg.H
    future=(p[k+L,i]-p[k,i])/cfg.H
    u=df[['ux','uy']].to_numpy()
    df['approach']=((prev*u).sum(1)<0).astype(int)
    df['direct']=df.robot.isin(eligible).astype(int)
    df['band']=(df.r>=SPLIT).astype(int)
    df['raw']=((future-prev)*u).sum(1)
    return df[MATCH+['neighbour','frame','encounter_id','chi','direct','approach','r','res_radial','raw']]


def focal(tr,est,i):
    p=tr['positions']; n=p.shape[1]; j=np.arange(n)!=i
    others=p[:,j,:]
    focal=p[:,i,:]
    nearest=np.min(np.linalg.norm(others-focal[:,None,:],axis=2),axis=1)
    use=rolling_min(tr['valid'].all(1).astype('int8')).astype(bool)
    use &= (rolling_min(nearest)>=cfg.CUTOFF*D)
    use &= (np.linalg.norm(focal,axis=1)<=cfg.RADIUS-D*(.5+cfg.WALL))
    use[:cfg.WARMUP+L]=False
    use[-L:]=False
    ts=np.flatnonzero(use)
    assert len(ts)>0
    prev=(focal[ts]-focal[ts-L])/cfg.H
    following=(focal[ts+L]-focal[ts])/cfg.H
    ang=tr['angles'][ts,i]
    h=np.column_stack([np.cos(ang),np.sin(ang)])
    side=tr['sign'][i]*h[:,::-1]*[-1.,1.]
    pred=est['rho'][i]*prev + est['heading'][i]*h + est['lateral'][i]*side
    return ts,prev,following-prev,following-pred


def place(tr,est,points):
    """Geometry of each point is constant over the entire recording."""
    p=tr['positions']; ids=tr['robot_ids']
    n=len(ids); s=int(tr['series'])
    windows=[focal(tr,est,i) for i in range(n)]
    outputs=[]
    for a in range(0,len(points),256):
        block=points[a:a+256]
        dist=[cdist(p[:,i],block) for i in range(n)]
        for i,(ts,prev,dv,err) in enumerate(windows):
            d=dist[i]
            q=d[ts]
            b,m=np.nonzero((q>=LOW*D)&(q<HIGH*D))
            if not len(b):
                continue
            t=ts[b]
            # Test all 21 times; exemptions apply only to the focal robot.
            ok=np.ones(len(b),dtype=bool)
            for k in range(n):
                if k!=i:
                    z=dist[k]
                    for lag in range(-L,L+1):
                        ok &= z[t+lag,m] >= cfg.CUTOFF*D
            if not ok.any():
                continue
            b,t,m=b[ok],t[ok],m[ok]
            r=d[t,m]
            u=(p[t,i]-block[m])/r[:,None]
            within=d<HIGH*D
            starts=within.copy()
            starts[1:] &= ~within[:-1]
            episode=np.cumsum(starts,axis=0,dtype=np.int32)[t,m]
            idx=(a+m)*len(p)+episode
            past_clear=np.minimum.reduce([d[t+lag,m] for lag in range(-L,1)]) >= LOW*D
            future_clear=np.minimum.reduce([d[t+lag,m] for lag in range(0,L+1)]) >= LOW*D
            local=(d[t-L,m]>=r)&(d[t+L,m]>=r)
            outputs.append(pd.DataFrame(dict(series=s,n=n,robot=int(ids[i]),
                 point=a+m,episode=idx,frame=t,r=r/D,band=(r>=SPLIT*D).astype(int),
                 approach=((prev[b]*u).sum(1)<0).astype(int),no_overlap=past_clear&future_clear,prior_clear=past_clear,later_clear=future_clear,
                 minimum=local,res_radial=(err[b]*u).sum(1),raw=(dv[b]*u).sum(1))))
    return pd.concat(outputs,ignore_index=True)


def reduce_points(z):
    """One vote per visit in each matching cell, regardless of duration."""
    agg=[]
    for name,q in [('base',z),('k1024',z[z.point<1024]),('no_overlap',z[z.no_overlap]),
                   ('past_only',z[z.prior_clear]),('future_only',z[z.later_clear]),
                   ('by_approach',z),('local_minimum',z[z.minimum])]:
        keys=MATCH+(['approach'] if name=='by_approach' else [])
        visit=q.groupby(keys+['episode'],sort=False)[['res_radial','raw']].mean()
        res=visit.groupby(level=keys).mean()
        res.columns=['ctrl','ctrl_raw']
        res['episodes']=visit.groupby(level=keys).size()
        res['points']=q.groupby(keys).point.nunique()
        res['origins']=q.groupby(keys).frame.nunique()
        res['rows']=q.groupby(keys).size()
        res['test']=name
        agg.append(res.reset_index())
    return pd.concat(agg,ignore_index=True)


def run(folder,out):
    stats=[]; actual=[]; banks=[]; counts=[]
    for n in cfg.TRAIN:
        tracks={s:cfg.load_track(folder,s,n) for s in (1,2,3)}
        for s,tr in tracks.items():
            pts=bank(tracks,s,n)
            banks.append(pd.DataFrame(dict(series=s,n=n,point=np.arange(len(pts)),x_cm=pts[:,0],y_cm=pts[:,1])))
            est=calibration.params(out,s,n,tr['robot_ids'])
            keep=calibration.eligible(out,s,n)
            actual.append(observed(tr,est,keep))
            z=place(tr,est,pts)
            stats.append(reduce_points(z))
            for rid,g in z.groupby('robot'):
                counts.append(dict(series=s,n=n,robot=rid,direct=int(rid in keep),rows=len(g),
                      points=g.point.nunique(),origins=g.frame.nunique(),episodes=g.episode.nunique()))
            print(f'S{s} N{n} - {len(z)} pseudo-rows',flush=True)
    for name,items in [('actual',actual),('controls',stats),('locations',banks)]:
        pd.concat(items,ignore_index=True).to_csv(out/f'{name}.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'counts.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.run,args.out)
