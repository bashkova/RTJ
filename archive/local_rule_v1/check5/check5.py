"""Diagnostic audit of RTJ rule check 5. All distances in robot diameters.

Run from the RTJ project root after stages 1–3, e.g.
    python check5.py --run runs/diagnostic --out check5
Uses only N=2..5 and the frozen own-motion estimates. Does not fit a law.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from rtj.rule import config, encounters, own

FIELDS = ['res_radial','res_tangential','res_spin']
LAGS = (0,10,15,20,25)


def get_rows(folder,s,n,lag):
    track = config.load_track(folder,s,n)
    ids = pd.Index(track['robot_ids'])
    est = own.params(folder,s,n,track['robot_ids'])
    df = encounters.table(track,est,int(lag*config.FPS))
    df = df.loc[(df.isolated==1)&(df.r<config.CONTACT)&(df.at_wall==0)].copy()
    if df.empty:
        return None
    t = df.frame.to_numpy(int)
    i,j = ids.get_indexer(df.robot),ids.get_indexer(df.neighbour)
    assert min(i.min(),j.min())>=0
    p = track['positions']
    edge = p[t,i]-p[t,j]
    u = df[['ux','uy']].to_numpy()
    df['true_j'] = np.linalg.norm(edge,axis=1)/config.D
    df['cos_angle'] = (edge*u).sum(1)/np.linalg.norm(edge,axis=1)
    # Minimum distance at t and over the two windows defining the response.
    tw = t[:,None]+np.arange(-config.LAG,config.LAG+1)
    coords = p[tw]
    d = np.linalg.norm(coords-p[tw,i[:,None]][:,:,None,:],axis=-1)/config.D
    d[np.arange(len(i)),:,i] = np.inf
    df['nearest_real'] = d[:,config.LAG,:].min(1)
    df['nearest_window'] = d.min((1,2))
    df['valid_window'] = track['valid'][tw].all((1,2))
    df['wrap'] = df.neighbour_frame < df.frame
    df['lag'] = lag
    df['case'] = np.select([df.true_j<config.CUTOFF, df.nearest_real<config.CUTOFF],
                           ['same_id','other_id'],default='none')
    return df


def slices(data,lag):
    if not lag:
        yield 'real',data
        return
    ok = data.r>=config.MATCH_MIN
    far = data.nearest_real>=config.CUTOFF
    yield 'shifted',data
    yield 'distance_only',data.loc[ok]
    yield 'far_only',data.loc[far]
    yield 'both',data.loc[far&ok]
    yield 'both_entire_window',data.loc[ok & data.valid_window & (data.nearest_window>=config.CUTOFF)]
    yield 'both_outside_own_fit',data.loc[ok&far&(data.nearest_real<config.FREE)]
    yield 'free_2D',data.loc[ok&(data.nearest_real>=config.FREE)]
    yield 'both_without_wrap',data.loc[far&ok&~data.wrap]
    yield 'shifted_without_wrap',data.loc[~data.wrap]


def summarize(data,lag,scope,name,chi,rng):
    events=data.groupby('encounter_id',sort=True)[FIELDS].mean().to_numpy()
    m=len(events)
    val=events.mean(0) if m else np.full(3,np.nan)
    lo,hi=np.full((2,3),np.nan)
    if m>=2:
        draws=rng.integers(0,m,size=(5000,m))
        boot=np.stack([events[:,k][draws].mean(1) for k in range(3)],axis=1)
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
    for k,key in enumerate(FIELDS):
        yield dict(series=scope,chi=chi,lag_s=lag,selection=name,component=key[4:],
                   events=m,rows=len(data),mean=val[k],lo=lo[k],hi=hi[k])


def decompose(data,scope,chi):
    # Within each original shifted encounter divide the weight equally among
    # its rows. These three contributions add to the original estimate.
    w=1/data.groupby('encounter_id').frame.transform('size')/data.encounter_id.nunique()
    total=(w*data.res_radial).sum()
    assert abs(total-data.groupby('encounter_id').res_radial.mean().mean()) < 1e-10
    for cat in ['same_id','other_id','none']:
        use=data.case==cat
        yield dict(series=scope,chi=chi,case=cat,total=total,rows=use.sum(),
                   weight=w[use].sum(),radial_contribution=(w[use]*data.res_radial[use]).sum(),
                   mean_cos_to_actual_j=np.average(data.cos_angle[use],weights=w[use]) if use.any() else np.nan)


def audit(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    stats=[]; fractions=[]
    rng=np.random.default_rng(20261216)
    for lag in LAGS:
        data=pd.concat([get_rows(folder,s,n,lag) for n in config.TRAIN for s in (1,2,3)],ignore_index=True)
        if lag==10:
            data.to_csv(out/'shift10.csv.gz',index=False,float_format='%.12g')
            assert len(data)==10632 and (data.nearest_real<1.5).sum()==7504
        for scope in (1,2,3,'all'):
            block=data if scope=='all' else data[data.series==scope]
            for chi in (1,-1):
                group=block[block.chi==chi]
                if lag==10:
                    fractions.extend(decompose(group,scope,chi))
                for name,part in slices(group,lag):
                    stats.extend(summarize(part,lag,scope,name,chi,rng))
    pd.DataFrame(stats).to_csv(out/'estimates.csv',index=False,float_format='%.10g')
    pd.DataFrame(fractions).to_csv(out/'contributions.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opts=p.parse_args()
    audit(opts.run,opts.out)
