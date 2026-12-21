"""One-at-a-time sensitivity to the calibration fallback, no fitting on encounters."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from rtj.rule import config, own, encounters
if __package__:
    from .check5 import get_rows, slices, FIELDS
else:
    from check5 import get_rows, slices, FIELDS


def sensitivity(folder,out):
    base=pd.read_csv(folder/'own_params.csv')
    small=base[base.n.isin(config.TRAIN)]
    recipes=np.random.default_rng(42)
    records=[]; pairs=[]; altfits=[]
    for s in (1,2,3):
        for n in config.TRAIN:
            track=config.load_track(folder,s,n)
            alt=own.params(folder,s,n,track['robot_ids'])
            for k,rid in enumerate(track['robot_ids']):
                sub=small[(small.series==s)&(small.robot==rid)]
                row=sub[sub.n==n].iloc[0]
                if row.source!='stage_pool':
                    continue
                prev=sub[(sub.n<n)&(sub.source=='individual')].sort_values('n')
                altfits.append(dict(series=s,n=n,robot=rid,previous_n=prev.iloc[-1].n if len(prev) else None,
                                    original_omega=row.omega,prior_omega=prev.iloc[-1].omega if len(prev) else None))
                if prev.empty:
                    continue
                last=prev.iloc[-1]
                for key in alt:
                    alt[key][k]=last[key]
            for lag in (0,10):
                src=get_rows(folder,s,n,lag)
                if src is None:
                    continue
                alt_df=encounters.table(track,alt,int(lag*config.FPS))
                assert np.allclose(src.frame,alt_df.loc[src.index,'frame'])
                for field in FIELDS:
                    src['alt_'+field]=alt_df.loc[src.index,field]
                pairs.append(src)
    z=pd.concat(pairs,ignore_index=True)
    for lag in (0,10):
        for scope in (1,2,3,'all'):
            base=z[z.lag==lag]
            if scope!='all':
                base=base[base.series==scope]
            for chi in (1,-1):
                for name,part in slices(base[base.chi==chi],lag):
                    for key in FIELDS:
                        event=part.groupby('encounter_id')[[key,'alt_'+key]].mean()
                        a=event.to_numpy()
                        ci=np.full((2,3),np.nan)
                        if len(a)>1:
                            take=recipes.integers(len(a),size=(5000,len(a)))
                            av=a[take].mean(axis=1)
                            ci=np.quantile(np.column_stack((av,av[:,1]-av[:,0])),[.025,.975],axis=0)
                        records.append(dict(series=scope,chi=chi,selection=name,component=key[4:],
                                            original_lo=ci[0,0],original_hi=ci[1,0],
                                            prior_lo=ci[0,1],prior_hi=ci[1,1],
                                            change_lo=ci[0,2],change_hi=ci[1,2],
                                            events=len(event),original=event[key].mean(),
                                            prior=event['alt_'+key].mean(),
                                            change=(event['alt_'+key]-event[key]).mean()))
    pd.DataFrame(records).to_csv(out/'own_sensitivity.csv',index=False,float_format='%.10g')
    pd.DataFrame(altfits).to_csv(out/'own_sources.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opts=p.parse_args()
    sensitivity(opts.run,opts.out)
