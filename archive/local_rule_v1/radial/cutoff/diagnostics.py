"""Descriptive diagnostics only. None of these estimates modify the rule."""
import numpy as np
import pandas as pd
from rtj.rule import config as cfg,search
from .data import OUT,ROOT,own_array,pairs
from .select import weights,verify,design,predict
from .transfer import scores,COLUMNS

EDGES=[.99,1.05,1.10,1.20,1.30,1.40,1.50]
def interval(q,x):
    wt=np.sqrt(weights(q))
    a,ci=search.fit_interval(x.reshape(-1,1)*wt[:,None],q.res_radial.to_numpy()*wt,q.cluster.to_numpy())
    return dict(rows=len(q),events=q.cluster.nunique(),value=a[0],lo=ci[0,0],hi=ci[0,1])

def bands():
    rows=[]
    for gap,folder in [(0,OUT/'original'),(1,OUT)]:
        df=pd.read_csv(folder/'small.csv')
        for lo,hi in zip(EDGES[:-1],EDGES[1:]):
            q=df[(df.r>=lo)&(df.r<hi)]
            rows.append(dict(gap=gap,measure='closing_slope',r_lo=lo,r_hi=hi,
                             **interval(q,q.closing.to_numpy())))
        q=df[(df.r<cfg.CONTACT)&(df.closing==0)]
        rows.append(dict(gap=gap,measure='nonclosing_mean',r_lo=0,r_hi=cfg.CONTACT,
                         **interval(q,np.ones(len(q)))))
    pd.DataFrame(rows).to_csv(OUT/'bands.csv',index=False)

def controls(R):
    df=pd.read_csv(OUT/'small.csv')
    null=pd.read_csv(OUT/'empty.csv')
    records=[]
    for s in (0,1,2,3,12,13,23):
        sub=df if s==0 else df[df.series.isin(list(map(int,str(s))))]
        for sample in ['all','direct']:
            q=sub if sample=='all' else sub[sub.direct]
            x=design(q,R,0)[:,0]
            y=q.res_radial.to_numpy()
            for mode in ('rows','events'):
                w=weights(q) if mode=='events' else np.ones(len(q))
                a=((w*x)@y)/((w*x)@x)
                select=null[(null.R==R)&(null.contact==0)&(null.series==s)&(null['sample']==sample)&(null.weight==mode)]
                for _,v in select.iterrows():
                    records.append(dict(series=s,sample=sample,weight=mode,selection=v.selection,real=a,
                              ghost=v.a,lo=v.a_lo,hi=v.a_hi,raw=v.raw_a,limit=a/4,
                              point_pass=abs(v.a)<a/4,upper_pass=v.a_hi<a/4,
                              interval_pass=max(abs(v.a_lo),abs(v.a_hi))<a/4))
    pd.DataFrame(records).to_csv(OUT/'control_checks.csv',index=False)

def focal_sensitivity(rule):
    """Leave out each focal ID in turn. Keep the same set of real neighbours."""
    pri=pd.read_csv(OUT/'prior.csv')
    comp=[]
    for fold,(_,s) in cfg.FOLDS.items():
        n=10
        tr=cfg.load_track(ROOT,s,n)
        z=pri[(pri.series==s)&(pri.n==n)]
        q=pairs(tr,own_array(z,tr['robot_ids']))
        q=q.loc[q.dx.notna()&(q.isolated==0)].copy()
        p=predict(q,rule['folds'][fold]['selected'])
        ref=predict(q,rule['folds'][fold]['reference'])
        q['close']=(q.r<cfg.CONTACT).astype(int)
        for axis in ['x','y']:
            q['new_'+axis]=q['u'+axis]*p
            q['ref_'+axis]=q['u'+axis]*ref
        m=q.groupby(['robot','frame'],sort=True,as_index=False).agg(
           dx=('dx','first'),dy=('dy','first'),close=('close','sum'),
           nx=('new_x','sum'),ny=('new_y','sum'),rx=('ref_x','sum'),ry=('ref_y','sum'))
        m=m[m.close>=2].copy()
        m['event']=(m.robot.diff().ne(0)|m.frame.diff().ne(1)).cumsum()
        m[COLUMNS]=scores(m[['dx','dy']].values,m[['nx','ny']].values,m[['rx','ry']].values)
        comp.append(m.groupby(['robot','event'])[COLUMNS].mean().reset_index().assign(fold=fold,series=s))
    all_units=pd.concat(comp,ignore_index=True)
    records=[]
    for fold,q in [('ABC',all_units),*all_units.groupby('fold')]:
        for (s,rid),g in q.groupby(['series','robot']):
            for part,v in [('only',g),('omit',q.drop(index=g.index))]:
                z=v.mean(numeric_only=True)
                records.append(dict(fold=fold,series=s,robot=rid,action=part,events=len(v),rmse_zero=np.sqrt(z.zero),
                             rmse=np.sqrt(z.selected),rmse_ref=np.sqrt(z.reference),
                             slope=z.xy/z.xx if z.xx>0 else np.nan,frac_pred_sq=v.xx.sum()/q.xx.sum()))
    pd.DataFrame(records).to_csv(OUT/'multi10_influence.csv',index=False)

if __name__=='__main__':
    rule=verify()
    bands()
    controls(rule['R'])
    focal_sensitivity(rule)
