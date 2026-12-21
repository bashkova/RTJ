"""One-step transfer of the frozen radial rule. No fitting of model coefficients."""
import numpy as np
import pandas as pd
from .data import cfg,ROOT,OUT,pairs,own_array
from .select import verify,predict,digest

COLUMNS=['zero','reference','selected','xy','xx','xy_ref','xx_ref']
def scores(y,p,r):
    # For single-neighbour data use scalar projections. For many, squared Euclidean norms.
    def dot(u,v):
        return np.sum(u*v,axis=1)
    return np.column_stack([dot(y,y),dot(y-r,y-r),dot(y-p,y-p),dot(p,y),dot(p,p),dot(r,y),dot(r,r)])

def units(frame,fold,model,method):
    s,n=int(frame.series.iloc[0]),int(frame.n.iloc[0])
    q=frame.copy()
    p=predict(q,model['selected'])
    ref=predict(q,model['reference'])
    use=q.isolated==1
    sub=q.loc[use]
    one=sub[['cluster','chi']].copy()
    one[COLUMNS]=scores(sub[['res_radial']].to_numpy(),p[use,None],ref[use,None])
    assert one.empty or one.groupby('cluster').chi.nunique().max()<=1
    one=one.groupby(['cluster','chi'],as_index=False).agg({**{x:'mean' for x in COLUMNS},'cluster':'size'}).rename(columns={'cluster':'rows'})
    # Row counts are sufficient after per-event averaging. Assign stage-local IDs.
    one['episode']=np.arange(len(one))
    yield one.assign(series=s,n=n,fold=fold,calibration=method,part='single')
    if n==0:
        return
    sub=q.loc[~use].copy()
    sub['close']=(sub.r<cfg.CONTACT).astype(int)
    sub['same']=sub['close']*(sub.chi==1)
    sub['active']=(np.abs(p[~use])>1.e-12).astype(int)
    for axis in ['x','y']:
        sub['new_'+axis]=sub['u'+axis]*p[~use]
        sub['ref_'+axis]=sub['u'+axis]*ref[~use]
    a=sub.groupby(['robot','frame'],sort=True,as_index=False).agg(
        dx=('dx','first'),dy=('dy','first'),cnt=('r','size'),close=('close','sum'),
        same=('same','sum'),active=('active','sum'),
        nx=('new_x','sum'),ny=('new_y','sum'),rx=('ref_x','sum'),ry=('ref_y','sum'))
    assert (a.cnt>=2).all()
    for part,mask in [('multi_contact',a.close>=2),('multi_150',a.cnt>=2),('multi_active',a.active>=2)]:
        m=a[mask].copy()
        split=m.robot.diff().ne(0)|m.frame.diff().ne(1)
        m['episode']=split.cumsum()
        m[COLUMNS]=scores(m[['dx','dy']].values,m[['nx','ny']].values,m[['rx','ry']].values)
        z=m.groupby('episode',as_index=False).agg({**{x:'mean' for x in COLUMNS},'robot':'size'}).rename(columns={'robot':'rows'})
        yield z.assign(series=s,n=n,fold=fold,calibration=method,part=part,chi=0)

def stats(a):
    def ratio(u,v):
        return np.divide(u,v,out=np.full_like(u,np.nan),where=v>0)
    zero,ref,rmse=np.sqrt(a[:,:3].T)
    return dict(rmse_zero=zero,rmse_ref=ref,rmse=rmse,improve_pct=100*(1-ratio(rmse,zero)),
                delta_zero=rmse-zero,delta_ref=rmse-ref,
                slope=ratio(a[:,3],a[:,4]),slope_ref=ratio(a[:,5],a[:,6]))

def summary(frame,boot=2000):
    """Paired bootstrap of whole event scores within each recorded series."""
    rng=np.random.default_rng(42)
    a=np.zeros((boot+1,len(COLUMNS)))
    for _,q in frame.groupby('series'):
        v=q[COLUMNS].to_numpy()
        a[0]+=v.sum(axis=0)
        step=max(1,60000//len(q))
        for start in range(1,len(a),step):
            stop=min(start+step,len(a))
            a[start:stop]+=v[rng.integers(len(q),size=(stop-start,len(q)))].sum(axis=1)
    res=dict(rows=int(frame.rows.sum()),events=len(frame),events_with_prediction=int((frame.xx>0).sum()))
    for name,val in stats(a/len(frame)).items():
        res[name]=val[0]
        if np.isfinite(val[1:]).mean()>=.95:
            res[name+'_lo'],res[name+'_hi']=np.nanquantile(val[1:],[.025,.975])
        else:
            res[name+'_lo']=res[name+'_hi']=np.nan
    return res

def summarize(events):
    rows=[]
    for (method,part,n),q in events.groupby(['calibration','part','n']):
        for fold,sub in [('ABC',q),*q.groupby('fold')]:
            for chi in ([0,1,-1] if part=='single' else [0]):
                v=sub if chi==0 else sub[sub.chi==chi]
                if v.empty: continue
                rows.append(dict(calibration=method,part=part,n=n,fold=fold,chi=chi,**summary(v)))
    return pd.DataFrame(rows)

def run():
    rule=verify()
    for k,v in rule['input_sha256'].items():
        if digest(OUT/k)!=v:
            raise ValueError(f'Input changed since freeze: {k}')
    tables={key:pd.read_csv(OUT/(key+'.csv')) for key in ('prior','prior_small')}
    all_events=[]
    coverage=[]
    small=pd.read_csv(OUT/'small.csv')
    for fold,(_,s) in cfg.FOLDS.items():
        model=rule['folds'][fold]
        assert model['held']==s and s not in model['train']
        valid=small.loc[small.series==s].copy()
        valid['n']=0 # pooled validation N=2..5, event IDs retain original stage
        all_events.extend(units(valid,fold,model,'small'))
        for n in cfg.TEST:
            tr=cfg.load_track(ROOT,s,n)
            ids=tr['robot_ids']
            for name,table in tables.items():
                z=table[(table.series==s)&(table.n==n)]
                assert z.source_n.dropna().lt(n).all() and not z.source_n.isin(cfg.RESERVE+cfg.TEST).any()
                par=own_array(z,ids)
                if name=='prior':
                    raw=pairs(tr,par)
                known=z.loc[z.rho.notna(),'robot']
                q=raw[raw.robot.isin(known)].copy()
                if name=='prior_small':
                    # Re-evaluate only the own-motion residual; geometry is identical.
                    i=pd.Index(ids).get_indexer(q.robot)
                    k=q.frame.to_numpy(int)
                    th=tr['angles'][k,i]
                    h=np.column_stack([np.cos(th),np.sin(th)])
                    side=tr['sign'][i,None]*h[:,::-1]*[-1.,1.]
                    p=tr['positions']
                    past=(p[k,i]-p[k-cfg.LAG,i])/cfg.H
                    y=(p[k+1+cfg.LAG,i]-p[k+1,i])/cfg.H
                    v=y-par['rho'][i,None]*past-par['heading'][i,None]*h-par['lateral'][i,None]*side
                    q['dx'],q['dy']=v.T
                    q['res_radial']=(v*q[['ux','uy']].values).sum(1)
                assert np.isfinite(q[['dx','dy','res_radial']]).all().all()
                def totals(x):
                    one=x[x.isolated==1]
                    many=x[x.isolated==0]
                    cnt=many[many.r<cfg.CONTACT].groupby(['robot','frame']).size()
                    return dict(single_rows=len(one),single_events=one.cluster.nunique(),single_ids=one.robot.nunique(),
                                multi_origins=int((cnt>=2).sum()),broad_origins=many.groupby(['robot','frame']).ngroups)
                coverage.append(dict(fold=fold,series=s,n=n,calibration=name,ids=n,calibrated=len(known),
                                     **{'total_'+k:v for k,v in totals(raw).items()},**totals(q)))
                if len(q):
                    all_events.extend(units(q,fold,model,name))
            print(f'{fold}, series {s}, N={n} complete',flush=True)
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    events=pd.concat(all_events,ignore_index=True)
    events.to_csv(OUT/'events.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    result=summarize(events)
    result.to_csv(OUT/'transfer.csv',index=False)
    print(result.query("fold=='ABC' and chi==0")[['calibration','part','n','events','rmse_zero','rmse_ref','rmse','improve_pct','slope','slope_lo','slope_hi']].round(4).to_string(index=False))
if __name__=='__main__':
    run()
