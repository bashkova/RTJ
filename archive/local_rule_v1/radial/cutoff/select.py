"""Small-group selection with event-wise fold predictions and uniform eligibility."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from rtj.rule import config as cfg,search
from .data import OUT

PLAN=Path('cutoff/protocol.json')
P=json.loads(PLAN.read_text())
assert P['folds']==json.loads(json.dumps(cfg.FOLDS))
GRID=P['grid_D']
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def verify():
    path=OUT/'frozen.json'
    if digest(path)!=(OUT/'frozen.sha256').read_text().split()[0]:
        raise ValueError('Frozen coefficient checksum mismatch')
    rule=json.loads(path.read_text())
    if rule['protocol_sha256']!=digest(PLAN):
        raise ValueError('Protocol mismatch')
    return rule

def design(q,R,b):
    x=q.closing.to_numpy()*np.maximum(R-q.r.to_numpy(),0)
    return np.column_stack([x,q.r.to_numpy()<cfg.CONTACT]) if b else x[:,None]

def predict(frame,fit):
    return design(frame,fit['R'],fit['contact'])@np.array(fit['coef'])

def weights(q):
    _,idx,cnt=np.unique(q.cluster,return_inverse=True,return_counts=True)
    return 1./cnt[idx]

def fit(q,R,b,interval=False):
    x,y=design(q,R,b),q.res_radial.to_numpy()
    wt=np.sqrt(weights(q))
    out={}
    for mode,s in [('row',np.ones(len(q))),('event',wt)]:
        X,Y=x*s[:,None],y*s
        est,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
        assert rank==len(est)
        if interval:
            coef,ci=search.fit_interval(X,Y,q.cluster.to_numpy())
            assert np.allclose(est,coef)
        for k,key in enumerate('ab'[:1+b]):
            name=key+'_'+mode
            out[name]=est[k]
            if interval:
                out[name+'_lo'],out[name+'_hi']=ci[k]
    out['max_diff']=max(abs(out[k+'_event']/out[k+'_row']-1) for k in 'ab'[:1+b])
    out['stable']=out['max_diff']<=.10
    return out

def err(q,pr):
    return np.sqrt(np.average((q.res_radial.to_numpy()-pr)**2,weights=weights(q)))

def grid(data,sample,gap):
    q=data if sample=='all' else data[data.direct]
    q=q.reset_index(drop=True)
    for R in GRID:
        for b in (0,1):
            oof=np.zeros((len(q),2))
            train_stable=[]
            for fold,(ts,s) in [*cfg.FOLDS.items(),('pooled',((1,2,3),0))]:
                train=q[q.series.isin(ts)]
                test=q[q.series==s] if s else q
                vals=fit(train,R,b)
                x=design(test,R,b)
                row=dict(gap=gap,sample=sample,fold=fold,held=s,R=R,contact=b,
                         train_events=train.cluster.nunique(),valid_events=test.cluster.nunique(),
                         valid_rows=len(test),rmse_zero=err(test,0),**vals)
                for k,mode in enumerate(('row','event')):
                    coef=np.array([vals[key+'_'+mode] for key in 'ab'[:1+b]])
                    pred=x@coef
                    if s:
                        oof[test.index,k]=pred
                    row['rmse_'+mode]=err(test,pred)
                    if not s:
                        row['oof_'+mode]=err(q,oof[:,k])
                if s:
                    train_stable.append(vals['stable'])
                else:
                    row['all_folds_stable']=all(train_stable)
                yield row

def scan():
    records=[]
    for gap in (0,1):
        q=pd.read_csv((OUT if gap else OUT/'original')/'small.csv')
        for samp in ('all','direct'):
            records.extend(grid(q,samp,gap))
    df=pd.DataFrame(records)
    df.to_csv(OUT/'grid.csv',index=False)
    ctrl=pd.read_csv(OUT/'empty.csv')
    ctrl=ctrl.query("selection=='at_t' and weight=='rows' and series==0")
    keys=['sample','R','contact']
    z=df.query("fold=='pooled' and gap==1").merge(ctrl,how='left',on=keys,validate='one_to_one')
    for k in ['a','b']:
        z[k+'_threshold']=z[k+'_row'].abs()*.25
        z[k+'_bound']=z[[k,k+'_lo',k+'_hi']].abs().max(axis=1)
    z['control_ok']=(z.a_bound<z.a_threshold)&((z.contact==0)|(z.b_bound<z.b_threshold))
    z['eligible']=z.stable&z.all_folds_stable&z.control_ok&(z.a_event>0)
    z=z.sort_values(['sample','oof_event','contact','R'])
    z.to_csv(OUT/'selection.csv',index=False)
    return z[z['sample']=='all']

def freeze():
    if (OUT/'frozen.json').exists():
        raise FileExistsError('Keep the frozen run intact. Re-run in a separate empty output directory.')
    candidates=scan()
    accept=candidates[candidates.eligible]
    best=accept.iloc[0] if len(accept) else candidates.iloc[0]
    R,b=float(best.R),int(best.contact)
    df=pd.read_csv(OUT/'small.csv')
    epde=json.loads((OUT/'epde/fronts.json').read_text())
    if epde['input_sha256']!=digest(OUT/'small.csv'):
        raise ValueError('EPDE used a different input table')
    fits=[]
    def pack(q,r,b,fold,samp,kind):
        info=fit(q,r,b,interval=True)
        fits.append(dict(sample=samp,fold=fold,model=kind,R=r,contact=b,rows=len(q),events=q.cluster.nunique(),**info))
        return dict(R=r,contact=b,coef=[float(info[k+'_event']) for k in 'ab'[:1+b]])
    result=dict(protocol_sha256=digest(PLAN),status='diagnostic',eligible=bool(best.eligible),
                validation_rmse=float(best.oof_event),R=R,contact=b,training='event',gap=1,
                unit='cm/s',response='radial',folds={})
    for fold,(ts,s) in [*cfg.FOLDS.items(),('pooled',((1,2,3),0))]:
        for samp in ('all','direct'):
            q=df[df.series.isin(ts)]
            if samp=='direct':
                q=q[q.direct]
            model=pack(q,R,b,fold,samp,'selected')
            base=pack(q,1.50,0,fold,samp,'reference')
            if samp=='all':
                result['folds'][fold]=dict(held=s,train=ts,selected=model,reference=base)
    pd.DataFrame(fits).to_csv(OUT/'fits.csv',index=False)
    result['input_sha256']={name:digest(OUT/name) for name in ('small.csv','own_params.csv','grid.csv','selection.csv','empty.csv','epde/fronts.json','fits.csv')}
    path=OUT/'frozen.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (OUT/'frozen.sha256').write_text(digest(path)+'  frozen.json\n')
    print(verify())
if __name__=='__main__':
    freeze()
