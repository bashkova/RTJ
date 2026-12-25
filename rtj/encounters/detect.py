"""Same causal grid detector on observations, M0, M4 and conditional paths."""
import math
import numpy as np
import pandas as pd
try:
    from numba import njit
except ImportError:
    # Correct for unit tests. Use the compiled variant for millions of rollouts.
    def njit(**kwargs):
        return lambda f: f

D, L, DT = 4.87, 17.565, .2
BASE = (1.10,1.50,.25)
ZONE = np.array(['middle','inner','wall'])
WHY = np.array(['edge','pair_gap','hysteresis','third_gap','third','ok'])
CENSOR = np.array(['exit','third','track','stage','window','not_scored'])
FIELDS = ('rep t i j z why stop exit_t duration lower_s third_t after_third '
          'v1 v2 w1 w2 course1 course2 approach vrel gap1 gap2 closing '
          'dv1 dv2 dw1 dw2 turn1 turn2 known side fate pass_flag stall_flag').split()
NF = len(FIELDS)

@njit(cache=True)
def delta(a):
    return math.atan2(math.sin(a),math.cos(a))

@njit(cache=True)
def r(p,t,i):
    return math.hypot(p[t,i,0],p[t,i,1])

@njit(cache=True)
def az(p,t,i):
    return math.atan2(p[t,i,1],p[t,i,0])

@njit(cache=True)
def dist(p,t,i,j):
    return math.hypot(p[t,i,0]-p[t,j,0],p[t,i,1]-p[t,j,1])

@njit(cache=True)
def blocked(p,t,i,j,limit):
    for k in range(p.shape[1]):
        if k!=i and k!=j and (dist(p,t,i,k)<limit or dist(p,t,j,k)<limit):
            return True
    return False

@njit(cache=True)
def motion(p,a,t,i):
    # One second from t-5 to t, including turns across the angular seam.
    x,y=p[t,i,0]-p[t-5,i,0],p[t,i,1]-p[t-5,i,1]
    w=0.
    for h in range(t-4,t+1):
        w+=delta(a[h,i]-a[h-1,i])
    return x,y,math.hypot(x,y),math.atan2(y,x) if x or y else np.nan,w

@njit(cache=True)
def precheck(p,valid,links,t,i,j,iso):
    if t<5:
        return 0
    for h in range(t-4,t+1):
        if not links[h,i] or not links[h,j]:
            return 1
    for h in range(t-5,t):
        if dist(p,h,i,j)<1.25*D:
            return 2
    for h in range(t-4,t+1):
        for k in range(p.shape[1]):
            if not links[h,k]:
                return 3
    for h in range(t-5,t+1):
        if blocked(p,h,i,j,iso):
            return 4
    return 5

@njit(cache=True)
def score(p,a,links,t,i,j,z,iso,wall,sigma,row):
    T=len(p)
    x,y,v,c,w=motion(p,a,t,i)
    u,b,q,d,f=motion(p,a,t,j)
    row[12],row[13],row[14],row[15]=v,q,w,f
    row[16],row[17]=c,d
    row[18],row[19]=((d-c)*180./math.pi)%360.,math.hypot(x-u,y-b)
    row[20],row[21]=L-r(p,t,i),L-r(p,t,j)
    if dist(p,t,i,j)>0:
        row[22]=-((p[t,i,0]-p[t,j,0])*(x-u)+(p[t,i,1]-p[t,j,1])*(y-b))/dist(p,t,i,j)
    end=-1
    last=t
    stop=4
    row[11]=0.
    for h in range(t+1,t+26):
        if h>=T:
            stop=3
            break
        if not links[h].all():
            stop=2
            break
        last=h
        if (dist(p,h,i,j)>=1.25*D and h+1<T and links[h+1,i] and links[h+1,j]
                and dist(p,h+1,i,j)>=1.25*D):
            stop=0
            end=h
            row[7],row[8]=h,(h-t)*DT
            break
        if blocked(p,h,i,j,iso):
            row[10]=h
            stop=1
            break
    row[6]=stop
    row[9]=(last-t)*DT
    follow=last
    if end>=0:
        for h in range(end,min(T,end+6)):
            if blocked(p,h,i,j,iso):
                row[11]=1.
        for h in range(end+1,min(T,max(end+5,t+25)+1)):
            if not links[h,i] or not links[h,j]:
                break
            follow=h
    if z==1:
        if end>=0 and follow>=end+5:
            _,_,v2,c2,w2=motion(p,a,end+5,i)
            _,_,q2,d2,f2=motion(p,a,end+5,j)
            row[23],row[24]=v2-v,q2-q
            row[25],row[26]=w2-w,f2-f
            row[27],row[28]=delta(c2-c),delta(d2-d)
            row[29]=int(np.isfinite(row[27]) and np.isfinite(row[28]))
        return
    if z!=2:
        return
    # Inward movement must be sustained for two samples. Third-agent
    # censoring must not certify an outcome with a later observation.
    lim=min(t+25,follow)
    if stop==1:
        lim-=1
    first=100000
    second=100000
    for h in range(t+1,min(lim, (end+1 if end>=0 else lim))):
        if (r(p,h,i)<=wall and r(p,h+1,i)<=wall and r(p,t,i)-r(p,h,i)>3*sigma):
            first=min(first,h)
        if (r(p,h,j)<=wall and r(p,h+1,j)<=wall and r(p,t,j)-r(p,h,j)>3*sigma):
            second=min(second,h)
    if min(first,second)<100000:
        h0=min(first,second)
        if abs(first-second)<=1:
            row[30]=3.
        elif h0+2<=lim or (end>=0 and h0>=end):
            row[30]=1. if first<second else 2.
    elif (end>=0 and lim>=min(end+1,t+25)) or lim==t+25:
        row[30]=4.
    rel=delta(az(p,t,i)-az(p,t,j))
    initial=rel
    prev=False
    for h in range(t+1,lim+1):
        rel+=delta(az(p,h,i)-az(p,h-1,i))-delta(az(p,h,j)-az(p,h-1,j))
        hit=rel*initial<0 and dist(p,h,i,j)>=1.25*D
        if prev and hit:
            row[31],row[32],row[33]=1.,1.,0.
            break
        prev=hit
    if not np.isfinite(row[31]) and lim==t+25:
        row[32]=0.
        stall=True
        for k in (i,j):
            val=0.
            low=0.
            high=0.
            for h in range(t+20,t+26):
                if r(p,h,k)<=wall or dist(p,h,i,j)>=1.10*D:
                    stall=False
                if h>t+20:
                    val+=L*delta(az(p,h,k)-az(p,h-1,k))
                    low,high=min(low,val),max(high,val)
            if high-low>.10*D:
                stall=False
        if not stall or 3*sigma<=.10*D:
            row[31],row[33]=(2. if stall else 3.),int(stall)
    row[29]=int(np.isfinite(row[31]) and np.isfinite(row[30]) and (stop==0 or stop==4))

@njit(cache=True)
def scan(pos,angles,valid,links,contact,isolation,width,sigma,count_only,cond_z):
    # cond_z is empty on full stages. In the conditional run, retain at
    # most one first same-region start per trajectory within one second.
    out=np.empty((max(512,len(pos)),NF))
    total=0
    wall=L-width*D
    for k in range(len(pos)):
        p,a=pos[k],angles[k]
        conditional=len(cond_z)>0
        for i in range(p.shape[1]-1):
            for j in range(i+1,p.shape[1]):
                for t in range(5 if conditional else 1,11 if conditional else len(p)):
                    if not (valid[t,i] and valid[t,j] and valid[t-1,i] and valid[t-1,j]):
                        continue
                    if dist(p,t,i,j)>=contact*D or dist(p,t-1,i,j)<contact*D:
                        continue
                    z=0
                    if max(r(p,t,i),r(p,t,j))<L-D:
                        z=1
                    elif min(r(p,t,i),r(p,t,j))>wall:
                        z=2
                    if conditional and z!=cond_z[k]:
                        continue
                    why=precheck(p,valid,links,t,i,j,isolation*D)
                    if conditional and why!=5:
                        continue
                    if total==len(out):
                        tmp=np.empty((2*len(out),NF))
                        tmp[:len(out)]=out
                        out=tmp
                    row=out[total]
                    row[:]=np.nan
                    row[0],row[1],row[2],row[3]=k,t,i,j
                    row[4],row[5],row[6],row[29]=z,why,5.,0.
                    if why==5 and not count_only:
                        score(p,a,links,t,i,j,z,isolation*D,wall,sigma,row)
                    total+=1
                    if conditional:
                        break
    return out[:total].copy()

def frame(st,pos,angle,thresholds,sigma,*,observed=False):
    """Report unfiltered transitions as well as scored starts. No holdout outcomes."""
    values=scan(pos,angle,st.valid,st.links,*thresholds,sigma,st.n>10,np.empty(0,np.int64))
    df=pd.DataFrame(values,columns=FIELDS)
    for k in ['rep','t','i','j','z','why','stop']:
        df[k]=df[k].astype(int)
    i,j=df.i.to_numpy(),df.j.to_numpy()
    si,sj=st.spin[i],st.spin[j]
    df['series'],df['n']=st.series,st.n
    df['id1'],df['id2']=st.ids[i],st.ids[j]
    df['spin1'],df['spin2']=si,sj
    df['kind']=np.where(si!=sj,'cw+ccw',np.where(si>0,'ccw+ccw','cw+cw'))
    df['zone'],df['reason']=ZONE[df.z],WHY[df.why]
    df['isolated'],df['start']=df.why.eq(5),df.why.ge(3)
    df['third']=df.stop.eq(1)
    df['censored']=df.stop.between(1,4)
    df['known']=df.known.eq(1)
    df['approach']=df.approach % 360.
    df['censor_reason']=CENSOR[df.stop]
    df['outcome']=np.select([df.fate==1,df.fate==2,df.fate==3],['pass','stall','other'],'unknown')
    df['time_s']=df.t*DT
    df['yield_side']=np.select([df.side==3,df.side==4],['both','neither'],'unknown')
    idx=np.flatnonzero(df.side.isin([1,2]))
    if len(idx):
        b,t=df.rep.to_numpy()[idx],df.t.to_numpy()[idx]
        p,q=pos[b,t,i[idx]],pos[b,t,j[idx]]
        front=si[idx]*(q[:,0]*p[:,1]-q[:,1]*p[:,0])>0
        first=df.side.to_numpy()[idx]==1
        df.loc[idx,'yield_side']=np.where(si[idx]!=sj[idx],
            np.where(np.where(first,si[idx],sj[idx])>0,'ccw','cw'),
            np.where(first==front,'front','back'))
    if observed and thresholds==BASE:
        precise=np.full(len(df),np.nan)
        for k,t,i,j in df.loc[df.start,['t','i','j']].itertuples():
            u=np.arange((t-1)*10,t*10+1)
            mask=st.native_valid[u,i]&st.native_valid[u,j]
            close=np.linalg.norm(st.native_pos[u,i]-st.native_pos[u,j],axis=1)<thresholds[0]*D
            if mask.all() and close.any():
                precise[k]=u[close][0]/50.
        df['native_start_s']=precise
    return df
