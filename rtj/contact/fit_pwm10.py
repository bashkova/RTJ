"""Isolated PWM 10 fit. No wall response or contact measurements are exposed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

from rtj.io import single, swarm
from rtj.collective.geometry import D
from .check_axes import verified_axes
from .free_anchors import free_anchors
from .own10 import fit_free
from .select import save

SCALE = 17.779513804126117
STRIDE = 5
VERIFY = {
    'N30_PWM10_D41':'cf783a988474cbb85191c6f622af5770470c426926dadaf253f3790aaccbc885',
    'N40_PWM10_D40':'713545cceed56a2feca274bf5a9d82e1fcbaa8c9e14a25b1af413759224009d0',
    'N40_PWM10_D41':'42dbf4ab302dc60325898c104e4da96f6c81f4729d87184988cb40784f853607',
    'N40_PWM20_D40':'76e452bf840396cc9415007141f367968b024df600c3f5f07739205dd6407514',
    'N40_PWM20_D41':'d7253636c8f70ccbc26f42dad6f3d152226c71b3ae6d7fb5dfdd6191adb569bd',
}


def group(f):
    m = swarm.swarm_meta(f)
    if sha256(Path(f).read_bytes()).hexdigest()!=VERIFY[m['tag']]:
        raise ValueError('Track checksum mismatch')
    t,x,y,a,ids=swarm.load_swarm(f)
    start=int(np.searchsorted(t,50.))
    cx,cy,r=swarm.arena_envelope(x[:start],y[:start])
    radius=m['arena_cm']/2-D/2
    pos=(np.stack((x,y),axis=2)-[cx,cy])*radius/r
    return pos,a,ids,radius,start


def free_inputs(signs):
    t,x,y,theta=single.load_track()
    if not np.allclose(np.diff(t),.04):
        raise ValueError('Unexpected single-robot clock')
    p=np.stack((x,y),axis=1)[:,None,:]/SCALE
    yield 'N1_PWM10',p,theta[:,None],np.array([12]),None,0
    for f in sorted(swarm.swarm_files()):
        meta=swarm.swarm_meta(f)
        if meta['pwm']==10:
            yield meta['tag'],*group(f)


def free_mask(pos,angle):
    v=np.isfinite(pos).all(axis=2)&np.isfinite(angle)
    v[1:] &= np.linalg.norm(np.diff(pos,axis=0),axis=-1)<=.5
    return v


def fit(pairs,out):
    axes=verified_axes(pairs)
    rows=[]
    profiles=[]
    for label,pos,angle,ids,radius,start in free_inputs(axes):
        conv=axes[label]
        x=pos[start:]*[1.,conv['y_sign']]
        a=angle[start:]*conv['theta_sign']
        mask=free_mask(x,a)
        limit=radius if radius is not None else np.finfo(float).max
        counts=[len(free_anchors(x,mask,limit,STRIDE,i)) for i in range(len(ids))]
        pop=fit_free(x,a,mask,radius,STRIDE,ids,label)
        profiles.extend(pop)
        rows.append(dict(label=label,eligible_triples=sum(counts),max_per_id=max(counts),
                         ids_with_triples=np.count_nonzero(counts),
                         ids_with_10=sum(c>=10 for c in counts),
                         cw=sum(q['spin']==-1 for q in pop),ccw=sum(q['spin']==1 for q in pop)))
    if {r['label'] for r in rows}!={name for name in axes if 'PWM10' in name}:
        raise ValueError('Missing source')
    out.mkdir(exist_ok=False,parents=True)
    save(pd.DataFrame(rows),out/'free_support.csv')
    print(pd.DataFrame(rows).to_string(index=False))
    status='eligible' if {p['spin'] for p in profiles}=={-1,1} else 'missing_spin'
    result=dict(status=status,profiles=profiles,pairs_sha256=sha256(pairs.read_bytes()).hexdigest())
    (out/'free_fit.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(status)
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    raise SystemExit(0 if fit(args.pairs,args.out)=='eligible' else 3)
