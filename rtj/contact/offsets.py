"""Descriptive free-triple support only. Offset zero remains the only fitting grid."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .fit_pwm10 import STRIDE, free_inputs, free_mask, verified_axes, free_anchors, save


def check(pairs):
    axes=verified_axes(pairs)
    rows=[]
    for label,pos,angle,ids,radius,start in free_inputs(axes):
        if radius is None:
            continue
        x=pos[start:]*[1.,axes[label]['y_sign']]
        v=free_mask(x,angle[start:]*axes[label]['theta_sign'])
        for offset in range(STRIDE):
            c=[len(free_anchors(x[offset:],v[offset:],radius,STRIDE,i)) for i in range(len(ids))]
            rows.append(dict(label=label,offset=offset,triples=sum(c),max_per_id=max(c)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    save(check(a.pairs),a.out)
