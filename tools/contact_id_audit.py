"""Descriptive check after opening PWM 10. No simulation, fit, or model selection."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from rtj.contact.transfer import stage, read_lock
from rtj.contact.external_metrics import measure_external
from rtj.collective.geometry import D
from rtj.io import swarm


def check(st):
    ref = measure_external(st,st.pos)
    radius = np.linalg.norm(st.pos,axis=-1)
    wall = (radius > st.radius - .25*D) & st.links
    t, i = np.where(wall)
    x, y = st.pos[t,i].T
    vx, vy = ((st.pos[t,i] - st.pos[t-1,i]) / .2).T
    speed = st.spin[i]*(x*vy-y*vx)/radius[t,i]
    sums = np.bincount(i,weights=speed,minlength=st.n)
    num = np.bincount(i,minlength=st.n)
    theta = np.diff(st.angle,axis=0)
    w = st.spin*np.arctan2(np.sin(theta),np.cos(theta))/.2
    body = np.where(st.links[1:],w,0.).sum(axis=0)/st.links[1:].sum(axis=0)
    for sign,name in [(-1,'cw'),(1,'ccw')]:
        use = st.spin == sign
        total = sums[use].sum()
        count = num[use].sum()
        speed_all = total/count
        np.testing.assert_allclose(speed_all,ref['U_'+name],atol=1.e-12,rtol=0.)
        loo = (total-sums[use])/(count-num[use])
        yield dict(label=st.label,spin=name,ids=int(use.sum()),with_wall=int(sum(num[use]>0)),
                   positive=int(sum(sums[use]>0)),wall_steps=count,U=speed_all,
                   leave_one_min=loo.min(),leave_one_max=loo.max(),
                   spin_aligned_omega_median=np.median(body[use]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision')
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    model,revision = read_lock(args.revision)
    results = [row for f in swarm.swarm_files() if swarm.swarm_meta(f)['pwm']==10
               for row in check(stage(f,model))]
    pd.DataFrame(results).to_csv(args.out,index=False,float_format='%.17g')
